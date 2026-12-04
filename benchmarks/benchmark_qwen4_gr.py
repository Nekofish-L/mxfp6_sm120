"""Check and time Qwen4-35B-A3B GR (post-norm decode & full end-to-end fusion) on real weights."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import random
import statistics

import torch
from safetensors import safe_open
from torch.nn import functional as F

import mxfp6
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import (
    MAX_FUSED_M,
    hc_down_silu,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm, hc_gate_mix, hc_silu


def reader(directory):
    mapping = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    handles = {}

    def read(key):
        shard = mapping[key]
        if shard not in handles:
            handles[shard] = safe_open(directory / shard, framework="pt")
        return handles[shard].get_tensor(key).cuda()

    return read, mapping


def load_modules(mx_dir, bf_dir):
    mx, index = reader(mx_dir)
    bf, _ = reader(bf_dir)
    suffix = ".input_mix_weight_down.weight"
    prefixes = sorted(
        k[: -len(suffix)]
        for k in index
        if k.startswith("model.language_model.") and k.endswith(suffix)
    )
    modules = []
    for prefix in prefixes:
        projections = []
        for direction in ("down", "up"):
            key = f"{prefix}.input_mix_weight_{direction}.weight"
            weight, scales = mx(key), mx(key + "_scale")
            projections.append(
                (
                    weight,
                    mxfp6.pack_scales(scales),
                    mxfp6.pack_qwen4_gr_weight(weight, scales),
                    bf(key),
                )
            )
        norm_w = mx(prefix + ".hc_norm.weight")
        inj_key = prefix + ".block_inject_weight.weight"
        inj = mx(inj_key) if inj_key in index else None
        # Check if this is an mlp_hyper_connection with an associated shared_expert_gate
        se_key = prefix.replace(".mlp_hyper_connection", ".mlp.shared_expert_gate.weight")
        se_w = mx(se_key) if ".mlp_hyper_connection" in prefix and se_key in index else None
        down, up = projections
        merged = (
            F.pad(torch.cat((down[3], inj)), (0, 0, 0, 12)) if inj is not None else None
        )
        modules.append((down, up, inj, merged, norm_w, se_w))
    return modules


def projection(x, weight):
    qt = mxfp6.quantize_mxfp8(x)
    b, s, _, _ = weight
    return torch.ops.mxfp6.gemm_w6a8(
        qt.values.view(torch.uint8), b, qt.scales, s, x.size(0), b.size(0), x.size(1), 1.0, x.dtype
    )


def split_post(x, module):
    down, up, inj, _, _, _ = module
    z = projection(x, down)
    j = F.linear(x, inj) if inj is not None else None
    g = projection(hc_silu(z, 4), up)
    return hc_gate_mix(x, g, 4), j


def bf16_post(x, module):
    down, up, inj, merged, _, _ = module
    if inj is None:
        z, j = hc_silu(F.linear(x, down[3]), 4), None
    elif x.size(0) <= MAX_FUSED_M:
        z, j = hc_down_silu(x, merged, 256, 4)
    else:
        combined = F.linear(x, merged)
        z, j = hc_silu(combined[:, :256], 4), combined[:, 256:260]
    return hc_gate_mix(x, F.linear(z, up[3]), 4), j


def fused_post(x, module, schedule="auto"):
    down, up, inj, _, _, _ = module
    return mxfp6.qwen4_gr_decode(x, down[2], up[2], inj, schedule=schedule)


def full_bf16(res, prev_y, prev_inj, module):
    down, up, inj, merged, norm_w, _ = module
    r_out, x = hc_combine_norm(
        res, prev_y, prev_inj if inj is not None else None, norm_w, 1e-6, 4
    )
    if inj is None:
        z, j = hc_silu(F.linear(x, down[3]), 4), None
    elif x.size(0) <= MAX_FUSED_M:
        z, j = hc_down_silu(x, merged, 256, 4)
    else:
        combined = F.linear(x, merged)
        z, j = hc_silu(combined[:, :256], 4), combined[:, 256:260]
    xm = hc_gate_mix(x, F.linear(z, up[3]), 4)
    qt = mxfp6.quantize_mxfp8(xm)
    return r_out, xm, qt.values, qt.scales, j


def full_split(res, prev_y, prev_inj, module):
    down, up, inj, _, norm_w, _ = module
    r_out, x = hc_combine_norm(
        res, prev_y, prev_inj if inj is not None else None, norm_w, 1e-6, 4
    )
    z = projection(x, down)
    j = F.linear(x, inj) if inj is not None else None
    g = projection(hc_silu(z, 4), up)
    xm = hc_gate_mix(x, g, 4)
    qt = mxfp6.quantize_mxfp8(xm)
    return r_out, xm, qt.values, qt.scales, j


def full_fused(res, prev_y, prev_inj, module, schedule="auto", with_se=False):
    down, up, inj, _, norm_w, se_w = module
    return mxfp6.qwen4_gr_forward(
        res,
        norm_w,
        down[2],
        up[2],
        prev_block_output=prev_y,
        prev_injection=prev_inj if inj is not None else None,
        injection_weight=inj,
        down_cutlass=(down[0], down[1]),
        up_cutlass=(up[0], up[1]),
        shared_expert_gate_weight=se_w if with_se else None,
        eps=1e-6,
        emit_mxfp8=True,
        schedule=schedule,
    )


def measure_methods(methods, modules, inner=4, repeats=11):
    graphs = {}
    for name, fn in methods.items():
        for module in (modules[0], modules[-1]):
            fn(module)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for module in modules:
                fn(module)
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()
        graphs[name] = graph
    times = {name: [] for name in graphs}
    rng = random.Random(37)
    for _ in range(repeats):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(inner):
                graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / (inner * len(modules)))
    return {name + "_us": statistics.median(v) for name, v in times.items()}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bf16-gr", type=Path, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--full", action="store_true", help="Benchmark full upstream+internal+downstream GR across M=1..2048")
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(813)
    modules = load_modules(args.model, args.bf16_gr)
    assert len(modules) == 81
    with args.csv.open("w", newline="") as f:
        writer = None
        for m in args.tokens:
            inner = 4 if m <= 64 else (2 if m <= 512 else 1)
            if not args.full:
                x = torch.randn((m, 8192), device="cuda", dtype=torch.bfloat16)
                errors = [0.0, 0.0]
                for mod in modules:
                    for i, (a, b) in enumerate(
                        zip(fused_post(x, mod), split_post(x, mod), strict=True)
                    ):
                        if a is None or b is None:
                            assert a is b
                            continue
                        error = (
                            (a.float() - b.float()).norm()
                            / b.float().norm().clamp_min(1.0e-12)
                        ).item()
                        assert error < 0.015, (m, i, error)
                        errors[i] = max(errors[i], error)
                methods = {
                    "split": partial(split_post, x),
                    "bf16": partial(bf16_post, x),
                    "three": partial(fused_post, x, schedule="three"),
                    "auto": partial(fused_post, x, schedule="auto"),
                }
                row = dict(
                    m=m,
                    max_mix_relative_l2=errors[0],
                    max_injection_relative_l2=errors[1],
                    **measure_methods(methods, modules, inner=inner),
                )
            else:
                res = torch.randn((m, 8192), device="cuda", dtype=torch.bfloat16)
                prev_y = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
                prev_inj = torch.randn((m, 4), device="cuda", dtype=torch.bfloat16)
                max_mix_err, max_inj_err = 0.0, 0.0
                for mod in (modules[0], modules[1], modules[-1]):
                    r_a, xm_a, fp8_a, sf_a, j_a, _ = full_fused(res, prev_y, prev_inj, mod, schedule="auto")
                    r_b, xm_b, _, _, j_b = full_split(res, prev_y, prev_inj, mod)
                    e_mix = ((xm_a.float() - xm_b.float()).norm() / xm_b.float().norm().clamp_min(1e-12)).item()
                    assert e_mix < 0.015, (m, e_mix)
                    max_mix_err = max(max_mix_err, e_mix)
                    if j_a is not None:
                        e_j = ((j_a.float() - j_b.float()).norm() / j_b.float().norm().clamp_min(1e-12)).item()
                        assert e_j < 0.015, (m, e_j)
                        max_inj_err = max(max_inj_err, e_j)
                    qt_chk = mxfp6.quantize_mxfp8(xm_a)
                    assert torch.equal(fp8_a, qt_chk.values.view(torch.uint8))
                    assert torch.equal(sf_a, qt_chk.scales.view(torch.uint8))

                methods = {
                    "full_split": partial(full_split, res, prev_y, prev_inj),
                    "full_bf16": partial(full_bf16, res, prev_y, prev_inj),
                    "auto": partial(full_fused, res, prev_y, prev_inj, schedule="auto"),
                }
                if m <= 8:
                    methods["1launch"] = partial(full_fused, res, prev_y, prev_inj, schedule="1launch")
                if m <= 256:
                    methods["3launch"] = partial(full_fused, res, prev_y, prev_inj, schedule="3launch")
                    methods["3launch_nopdl"] = partial(full_fused, res, prev_y, prev_inj, schedule="3launch_nopdl")
                if 64 <= m <= 512:
                    methods["hybrid"] = partial(full_fused, res, prev_y, prev_inj, schedule="hybrid")
                if m >= 64:
                    methods["large"] = partial(full_fused, res, prev_y, prev_inj, schedule="large")
                methods["auto_plus_segate"] = partial(full_fused, res, prev_y, prev_inj, schedule="auto", with_se=True)
                row = dict(
                    m=m,
                    max_mix_relative_l2=max_mix_err,
                    max_injection_relative_l2=max_inj_err,
                    **measure_methods(methods, modules, inner=inner),
                )
            if writer is None:
                fields = [
                    "m", "max_mix_relative_l2", "max_injection_relative_l2",
                    "split_us", "bf16_us", "three_us", "auto_us",
                ] if not args.full else [
                    "m", "max_mix_relative_l2", "max_injection_relative_l2",
                    "full_split_us", "full_bf16_us", "1launch_us", "3launch_nopdl_us",
                    "3launch_us", "hybrid_us", "large_us", "auto_us", "auto_plus_segate_us",
                ]
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
