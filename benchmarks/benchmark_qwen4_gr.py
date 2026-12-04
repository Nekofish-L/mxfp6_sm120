"""Check and time the complete post-norm Qwen4 GR read on real checkpoint weights."""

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
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu
from vllm.model_executor.layers.quantization.utils.mxfp8_fused_padding import (
    quantize_mxfp8_with_padding,
)


def reader(directory):
    mapping = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(key):
        with safe_open(directory / mapping[key], framework="pt") as shard:
            return shard.get_tensor(key).cuda()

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
        inj_key = prefix + ".block_inject_weight.weight"
        inj = mx(inj_key) if inj_key in index else None
        down, up = projections
        merged = (
            F.pad(torch.cat((down[3], inj)), (0, 0, 0, 12)) if inj is not None else None
        )
        modules.append((down, up, inj, merged))
    return modules


def projection(x, weight):
    q, scale = quantize_mxfp8_with_padding(x)
    b, s, _, _ = weight
    return torch.ops.mxfp6.gemm_w6a8(
        q.view(torch.uint8), b, scale, s, x.size(0), b.size(0), x.size(1), 1.0, x.dtype
    )


def split(x, module):
    down, up, inj, _ = module
    z = projection(x, down)
    j = F.linear(x, inj) if inj is not None else None
    g = projection(hc_silu(z, 4), up)
    return hc_gate_mix(x, g, 4), j


def bf16(x, module):
    down, up, inj, merged = module
    if inj is None:
        z, j = hc_silu(F.linear(x, down[3]), 4), None
    elif x.size(0) <= MAX_FUSED_M:
        z, j = hc_down_silu(x, merged, 256, 4)
    else:
        combined = F.linear(x, merged)
        z, j = hc_silu(combined[:, :256], 4), combined[:, 256:260]
    return hc_gate_mix(x, F.linear(z, up[3]), 4), j


def fused(x, module, schedule="auto"):
    down, up, inj, _ = module
    return mxfp6.qwen4_gr_decode(x, down[2], up[2], inj, schedule=schedule)


def measure(x, modules):
    graphs = {}
    methods = {
        "split": split,
        "bf16": bf16,
        **{
            s: partial(fused, schedule=s)
            for s in ("single", "after_partials", "after_quant", "three", "auto")
        },
    }
    for name, fn in methods.items():
        for module in (modules[0], modules[-1]):
            fn(x, module)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for module in modules:
                fn(x, module)
        for _ in range(4):
            graph.replay()
        graphs[name] = graph
    times = {name: [] for name in graphs}
    rng = random.Random(37)
    for _ in range(11):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(4):
                graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / (4 * len(modules)))
    return {name + "_us": statistics.median(v) for name, v in times.items()}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bf16-gr", type=Path, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 7, 16, 32, 64])
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(813)
    modules = load_modules(args.model, args.bf16_gr)
    assert len(modules) == 81
    with args.csv.open("w") as f:
        writer = None
        for m in args.tokens:
            x = torch.randn((m, 8192), device="cuda", dtype=torch.bfloat16)
            errors = [0.0, 0.0]
            for mod in modules:
                for i, (a, b) in enumerate(
                    zip(fused(x, mod), split(x, mod), strict=True)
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
            row = dict(
                m=m,
                max_mix_relative_l2=errors[0],
                max_injection_relative_l2=errors[1],
                **measure(x, modules),
            )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
