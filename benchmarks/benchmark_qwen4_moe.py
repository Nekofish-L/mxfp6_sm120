"""Measure Qwen4 TP1 and TP2 MXFP6 MoE with real-trace replay and cache controls.

Supports:
  --tp 1 (I=512) and --tp 2 (I=256)
  --mode generic | qwen35 | fused | e2e_baseline | e2e
Reports hot-activation / cold-weight (prepared_time) and 40-layer rotating graph
timings across all real traces in build/tp1/capture/B64_C*_r0.npz.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import mxfp6


def checkpoint_reader(model: Path):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = {}

    def read(name: str) -> torch.Tensor:
        shard = index["model.language_model.layers." + name]
        if shard not in shards:
            shards[shard] = safe_open(model / shard, framework="pt")
        return shards[shard].get_tensor("model.language_model.layers." + name)

    return read


def moe_layer(read, layer: int, tp: int, include_shared: bool = False):
    prefix = f"{layer}.mlp."

    def stack(projections, suffix, is_w1: bool):
        experts = []
        for i in range(256):
            parts = []
            for proj in projections:
                t = read(f"{prefix}experts.{i}.{proj}_proj.{suffix}")
                if tp == 2:
                    if is_w1:
                        t = t[:256]
                    else:
                        t = t[:, : t.shape[1] // 2].contiguous()
                parts.append(t)
            experts.append(torch.cat(parts, dim=0))
        if include_shared:
            parts = []
            for proj in projections:
                t = read(f"{prefix}shared_expert.{proj}_proj.{suffix}")
                if tp == 2:
                    if is_w1:
                        t = t[:256]
                    else:
                        t = t[:, : t.shape[1] // 2].contiguous()
                parts.append(t)
            experts.append(torch.cat(parts, dim=0))
        return torch.stack(experts).cuda()

    def weight(projections, is_w1: bool):
        values = stack(projections, "weight", is_w1)
        scales_raw = stack(projections, "weight_scale", is_w1)
        n_exp = values.size(0)
        scales = mxfp6.pack_scales(scales_raw.flatten(0, 1))
        if include_shared:
            scales = scales.view(n_exp, -1)
        return values, scales

    gate = read(prefix + "gate.weight").cuda()
    if include_shared:
        sg = read(prefix + "shared_expert_gate.weight").cuda()
        gate = torch.cat([gate, sg], dim=0)
    return gate, weight(("gate", "up"), True), weight(("down",), False)


def time_graph(fn, count: int, args) -> float:
    for i in range(count):
        fn(i)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(count):
            fn(i)
    for _ in range(4):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(args.repeats):
        start.record()
        for _ in range(args.iterations):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (count * args.iterations))
    return round(statistics.median(samples), 3)


def prepared_time(fn, warm, count: int, args) -> float:
    """Evict L2 and touch the selected inputs outside every timed interval."""
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    eviction = torch.zeros(3 * l2, device="cuda", dtype=torch.uint8)
    events = [
        torch.cuda.Event(enable_timing=True, external=True) for _ in range(2 * count)
    ]

    def prepare(i: int):
        eviction.add_(1)
        for tensor in warm(i):
            torch.bitwise_xor(tensor.view(torch.uint8), 0)

    prepare(0)
    fn(0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(count):
            prepare(i)
            events[2 * i].record()
            fn(i)
            events[2 * i + 1].record()
    graph.replay()
    samples = []
    for _ in range(args.repeats):
        elapsed = []
        for _ in range(args.iterations):
            graph.replay()
            events[-1].synchronize()
            elapsed.extend(
                events[2 * i].elapsed_time(events[2 * i + 1]) for i in range(count)
            )
        samples.append(1000 * statistics.mean(elapsed))
    return round(statistics.median(samples), 3)


def trace_inputs(path: Path, num_layers: int, steps: list[int]):
    with np.load(path) as trace:
        for step in steps:
            for i in range(num_layers):
                key = f"s{step}_l{i}"
                ids = torch.from_numpy(trace[key + "_ids"]).int()
                scores = torch.from_numpy(trace[key + "_weights"]).float()
                hidden = trace[key + "_x"]
                x = torch.from_numpy(hidden).view(torch.bfloat16).cuda()
                yield x, scores.cuda(), ids.cuda()


def random_inputs(m: int, layers):
    for gate, _, _ in layers:
        hidden = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        scores, ids = (hidden @ gate[:256].T).float().topk(8)
        yield hidden, scores.softmax(-1), ids.int()


def bench_routes(layers, inputs, source: str, args):
    m = len(inputs[0][0])
    tp = args.tp
    inter = 512 if tp == 1 else 256
    mode = args.mode
    routes = m * 8

    counts = torch.stack([ids for _, _, ids in inputs]).cpu().flatten(1)
    hist = torch.stack([row.bincount(minlength=256) for row in counts]).float()
    active = (hist > 0).sum(1).float().mean().item()
    effective = (routes**2 / hist.square().sum(1)).mean().item()

    if mode == "generic":
        permuted = torch.empty(routes, 2048, device="cuda", dtype=torch.float8_e4m3fn)
        gate_up = torch.empty(routes, 2 * inter, device="cuda", dtype=torch.bfloat16)
        routed = gate_up.new_empty(routes, 2048)
        output = gate_up.new_empty(m, 2048)

        def run(i: int):
            hidden, scores, ids = inputs[i]
            _, w1, w2 = layers[i % len(layers)]
            x, s = mxfp6.quantize_mxfp8_logical(hidden)
            scales, eo, so, inv = mxfp6.route_mxfp8_out(x, s, ids, None, 256, permuted)
            mxfp6.grouped_gemm_w6a8_out(gate_up, permuted, scales, *w1, eo, so)
            a, sa, _ = mxfp6.silu_and_mul_mxfp8_grouped(gate_up, eo, so)
            mxfp6.grouped_gemm_w6a8_out(routed, a, sa, *w2, eo, so)
            mxfp6.moe_reduce_out(output, routed, scores, inv)

        warm_fn = inputs.__getitem__

    elif mode == "qwen35":
        if tp != 2:
            raise ValueError("--mode qwen35 requires --tp 2")
        if m in (1, 2, 4):
            ws_q = torch.empty((m, 2048), device="cuda", dtype=torch.uint8)
            ws_ls = torch.empty((m, 64), device="cuda", dtype=torch.uint8)
            ws_rl = torch.empty((m, 256), device="cuda", dtype=torch.bfloat16)
            ws_tw = torch.empty((m, 8), device="cuda", dtype=torch.float32)
            ws_ti = torch.empty((m, 8), device="cuda", dtype=torch.int32)
            ws_sg = torch.empty((m,), device="cuda", dtype=torch.bfloat16)
            ws_w1p = torch.empty(
                (576 if m == 4 else 288, 64), device="cuda", dtype=torch.float32
            )
            ws_act = torch.empty((m * 9, 256), device="cuda", dtype=torch.uint8)
            ws_acts = torch.empty((m * 9, 8), device="cuda", dtype=torch.uint8)
            ws_w2p = torch.empty((256, 9, 16), device="cuda", dtype=torch.float32)
            ws_out = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16)

            def run(i: int):
                hidden, _, _ = inputs[i]
                comb_gate, w1, w2 = layers[i % len(layers)]
                mxfp6.qwen35_router_quant_out(
                    ws_q, ws_ls, ws_rl, ws_tw, ws_ti, ws_sg, hidden, comb_gate, renormalize=True
                )
                mxfp6.qwen35_w1_splitk_silu_mxfp8_out(
                    ws_act, ws_acts, ws_w1p, ws_q, ws_ls, w1[0], w1[1], ws_ti
                )
                if m == 1:
                    mxfp6.qwen35_w2_splitk_reduce_out(
                        ws_out, ws_w2p, ws_act, ws_acts, w2[0], w2[1], ws_ti, ws_tw, ws_sg
                    )
                else:
                    mxfp6.array_gemm_w6a8_reduce_out(
                        ws_out,
                        ws_act,
                        ws_acts,
                        w2[0],
                        w2[1],
                        ws_ti,
                        ws_tw,
                        ws_sg,
                        use_packed_vector_loads=(m == 4),
                    )

            warm_fn = lambda i: (inputs[i][0],)
        else:
            s13, s2 = mxfp6.qwen35_grouped_workspace_shapes(m)
            out = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16)
            w13 = torch.empty(s13, device="cuda", dtype=torch.bfloat16)
            w2buf = torch.empty(s2, device="cuda", dtype=torch.bfloat16)
            ws = mxfp6.Qwen35GroupedWorkspace.from_storage(out, w13, w2buf)
            logits_list = [
                (inputs[i][0] @ layers[i % len(layers)][0][:256].T).contiguous()
                for i in range(len(inputs))
            ]

            def run(i: int):
                hidden = inputs[i][0]
                logits = logits_list[i]
                _, w1, w2 = layers[i % len(layers)]
                w1_r = (w1[0][:256], w1[1][:256].flatten())
                w2_r = (w2[0][:256], w2[1][:256].flatten())
                mxfp6.qwen35_grouped_moe_logits_out(
                    ws, out, hidden, logits, *w1_r, *w2_r, renormalize=True
                )

            warm_fn = lambda i: (inputs[i][0], logits_list[i])

    elif mode == "fused":
        output = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16)

        def run(i: int):
            hidden, scores, ids = inputs[i]
            _, w1, w2 = layers[i % len(layers)]
            mxfp6.moe_routed_w6a8_out(
                output, hidden, w1[0], w1[1], w2[0], w2[1], scores, ids
            )

        warm_fn = inputs.__getitem__

    elif mode == "e2e":
        output = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16)

        def run(i: int):
            hidden, _, _ = inputs[i]
            comb_gate, w1, w2 = layers[i % len(layers)]
            mxfp6.moe_layer_w6a8_out(
                output, hidden, comb_gate, w1[0], w1[1], w2[0], w2[1], renormalize=True
            )

        warm_fn = lambda i: (inputs[i][0],)

    elif mode == "e2e_baseline":
        packed_layers = []
        for comb_gate, w1, w2 in layers:
            gate_r = comb_gate[:256].contiguous()
            gate_s = comb_gate[256:257].contiguous()
            sh_w1 = mxfp6.PackedMXFP6Tensor(
                w1[0][256].contiguous(), w1[1][256].contiguous(), 2 * inter, 2048
            )
            sh_w2 = mxfp6.PackedMXFP6Tensor(
                w2[0][256].contiguous(), w2[1][256].contiguous(), 2048, inter
            )
            w1_r = (w1[0][:256].contiguous(), w1[1][:256].flatten().contiguous())
            w2_r = (w2[0][:256].contiguous(), w2[1][:256].flatten().contiguous())
            packed_layers.append((comb_gate, gate_r, gate_s, sh_w1, sh_w2, w1_r, w2_r))

        if tp == 2 and m in (1, 2, 4):
            ws_q = torch.empty((m, 2048), device="cuda", dtype=torch.uint8)
            ws_ls = torch.empty((m, 64), device="cuda", dtype=torch.uint8)
            ws_rl = torch.empty((m, 256), device="cuda", dtype=torch.bfloat16)
            ws_tw = torch.empty((m, 8), device="cuda", dtype=torch.float32)
            ws_ti = torch.empty((m, 8), device="cuda", dtype=torch.int32)
            ws_sg = torch.empty((m,), device="cuda", dtype=torch.bfloat16)
            ws_w1p = torch.empty(
                (576 if m == 4 else 288, 64), device="cuda", dtype=torch.float32
            )
            ws_act = torch.empty((m * 9, 256), device="cuda", dtype=torch.uint8)
            ws_acts = torch.empty((m * 9, 8), device="cuda", dtype=torch.uint8)
            ws_w2p = torch.empty((256, 9, 16), device="cuda", dtype=torch.float32)
            ws_out = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16)

            def run(i: int):
                hidden = inputs[i][0]
                comb_gate = packed_layers[i % len(packed_layers)][0]
                _, w1, w2 = layers[i % len(layers)]
                mxfp6.qwen35_router_quant_out(
                    ws_q, ws_ls, ws_rl, ws_tw, ws_ti, ws_sg, hidden, comb_gate, renormalize=True
                )
                mxfp6.qwen35_w1_splitk_silu_mxfp8_out(
                    ws_act, ws_acts, ws_w1p, ws_q, ws_ls, w1[0], w1[1], ws_ti
                )
                if m == 1:
                    mxfp6.qwen35_w2_splitk_reduce_out(
                        ws_out, ws_w2p, ws_act, ws_acts, w2[0], w2[1], ws_ti, ws_tw, ws_sg
                    )
                else:
                    mxfp6.array_gemm_w6a8_reduce_out(
                        ws_out, ws_act, ws_acts, w2[0], w2[1], ws_ti, ws_tw, ws_sg,
                        use_packed_vector_loads=(m == 4),
                    )
        elif tp == 2:
            s13, s2 = mxfp6.qwen35_grouped_workspace_shapes(m)
            out = torch.empty((m, 2048), device="cuda", dtype=torch.bfloat16)
            w13 = torch.empty(s13, device="cuda", dtype=torch.bfloat16)
            w2buf = torch.empty(s2, device="cuda", dtype=torch.bfloat16)
            ws = mxfp6.Qwen35GroupedWorkspace.from_storage(out, w13, w2buf)
            gl = torch.empty((m, 256), device="cuda", dtype=torch.bfloat16)
            sg = torch.empty((m, 1), device="cuda", dtype=torch.bfloat16)

            def run(i: int):
                hidden = inputs[i][0]
                _, gate_r, gate_s, sh_w1, sh_w2, w1_r, w2_r = packed_layers[i % len(packed_layers)]
                torch.mm(hidden, gate_r.T, out=gl)
                torch.mm(hidden, gate_s.T, out=sg)
                sh_gup = mxfp6.gemm_from_float(hidden, sh_w1, out_dtype=torch.bfloat16)
                sh_out = mxfp6.gemm_from_swiglu(sh_gup, sh_w2, out_dtype=torch.bfloat16)
                sh_out.mul_(torch.sigmoid(sg))
                mxfp6.qwen35_grouped_moe_logits_out(
                    ws, out, hidden, gl, *w1_r, *w2_r, shared_output=sh_out, renormalize=True
                )
        else:
            permuted = torch.empty(routes, 2048, device="cuda", dtype=torch.float8_e4m3fn)
            gate_up = torch.empty(routes, 2 * inter, device="cuda", dtype=torch.bfloat16)
            routed = gate_up.new_empty(routes, 2048)
            output = gate_up.new_empty(m, 2048)
            gl = torch.empty((m, 256), device="cuda", dtype=torch.bfloat16)
            sg = torch.empty((m, 1), device="cuda", dtype=torch.bfloat16)

            def run(i: int):
                hidden = inputs[i][0]
                _, gate_r, gate_s, sh_w1, sh_w2, w1_r, w2_r = packed_layers[i % len(packed_layers)]
                torch.mm(hidden, gate_r.T, out=gl)
                torch.mm(hidden, gate_s.T, out=sg)
                probs = gl.float().softmax(-1)
                tw, ti = probs.topk(8, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                sh_gup = mxfp6.gemm_from_float(hidden, sh_w1, out_dtype=torch.bfloat16)
                sh_out = mxfp6.gemm_from_swiglu(sh_gup, sh_w2, out_dtype=torch.bfloat16)
                xq, xs = mxfp6.quantize_mxfp8_logical(hidden)
                scales, eo, so, inv = mxfp6.route_mxfp8_out(xq, xs, ti.int(), None, 256, permuted)
                mxfp6.grouped_gemm_w6a8_out(gate_up, permuted, scales, *w1_r, eo, so)
                a, sa, _ = mxfp6.silu_and_mul_mxfp8_grouped(gate_up, eo, so)
                mxfp6.grouped_gemm_w6a8_out(routed, a, sa, *w2_r, eo, so)
                mxfp6.moe_reduce_out(output, routed, tw, inv, shared_output=sh_out, shared_gate=sg)

        warm_fn = lambda i: (inputs[i][0],)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    rotating = time_graph(run, len(inputs), args)
    hot_cold = prepared_time(run, warm_fn, len(inputs), args)
    # Effective weight bytes read per layer (values + scales):
    # TP1: W1=1024*2048*0.8125=1.6777MB, W2=2048*512*0.8125=0.8389MB -> 2.5166MB/expert
    # Wait: scales are 64 bytes/row (W1) or 8 bytes/row (W2):
    # TP1 W1 = 1024*(1536+64)=1.6384 MB, W2 = 2048*(384+8)=0.8028 MB => 2.4412 MB/expert
    # TP2 W1 = 512*(1536+64)=0.8192 MB, W2 = 2048*(192+8)=0.4096 MB => 1.2288 MB/expert
    bytes_per_exp = (2457600.0 if tp == 1 else 1228800.0)
    is_e2e = mode in ("e2e", "e2e_baseline")
    eff_exp = active + (1.0 if (is_e2e or (mode == "qwen35" and m in (1, 2, 4))) else 0.0)
    extra_gate = (257.0 * 2048.0 * 2.0) if is_e2e else 0.0
    gbps = round((eff_exp * bytes_per_exp + extra_gate) / (hot_cold * 1e3), 1)
    result = dict(
        op="e2e" if is_e2e else "routed",
        tp=tp,
        mode=mode,
        m=m,
        source=source,
        active=round(active, 2),
        effective=round(effective, 2),
        rotating_us=rotating,
        hot_a_cold_w_us=hot_cold,
        eff_gbps=gbps,
    )
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--mode",
        choices=["generic", "qwen35", "fused", "e2e_baseline", "e2e"],
        default="generic",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64],
    )
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--traces", type=Path, nargs="+")
    parser.add_argument("--prefix-sizes", type=int, nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(42)
    mxfp6.load_library()
    include_shared = (args.mode == "qwen35" and args.tp == 2) or args.mode in ("e2e", "e2e_baseline")
    read = checkpoint_reader(args.model)
    layers = [
        moe_layer(read, i, args.tp, include_shared=include_shared)
        for i in range(args.layers)
    ]

    with torch.cuda.stream(torch.cuda.Stream()):
        if args.traces:
            for path in args.traces:
                inputs = list(trace_inputs(path, args.layers, args.steps))
                for m in args.prefix_sizes or [len(inputs[0][0])]:
                    prefix = [(x[:m], s[:m], ids[:m]) for x, s, ids in inputs]
                    bench_routes(layers, prefix, path.name, args)
        else:
            for m in args.batch_sizes:
                bench_routes(layers, list(random_inputs(m, layers)), "random-hidden", args)


if __name__ == "__main__":
    main()
