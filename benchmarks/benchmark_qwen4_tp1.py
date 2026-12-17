"""Measure Qwen4 TP1 W6A8 with warm activations and cold weights.

Use --dense for the four cache controls. The default times the routed MoE
from BF16 input and fixed top-8 metadata through weighted reduction. Supply
--traces for captured routes. Without traces we use synthetic hidden states
and checkpoint router weights. See docs/qwen4-tp1.md for the NPZ format.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import mxfp6


def checkpoint_reader(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = {}

    def read(name):
        shard = index["model.language_model.layers." + name]
        if shard not in shards:
            shards[shard] = safe_open(model / shard, framework="pt")
        return shards[shard].get_tensor("model.language_model.layers." + name)

    return read


def moe_layer(read, layer):
    prefix = f"{layer}.mlp."

    def stack(projections, suffix):
        return torch.stack(
            [
                torch.cat(
                    [
                        read(f"{prefix}experts.{i}.{proj}_proj.{suffix}")
                        for proj in projections
                    ]
                )
                for i in range(256)
            ]
        ).cuda()

    def weight(*projections):
        values = stack(projections, "weight")
        scales = stack(projections, "weight_scale")
        return values, mxfp6.pack_scales(scales.flatten(0, 1))

    return read(prefix + "gate.weight").cuda(), weight("gate", "up"), weight("down")


def time_graph(fn, count, args):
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


def prepared_time(fn, warm, count, args):
    """Evict L2 and touch the selected inputs outside every timed interval."""
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    eviction = torch.zeros(3 * l2, device="cuda", dtype=torch.uint8)
    events = [
        torch.cuda.Event(enable_timing=True, external=True) for _ in range(2 * count)
    ]

    def prepare(i):
        eviction.add_(1)
        for tensor in warm(i):
            # Force a device kernel read even for small buffers. A device
            # memcpy or memset can use a copy engine with different caching.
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


def probe_l2(read):
    """Expose a fixed GEMM sequence for single-counter Nsight Compute runs."""

    def stack(layer, suffix):
        return torch.cat(
            [
                read(f"{layer}.linear_attn.in_proj_{part}.{suffix}")
                for part in ("qkv", "z")
            ]
        ).cuda()

    weights = [
        (stack(i, "weight"), mxfp6.pack_scales(stack(i, "weight_scale")))
        for i in range(16)
        if i % 4 != 3
    ]
    hidden = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
    old = mxfp6.quantize_mxfp8(hidden)
    eviction = torch.zeros(
        3 * torch.cuda.get_device_properties(0).L2_cache_size,
        device="cuda",
        dtype=torch.uint8,
    )

    def run(layer, m, activation=None):
        w, sw = weights[layer]
        if activation is None:
            activation = mxfp6.quantize_mxfp8(hidden[:m])
        return torch.ops.mxfp6.gemm_w6a8(
            activation.values.view(torch.uint8),
            w,
            activation.scales,
            sw,
            m,
            12288,
            2048,
            1.0,
            torch.bfloat16,
        )

    for i in range(len(weights)):
        run(i, 1)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        # First 14 calls use 12 distinct layers, then repeat the last twice.
        for i in [*range(len(weights)), 11, 11]:
            run(i, 1)
        # Each triplet uses cold inputs, a fresh producer, then immediate reuse.
        for i in range(3):
            eviction.add_(1)
            run(i, 8, old)
            eviction.add_(1)
            run(i, 8)
            run(i, 8)
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


def bench_dense(read, args):
    projections = [
        ("0.linear_attn.in_proj_qkv", "0.linear_attn.in_proj_z"),
        ("3.self_attn.q_proj", "3.self_attn.k_proj", "3.self_attn.v_proj"),
        ("0.linear_attn.out_proj",),
        ("0.mlp.shared_expert.gate_proj", "0.mlp.shared_expert.up_proj"),
        ("0.mlp.shared_expert.down_proj",),
    ]
    for names in projections:
        w = torch.cat([read(p + ".weight") for p in names]).cuda()
        sw = mxfp6.pack_scales(
            torch.cat([read(p + ".weight_scale") for p in names]).cuda()
        )
        n, k = w.size(0), w.size(1) * 4 // 3
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        count = math.ceil(2 * l2 / (w.nbytes + sw.nbytes))
        ring = [(w.clone(), sw.clone()) for _ in range(count)]
        for m in args.batch_sizes:
            x = mxfp6.quantize_mxfp8(
                torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            )
            a = x.values.view(torch.uint8)

            def run(_, weight=w, weight_scales=sw):
                return torch.ops.mxfp6.gemm_w6a8(
                    a, weight, x.scales, weight_scales, m, n, k, 1.0, torch.bfloat16
                )

            result = dict(
                op="dense",
                m=m,
                n=n,
                k=k,
                config=mxfp6.select_w6a8_config(m, n, k).config_id,
            )
            # Touch identical byte counts in all four controls, using an
            # unrelated buffer in place of each operand meant to stay cold.
            cold_a = (a.clone(), x.scales.clone())
            for a_label, activations in (("hot", (a, x.scales)), ("cold", cold_a)):
                for w_label, weights in (("cold", ring[0]), ("hot", (w, sw))):
                    label = f"{a_label}_a_{w_label}_w_us"
                    buffers = weights + activations
                    result[label] = prepared_time(run, lambda _: buffers, 12, args)
            result["rotating_us"] = time_graph(lambda i: run(i, *ring[i]), count, args)
            if args.repeated:
                result["repeated_us"] = time_graph(run, count, args)
            print(json.dumps(result), flush=True)


def trace_inputs(path, layers, steps):
    with np.load(path) as trace:
        for step in steps:
            for i in range(len(layers)):
                key = f"s{step}_l{i}"
                ids = torch.from_numpy(trace[key + "_ids"]).int()
                scores = torch.from_numpy(trace[key + "_weights"]).float()
                if ids.ndim != 2 or ids.size(1) != 8 or scores.shape != ids.shape:
                    raise ValueError(f"Expected top-8 routes in {key}")
                if ids.min() < 0 or ids.max() >= 256:
                    raise ValueError(f"Invalid expert in {key}")
                hidden = trace[key + "_x"]
                if hidden.shape != (len(ids), 2048) or hidden.dtype != np.uint16:
                    raise ValueError(f"Expected BF16 bits as uint16 [M,2048] in {key}")
                x = torch.from_numpy(hidden).view(torch.bfloat16).cuda()
                yield x, scores.cuda(), ids.cuda()


def random_inputs(m, layers):
    for gate, _, _ in layers:
        hidden = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        scores, ids = (hidden @ gate.T).float().topk(8)
        yield hidden, scores.softmax(-1), ids.int()


def bench_routes(layers, inputs, source, args):
    m = len(inputs[0][0])
    routes = m * 8
    permuted = torch.empty(routes, 2048, device="cuda", dtype=torch.float8_e4m3fn)
    gate_up = torch.empty(routes, 1024, device="cuda", dtype=torch.bfloat16)
    routed = gate_up.new_empty(routes, 2048)
    output = gate_up.new_empty(m, 2048)
    counts = torch.stack([ids for _, _, ids in inputs]).cpu().flatten(1)
    hist = torch.stack([row.bincount(minlength=256) for row in counts]).float()
    active = (hist > 0).sum(1).float().mean().item()
    effective = (routes**2 / hist.square().sum(1)).mean().item()

    def run(i):
        hidden, scores, ids = inputs[i]
        _, w1, w2 = layers[i % len(layers)]
        x, s = mxfp6.quantize_mxfp8_logical(hidden)
        scales, eo, so, inv = mxfp6.route_mxfp8_out(x, s, ids, None, 256, permuted)
        mxfp6.grouped_gemm_w6a8_out(gate_up, permuted, scales, *w1, eo, so)
        a, sa, _ = mxfp6.silu_and_mul_mxfp8_grouped(gate_up, eo, so)
        mxfp6.grouped_gemm_w6a8_out(routed, a, sa, *w2, eo, so)
        mxfp6.moe_reduce_out(output, routed, scores, inv)

    rotating = time_graph(run, len(inputs), args)
    result = dict(
        op="routed",
        m=m,
        source=source,
        active=round(active, 2),
        effective=round(effective, 2),
        rotating_us=rotating,
    )
    result["hot_a_cold_w_us"] = prepared_time(
        run, inputs.__getitem__, len(inputs), args
    )
    if args.repeated:
        # Replay each layer in isolation, preserving the route distribution.
        hot = statistics.mean(
            time_graph(lambda _: run(i), 8, args) for i in range(len(inputs))
        )
        result["repeated_us"] = round(hot, 3)
    print(json.dumps(result), flush=True)


def bench_moe(read, args):
    layers = [moe_layer(read, i) for i in range(args.layers)]
    if args.traces:
        for path in args.traces:
            inputs = list(trace_inputs(path, layers, args.steps))
            for m in args.prefix_sizes or [len(inputs[0][0])]:
                if not 1 <= m <= len(inputs[0][0]):
                    raise ValueError(f"Invalid prefix size {m} for {path}")
                prefix = [(x[:m], scores[:m], ids[:m]) for x, scores, ids in inputs]
                bench_routes(layers, prefix, path.name, args)
    else:
        for m in args.batch_sizes:
            bench_routes(layers, list(random_inputs(m, layers)), "random-hidden", args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 512, 2048],
    )
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--traces", type=Path, nargs="+")
    mode.add_argument(
        "--probe-l2", action="store_true", help="Run the Nsight Compute probe"
    )
    parser.add_argument("--prefix-sizes", type=int, nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--repeated", action=argparse.BooleanOptionalAction, default=True
    )
    mode.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    if (
        not 1 <= args.layers <= 40
        or min(args.iterations, args.repeats, *args.batch_sizes) <= 0
    ):
        parser.error(
            "Use 1..40 layers and positive batch sizes, iterations and repeats"
        )
    if args.prefix_sizes and not args.traces:
        parser.error("--prefix-sizes requires --traces")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    mxfp6.load_library()
    print(
        json.dumps(
            dict(
                device=str(torch.cuda.get_device_properties(0)),
                layers=args.layers,
                steps=args.steps,
                iterations=args.iterations,
                repeats=args.repeats,
            )
        ),
        flush=True,
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.probe_l2:
            return probe_l2(checkpoint_reader(args.model))
        bench = bench_dense if args.dense else bench_moe
        bench(checkpoint_reader(args.model), args)


if __name__ == "__main__":
    main()
