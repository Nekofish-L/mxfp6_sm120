from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import mxfp6


def _ref_routed_moe(
    hidden: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_output: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    b, h = hidden.shape
    xq, xs = mxfp6.quantize_mxfp8_logical(hidden)
    perm = torch.empty((b * 8, h), device=hidden.device, dtype=torch.float8_e4m3fn)
    ps, eo, so, inv = mxfp6.route_mxfp8_out(xq, xs, topk_ids.int(), None, 256, perm, False)
    gup = torch.empty((b * 8, w1.shape[1]), device=hidden.device, dtype=torch.bfloat16)
    mxfp6.grouped_gemm_w6a8_out(gup, perm, ps, w1[:256], w1_scales[:256], eo, so)
    a, sa, _ = mxfp6.silu_and_mul_mxfp8_grouped(gup, eo, so)
    routed = torch.empty((b * 8, h), device=hidden.device, dtype=torch.bfloat16)
    mxfp6.grouped_gemm_w6a8_out(routed, a, sa, w2[:256], w2_scales[:256], eo, so)
    out = torch.empty((b, h), device=hidden.device, dtype=torch.bfloat16)
    mxfp6.moe_reduce_out(out, routed, topk_weights, inv, shared_output, shared_gate)
    return out


def _ref_full_layer(
    hidden: torch.Tensor,
    combined_gate: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    renormalize: bool = True,
) -> torch.Tensor:
    b, h = hidden.shape
    logits = hidden @ combined_gate.T
    probs = logits[:, :256].float().softmax(-1)
    tw, ti = probs.topk(8, dim=-1)
    if renormalize:
        tw = tw / tw.sum(-1, keepdim=True)
    xq, xs = mxfp6.quantize_mxfp8_logical(hidden)
    perm = torch.empty((b * 9, h), device=hidden.device, dtype=torch.float8_e4m3fn)
    ps, eo, so, inv = mxfp6.route_mxfp8_out(xq, xs, ti.int(), None, 257, perm, True)
    gup = torch.empty((b * 9, w1.shape[1]), device=hidden.device, dtype=torch.bfloat16)
    mxfp6.grouped_gemm_w6a8_out(gup, perm, ps, w1, w1_scales, eo, so)
    a, sa, _ = mxfp6.silu_and_mul_mxfp8_grouped(gup, eo, so)
    r_all = torch.empty((b * 9, h), device=hidden.device, dtype=torch.bfloat16)
    mxfp6.grouped_gemm_w6a8_out(r_all, a, sa, w2, w2_scales, eo, so)
    out = torch.empty((b, h), device=hidden.device, dtype=torch.bfloat16)
    mxfp6.moe_reduce_out(
        out,
        r_all[: b * 8],
        tw,
        inv,
        r_all[b * 8 :],
        logits[:, 256:257].contiguous(),
    )
    return out


def _make_weights(inter: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    e, h = 257, 2048
    gate = torch.randn((e, h), device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    w1 = torch.randint(0, 256, (e, 2 * inter, h * 3 // 4), device="cuda", dtype=torch.uint8, generator=g)
    w1s = torch.randint(124, 128, (e, 2 * inter, h // 32), device="cuda", dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (e, h, inter * 3 // 4), device="cuda", dtype=torch.uint8, generator=g)
    w2s = torch.randint(124, 128, (e, h, inter // 32), device="cuda", dtype=torch.uint8, generator=g)
    return gate, w1, w1s, w2, w2s


@pytest.mark.parametrize("inter", [256, 512])
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 33, 64, 128, 130])
def test_moe_routed_parity_batches(inter: int, batch: int):
    torch.manual_seed(100 + batch + inter)
    _, w1, w1s, w2, w2s = _make_weights(inter, seed=inter)
    hidden = torch.randn((batch, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.argsort(torch.rand((batch, 256), device="cuda"), dim=-1)[:, :8].to(torch.int32).contiguous()
    weights = torch.rand((batch, 8), device="cuda", dtype=torch.float32)
    weights = weights / weights.sum(-1, keepdim=True)

    out = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
    mxfp6.moe_routed_w6a8_out(out, hidden, w1, w1s, w2, w2s, weights, ids)
    ref = _ref_routed_moe(hidden, w1, w1s, w2, w2s, weights, ids)
    rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
    assert rel < 0.02, f"inter={inter} B={batch} rel={rel}"


@pytest.mark.parametrize("inter", [256, 512])
@pytest.mark.parametrize("batch", [1, 7, 8, 9, 15, 16, 17, 32, 33, 64])
def test_moe_routed_extreme_skew(inter: int, batch: int):
    _, w1, w1s, w2, w2s = _make_weights(inter, seed=77 + inter)
    hidden = torch.randn((batch, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    # Route all tokens to the exact same 8 hot experts (expert count = batch).
    ids = torch.arange(8, device="cuda", dtype=torch.int32).unsqueeze(0).expand(batch, 8).contiguous()
    weights = torch.full((batch, 8), 0.125, device="cuda", dtype=torch.float32)

    out = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
    mxfp6.moe_routed_w6a8_out(out, hidden, w1, w1s, w2, w2s, weights, ids)
    ref = _ref_routed_moe(hidden, w1, w1s, w2, w2s, weights, ids)
    rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
    assert rel < 0.02, f"skew inter={inter} B={batch} rel={rel}"


@pytest.mark.parametrize("inter", [256, 512])
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8, 16, 33, 64, 128, 130])
@pytest.mark.parametrize("renorm", [True, False])
def test_moe_layer_parity(inter: int, batch: int, renorm: bool):
    torch.manual_seed(200 + batch + inter)
    gate, w1, w1s, w2, w2s = _make_weights(inter, seed=inter + 10)
    hidden = torch.randn((batch, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    # Add a clear margin to a dedicated feature slice so top-8 expert selection
    # is separated well above 1-ULP BF16/FP32 GEMV vs Tensor Core rounding.
    hidden[:, :8] = 2.5
    gate[:8, :8] = 2.0 * torch.eye(8, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
    mxfp6.moe_layer_w6a8_out(out, hidden, gate, w1, w1s, w2, w2s, renormalize=renorm)
    ref = _ref_full_layer(hidden, gate, w1, w1s, w2, w2s, renormalize=renorm)
    rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
    assert rel < 0.02, f"layer inter={inter} B={batch} renorm={renorm} rel={rel}"


@pytest.mark.parametrize("inter", [256, 512])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_moe_layer_exact_router_matched(inter: int, batch: int):
    torch.manual_seed(300 + batch + inter)
    gate, w1, w1s, w2, w2s = _make_weights(inter, seed=inter + 20)
    hidden = torch.randn((batch, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    out = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
    mxfp6.moe_layer_w6a8_out(out, hidden, gate, w1, w1s, w2, w2s, renormalize=True)

    q = torch.empty((batch, 2048), device="cuda", dtype=torch.uint8)
    ls = torch.empty((batch, 64), device="cuda", dtype=torch.uint8)
    rl = torch.empty((batch, 256), device="cuda", dtype=torch.bfloat16)
    tw = torch.empty((batch, 8), device="cuda", dtype=torch.float32)
    ti = torch.empty((batch, 8), device="cuda", dtype=torch.int32)
    sg = torch.empty((batch,), device="cuda", dtype=torch.bfloat16)
    mxfp6.qwen35_router_quant_out(q, ls, rl, tw, ti, sg, hidden, gate, renormalize=True)
    perm = torch.empty((batch * 9, 2048), device="cuda", dtype=torch.float8_e4m3fn)
    ps, eo, so, inv = mxfp6.route_mxfp8_out(q.view(torch.float8_e4m3fn), ls, ti, None, 257, perm, True)
    gup = torch.empty((batch * 9, 2 * inter), device="cuda", dtype=torch.bfloat16)
    mxfp6.grouped_gemm_w6a8_out(gup, perm, ps, w1, w1s, eo, so)
    a, sa, _ = mxfp6.silu_and_mul_mxfp8_grouped(gup, eo, so)
    r_all = torch.empty((batch * 9, 2048), device="cuda", dtype=torch.bfloat16)
    mxfp6.grouped_gemm_w6a8_out(r_all, a, sa, w2, w2s, eo, so)
    ref = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
    mxfp6.moe_reduce_out(ref, r_all[: batch * 8], tw, inv, r_all[batch * 8 :], sg)
    rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
    assert rel < 0.01, f"router-matched inter={inter} B={batch} rel={rel}"


@pytest.mark.parametrize("trace_name", ["B64_Ccsv0_r0.npz", "B64_Cen1_r0.npz"])
@pytest.mark.parametrize("inter", [256, 512])
def test_moe_real_trace_slice(trace_name: str, inter: int):
    trace_path = Path("build/tp1/capture") / trace_name
    if not trace_path.exists():
        pytest.skip(f"Missing real trace: {trace_path}")
    data = np.load(trace_path)
    hidden = torch.from_numpy(data["s0_l0_x"]).view(torch.bfloat16).cuda().contiguous()
    ids = torch.from_numpy(data["s0_l0_ids"]).int().cuda().contiguous()
    weights = torch.from_numpy(data["s0_l0_weights"]).float().cuda().contiguous()

    _, w1, w1s, w2, w2s = _make_weights(inter, seed=inter + 99)
    for b in (1, 2, 4, 8, 16, 32, 64):
        out = torch.empty((b, 2048), device="cuda", dtype=torch.bfloat16)
        mxfp6.moe_routed_w6a8_out(
            out, hidden[:b].contiguous(), w1, w1s, w2, w2s,
            weights[:b].contiguous(), ids[:b].contiguous(),
        )
        ref = _ref_routed_moe(
            hidden[:b].contiguous(), w1, w1s, w2, w2s,
            weights[:b].contiguous(), ids[:b].contiguous(),
        )
        rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
        assert rel < 0.02, f"trace={trace_name} inter={inter} B={b} rel={rel}"


@pytest.mark.parametrize("inter", [256, 512])
@pytest.mark.parametrize("batch", [1, 8, 64])
def test_cuda_graph_capture_and_mutated_replay(inter: int, batch: int):
    gate, w1, w1s, w2, w2s = _make_weights(inter, seed=inter + 303)
    hidden = torch.randn((batch, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.argsort(torch.rand((batch, 256), device="cuda"), dim=-1)[:, :8].to(torch.int32).contiguous()
    weights = torch.full((batch, 8), 0.125, device="cuda", dtype=torch.float32)

    out_routed = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
    out_layer = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)

    # Warmup outside capture so per-stream workspace allocates cleanly.
    for _ in range(2):
        mxfp6.moe_routed_w6a8_out(out_routed, hidden, w1, w1s, w2, w2s, weights, ids)
        mxfp6.moe_layer_w6a8_out(out_layer, hidden, gate, w1, w1s, w2, w2s, True)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mxfp6.moe_routed_w6a8_out(out_routed, hidden, w1, w1s, w2, w2s, weights, ids)
        mxfp6.moe_layer_w6a8_out(out_layer, hidden, gate, w1, w1s, w2, w2s, True)

    for step in range(3):
        hidden.copy_(torch.randn_like(hidden) * 0.2)
        # Disjoint expert sets on every replay to verify route planning runs live inside graph.
        base = (step * 40) % 240
        new_ids = torch.arange(base, base + 8, device="cuda", dtype=torch.int32).unsqueeze(0).expand(batch, 8)
        ids.copy_(new_ids)
        w_new = torch.linspace(0.05, 0.2, 8, device="cuda", dtype=torch.float32).unsqueeze(0).expand(batch, 8)
        weights.copy_(w_new / w_new.sum(-1, keepdim=True))

        graph.replay()
        torch.cuda.synchronize()

        ref_r = _ref_routed_moe(hidden, w1, w1s, w2, w2s, weights, ids)
        rel_r = (out_routed - ref_r).abs().max().item() / (ref_r.abs().max().item() + 1e-6)
        assert rel_r < 0.02, f"graph routed replay={step} inter={inter} B={batch} rel={rel_r}"

        ref_l = _ref_full_layer(hidden, gate, w1, w1s, w2, w2s, True)
        cos_l = torch.nn.functional.cosine_similarity(
            out_layer.float().flatten(), ref_l.float().flatten(), dim=0
        ).item()
        assert cos_l > 0.99, f"graph layer replay={step} inter={inter} B={batch} cos={cos_l}"
