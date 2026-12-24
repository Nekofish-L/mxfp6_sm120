"""Compare compact routing, expert arithmetic and changing-input graph replay."""

from dataclasses import replace

import pytest
import torch

import mxfp6


@pytest.fixture(scope="module")
def weights():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    generator = torch.Generator(device="cuda").manual_seed(735)
    options = dict(device="cuda", dtype=torch.uint8)
    return (
        torch.randint(256, (256, 512, 1536), generator=generator, **options),
        torch.full((256, 512 * 64), 119, **options),
        torch.randint(256, (256, 2048, 192), generator=generator, **options),
        torch.full((256, 2048 * 8), 119, **options),
    )


def _workspace(hidden):
    shapes = mxfp6.qwen35_grouped_workspace_shapes(len(hidden))
    output = torch.empty_like(hidden)
    first, second = [hidden.new_empty(shape) for shape in shapes]
    return mxfp6.Qwen35GroupedWorkspace.from_storage(output, first, second), output


def _generic_router(logits):
    # Spell out FP32 addition order. Each lane sums eight adjacent logits,
    # then performs the full-warp XOR reduction before top-8 renormalization.
    values = logits.float()
    probabilities = (values - values.amax(dim=1, keepdim=True)).exp()
    lanes = probabilities.reshape(len(logits), 32, 8)
    lane_sums = lanes[:, :, 0]
    for column in range(1, 8):
        lane_sums = lane_sums + lanes[:, :, column]
    lane_ids = torch.arange(32, device=logits.device)
    for mask in (16, 8, 4, 2, 1):
        lane_sums = lane_sums + lane_sums[:, lane_ids ^ mask]
    probabilities = (lanes * lane_sums.reciprocal().unsqueeze(-1)).flatten(1)
    probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=0.0, neginf=0.0)
    ids = probabilities.argsort(dim=1, descending=True, stable=True)[:, :8].contiguous()
    selected = probabilities.gather(1, ids)
    total = selected[:, 0]
    for slot in range(1, 8):
        total = total + selected[:, slot]
    inverse = torch.where(total > 0, total.reciprocal(), 0.0)
    return ids.int(), selected * inverse[:, None]


def _route_scales(scales, ids, inverse, offsets, scale_offsets):
    experts = ids.flatten().long()
    row = (scale_offsets[experts] + inverse - offsets[experts])[:, None]
    group = torch.arange(8, device=ids.device)[None, :]
    indices = (row // 128 * 2 + group // 4) * 512 + row % 32 * 16 + row % 128 // 32 * 4
    return scales.flatten()[indices + group % 4]


def test_qwen4_m64_is_explicit(monkeypatch):
    """The shared 512-route geometry must not select Qwen4 for Qwen3.5."""
    from mxfp6 import qwen4, qwen35

    calls = []
    monkeypatch.setattr(qwen4, "load_library", lambda: None)
    monkeypatch.setattr(qwen35, "qwen35_topk_quant_route_out", lambda *a, **kw: None)
    monkeypatch.setattr(qwen35, "grouped_gemm_w6a8_out", lambda *a, **kw: None)
    monkeypatch.setattr(
        qwen35, "qwen35_grouped_w1_silu_mxfp8_out", lambda *a, **kw: calls.append("qwen35")
    )
    monkeypatch.setattr(
        torch.ops.mxfp6, "qwen4_m64_grouped_w1_silu_mxfp8_out",
        lambda *a, **kw: calls.append("qwen4"), raising=False,
    )
    hidden = torch.empty(64, 2048, dtype=torch.bfloat16)
    ws, _ = _workspace(hidden)
    mxfp6.qwen35_grouped_gemm_out(ws, hidden, None, None, None, None, None)
    mxfp6.qwen4_m64_grouped_gemm_out(ws, hidden, None, None, None, None, None)
    with pytest.raises(ValueError, match="Qwen4 M64"):
        mxfp6.qwen4_m64_grouped_gemm_out(ws, hidden[:63], None, None, None, None, None)
    assert calls == ["qwen35", "qwen4"]


@pytest.mark.parametrize("renormalize", [True, False])
def test_qwen4_m64_matches_direct_w1_eager_and_graph(weights, renormalize):
    generator = torch.Generator(device="cuda").manual_seed(64)
    hidden = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16, generator=generator)
    logits = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
    w1, s1, w2, s2 = weights
    # Vary the scale across K so rounding can distinguish the two W1 orders.
    s1 = torch.empty_like(s1).random_(115, 124, generator=generator)
    ws, out = _workspace(hidden)
    ref, expected = _workspace(hidden)
    # Direct routing needs separate input and permuted activation storage.
    q = torch.empty_like(ref.quantized)
    packed = torch.empty_like(ref.packed_input_scales)
    gate_up = hidden.new_empty((512, 512))

    def run():
        mxfp6.qwen4_m64_grouped_gemm_out(ws, hidden, logits, w1, s1, w2, s2, renormalize)
        mxfp6.qwen35_grouped_reduce_out(ws, out)

    def check():
        mxfp6.qwen35_topk_quant_route_out(
            q, ref.input_scales, packed, ref.topk_weights, ref.topk_ids,
            ref.permuted, ref.grouped_input_scales, ref.expert_cursors,
            ref.expert_offsets, ref.scale_offsets, ref.inverse_permutation,
            hidden, logits, grouped_output=gate_up, weight=w1, weight_scales=s1,
            renormalize=renormalize,
        )
        mxfp6.silu_and_mul_mxfp8_grouped_out(
            ref.activated, ref.activated_scales, gate_up,
            ref.expert_offsets, ref.scale_offsets, use_pdl=True,
        )
        mxfp6.grouped_gemm_w6a8_out(
            ref.routed_output, ref.activated, ref.activated_scales, w2, s2,
            ref.expert_offsets, ref.scale_offsets, tile_n=-11, use_pdl=True,
        )
        mxfp6.qwen35_grouped_reduce_out(ref, expected)
        assert torch.equal(ws.topk_ids, ref.topk_ids)
        assert torch.equal(ws.topk_weights, ref.topk_weights)
        rows, ref_rows = ws.inverse_permutation.long(), ref.inverse_permutation.long()
        assert torch.equal(ws.activated[rows], ref.activated[ref_rows])
        assert torch.equal(
            _route_scales(ws.activated_scales, ws.topk_ids, rows, ws.expert_offsets, ws.scale_offsets),
            _route_scales(ref.activated_scales, ref.topk_ids, ref_rows, ref.expert_offsets, ref.scale_offsets),
        )
        assert torch.equal(ws.routed_output[rows].view(torch.uint8), ref.routed_output[ref_rows].view(torch.uint8))
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for active in (8, 48, 256):
            hidden.normal_(generator=generator)
            logits.normal_(generator=generator)
            logits[:, active:].fill_(-128)
            graph.replay()
            check()
    stream.synchronize()


def _assert_matches_grouped(workspace, output, hidden, logits, weights):
    ids, topk = _generic_router(logits)
    w1, s1, w2, s2 = weights
    quantized, logical = mxfp6.quantize_mxfp8_logical(hidden)
    permuted = torch.empty_like(workspace.permuted)
    packed, offsets, scale_offsets, inverse = mxfp6.route_mxfp8_out(
        quantized, logical, ids, None, 256, permuted
    )
    gate_up = hidden.new_empty((ids.numel(), 512))
    # Use sequential K-reduction (tile_n=64) so reference gate_up matches fused W1 FP32 order bit-for-bit.
    mxfp6.grouped_gemm_w6a8_out(gate_up, permuted, packed, w1, s1, offsets, scale_offsets, tile_n=64)
    activated, scales, _ = mxfp6.silu_and_mul_mxfp8_grouped(gate_up, offsets, scale_offsets)
    routed = torch.empty_like(workspace.routed_output)
    mxfp6.grouped_gemm_w6a8_out(routed, activated, scales, w2, s2, offsets, scale_offsets)
    reference = torch.empty_like(output)
    mxfp6.moe_reduce_out(reference, routed, topk, inverse)

    # Atomic placement can reorder rows within an expert. Compare each token/slot.
    actual_rows = workspace.inverse_permutation.flatten().long()
    ref_rows = inverse.flatten().long()
    route_ids = torch.arange(ids.numel(), device=ids.device)
    assert torch.equal(actual_rows.sort().values, route_ids)
    assert torch.equal(workspace.source_tokens[actual_rows], (route_ids // 8).int())
    assert torch.equal(workspace.expert_offsets, offsets)
    assert torch.equal(workspace.scale_offsets, scale_offsets)
    assert torch.equal(workspace.topk_ids, ids)
    assert torch.equal(workspace.topk_weights.view(torch.uint8), topk.view(torch.uint8))
    assert torch.equal(workspace.quantized, quantized.view(torch.uint8))
    assert torch.equal(workspace.input_scales, logical)
    assert torch.equal(workspace.activated[actual_rows], activated.view(torch.uint8)[ref_rows])
    assert torch.equal(
        _route_scales(workspace.activated_scales, ids, actual_rows, offsets, scale_offsets),
        _route_scales(scales, ids, ref_rows, offsets, scale_offsets),
    )
    assert torch.equal(
        workspace.routed_output[actual_rows].view(torch.uint8), routed[ref_rows].view(torch.uint8)
    )
    assert torch.equal(output.view(torch.uint8), reference.view(torch.uint8))


@pytest.mark.parametrize("rows", [97, 160])
def test_compact_eager_and_changing_graph(weights, rows):
    generator = torch.Generator(device="cuda").manual_seed(rows)
    hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, generator=generator)
    logits = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
    workspace, output = _workspace(hidden)

    def run():
        mxfp6.qwen35_compact_gemm_out(workspace, hidden, logits, *weights)
        mxfp6.qwen35_grouped_reduce_out(workspace, output)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        _assert_matches_grouped(workspace, output, hidden, logits, weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for concentrated in (True, False):
            hidden.normal_(generator=generator)
            logits.normal_(generator=generator)
            if concentrated:
                logits[:, 8:].fill_(-128)  # Empty experts and many tiles per hot expert.
            logits[0].zero_()  # Equal weights choose experts 0 through 7.
            logits[1, 3] = float("inf")
            workspace.routed_output.fill_(1)
            graph.replay()
            _assert_matches_grouped(workspace, output, hidden, logits, weights)
    stream.synchronize()


def test_compact_contract(weights):
    hidden = torch.empty(97, 2048, device="cuda", dtype=torch.bfloat16)
    logits = hidden.new_empty((97, 256))
    workspace, _ = _workspace(hidden)
    for rows in (96, 161):
        with pytest.raises(RuntimeError, match="97 to 160"):
            mxfp6.qwen35_compact_gemm_out(workspace, hidden.new_empty((rows, 2048)), logits, *weights)
    with pytest.raises(RuntimeError, match="routed_logits"):
        mxfp6.qwen35_compact_gemm_out(workspace, hidden, logits.float(), *weights)
    with pytest.raises(RuntimeError, match="w1 requires"):
        mxfp6.qwen35_compact_gemm_out(workspace, hidden, logits, weights[0][:-1], *weights[1:])
    short = replace(workspace, activated_scales=workspace.activated_scales[:1])
    with pytest.raises(RuntimeError, match="grouped MXFP8 scale storage"):
        mxfp6.qwen35_compact_gemm_out(short, hidden, logits, *weights)


@pytest.mark.parametrize("rows", [127, 128, 257, 512, 513])
def test_w1_split_rows_graph(weights, rows):
    """Replay the same grid with changed hot experts and partial tiles."""
    w1, scales, _, _ = weights
    device = w1.device
    x = torch.randint(0, 120, (64, 2048), dtype=torch.uint8, device=device)
    sx = torch.full((128 * 64,), 119, dtype=torch.uint8, device=device)
    src = torch.arange(rows, dtype=torch.int32, device=device) % len(x)
    offsets = torch.zeros(257, dtype=torch.long, device=device)
    scale_offsets = torch.zeros_like(offsets)
    out = torch.empty((rows, 256), dtype=torch.uint8, device=device)
    sout = out.new_empty((rows + 256 * 127) * 8)
    ref, sref = torch.empty_like(out), torch.empty_like(sout)

    def launch(y, sy, pdl):
        mxfp6.qwen35_grouped_w1_silu_mxfp8_out(
            y, sy, x, sx, w1, scales, offsets, scale_offsets,
            use_pdl=pdl, source_tokens=src,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch(out, sout, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch(out, sout, True)
        for hot in [0, 7, 8, 255]:
            counts = torch.zeros(256, dtype=torch.long, device=device)
            counts[32:36] = torch.tensor([7, 8, 9, 17], device=device)
            counts[hot] = rows - 41 - (hot == 8)
            offsets[1:] = counts.cumsum(0)
            scale_offsets[1:] = (((counts + 127) // 128) * 128).cumsum(0)
            for buf in (out, sout, ref, sref):
                buf.fill_(255)
            launch(ref, sref, False)
            graph.replay()
            assert torch.equal(out, ref)
            assert torch.equal(sout, sref)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("renormalize", [False, True])
def test_top8_ties_and_underflow(renormalize):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    hidden = torch.zeros(8, 2048, device="cuda", dtype=torch.bfloat16)
    logits = hidden.new_zeros(8, 256)
    # Equal maxima within and across lanes, then all but one underflow.
    winners = [0, 1, 2, 63, 64, 65, 128, 255]
    logits[1, winners] = 1024
    logits[2, 255] = 1024
    ws, _ = _workspace(hidden)
    mxfp6.qwen35_topk_quant_route_out(
        ws.quantized, ws.input_scales, ws.packed_input_scales,
        ws.topk_weights, ws.topk_ids, ws.permuted, ws.grouped_input_scales,
        ws.expert_cursors, ws.expert_offsets, ws.scale_offsets,
        ws.inverse_permutation, hidden, logits, source_tokens=ws.source_tokens,
        renormalize=renormalize,
    )
    assert ws.topk_ids[:3].tolist() == [
        list(range(8)), winners, [255, *range(7)]
    ]
    assert ws.topk_weights[:3].tolist() == [
        [1 / (8 if renormalize else 256)] * 8,
        [1 / 8] * 8,
        [1.0] + [0.0] * 7,
    ]
