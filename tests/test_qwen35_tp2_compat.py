"""Numerical contract for the opt-in Qwen3.5 TP2 BF16 reduction policy."""
import pytest
import torch

import mxfp6
from mxfp6.ops import gemm_w6a8


@pytest.fixture
def toggle():
    mxfp6.load_library()
    anchor = torch.empty(0, dtype=torch.uint8, device="cuda")
    op = torch.ops.mxfp6.set_qwen35_tp2_compat
    try:
        yield lambda on: op(anchor, on)
    finally:
        op(anchor, False)


@pytest.mark.parametrize("m,n,k", [(32, 512, 2048), (32, 2048, 2048), (1827, 512, 2048)])
def test_projection_reduction_order(toggle, m, n, k):
    rng = torch.Generator(device="cuda").manual_seed(312)
    x = mxfp6.quantize_mxfp8(torch.randn(m, k, device="cuda", generator=rng, dtype=torch.bfloat16))
    w = mxfp6.quantize_mxfp6(torch.randn(n, k, device="cuda", generator=rng, dtype=torch.bfloat16))
    base = gemm_w6a8(x, w, out_dtype=torch.bfloat16)
    other = gemm_w6a8(x, w, out_dtype=torch.float16)
    toggle(True)
    tiles = ((m + 127) // 128) * (n // 128)
    sms = torch.cuda.get_device_properties(x.values.device).multi_processor_count
    split = m > 128 and (tiles < sms or (tiles <= 4 * sms and 0 < tiles % sms < sms // 2))
    # v5 used a serial reduction in decode and Stream-K for underfilled waves.
    ref = torch.ops.mxfp6.gemm_w6a8_config(
        x.values, w.values, x.scales, w.scales, m, n, k, 1.0,
        16 if split else 15, 1 if split else 2, 0, torch.bfloat16, 1, False,
    )
    assert torch.equal(ref, gemm_w6a8(x, w, out_dtype=torch.bfloat16))
    assert torch.equal(other, gemm_w6a8(x, w, out_dtype=torch.float16))
    toggle(False)
    assert torch.equal(base, gemm_w6a8(x, w, out_dtype=torch.bfloat16))


@pytest.mark.parametrize("tokens,n,k,tile", [
    (32, 2048, 256, -11),
    (128, 512, 2048, 0),
    (320, 2048, 256, 0),
])
def test_moe_reduction_order(toggle, tokens, n, k, tile):
    rng = torch.Generator(device="cuda").manual_seed(122)
    m = tokens * 8
    offsets = torch.arange(257, device="cuda", dtype=torch.int64) * (m // 256)
    a = mxfp6.quantize_mxfp8(torch.randn(m, k, device="cuda", generator=rng, dtype=torch.bfloat16))
    w = mxfp6.quantize_mxfp6(torch.randn(256 * n, k, device="cuda", generator=rng, dtype=torch.bfloat16))
    scales, so = mxfp6.pack_grouped_scales(mxfp6.unpack_scales(a.scales, m, k), offsets)

    def run(selection):
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        mxfp6.grouped_gemm_w6a8_out(
            out, a.values.view(torch.float8_e4m3fn), scales,
            w.values.view(256, n, -1), w.scales, offsets, so, tile_n=selection,
        )
        return out

    base = run(tile)
    toggle(True)
    assert torch.equal(run(tile), run(102))
    toggle(False)
    assert torch.equal(base, run(tile))


@pytest.mark.parametrize("m", [1, 2, 4])
def test_small_router_warp_order(toggle, m):
    # One nonzero per active warp. With pairwise summation the last
    # contribution rounds away in (-1 + 2^-26), before 1 cancels -1.
    hidden = torch.ones((m, 2048), dtype=torch.bfloat16, device="cuda")
    gate = hidden.new_zeros((257, 2048))
    gate[:, 0] = 1
    gate[:, 512] = -1
    gate[:, 768] = 2**-26
    logits = hidden.new_empty((m, 256))
    shared = hidden.new_empty(m)
    toggle(True)
    mxfp6.qwen35_router_quant_out(
        hidden.new_empty((m, 2048), dtype=torch.uint8),
        hidden.new_empty((m, 64), dtype=torch.uint8),
        logits,
        hidden.new_empty((m, 8), dtype=torch.float32),
        hidden.new_empty((m, 8), dtype=torch.int32),
        shared, hidden, gate, renormalize=True,
    )
    assert torch.all(logits == 2**-26)
    assert torch.all(shared == 2**-26)


def test_w1_four_tokens_keep_two_k_partitions(toggle):
    # The two-token kernel partitions K at 1024. Feeding the same two
    # activations twice must preserve the rounded output and its scales.
    toggle(True)
    x = torch.zeros((4, 2048), device="cuda", dtype=torch.bfloat16)
    x[:, 0], x[:, 1024], x[:, 2016] = 1, -1, 2**-26
    a = mxfp6.quantize_mxfp8(x)
    s = mxfp6.unpack_scales(a.scales, 4, 2048)
    w = mxfp6.quantize_mxfp6(x.new_ones((257 * 512, 2048)))

    def run(m):
        out = x.new_empty((9 * m, 256), dtype=torch.uint8)
        scales = x.new_empty((9 * m, 8), dtype=torch.uint8)
        ids = torch.arange(8, device=x.device, dtype=torch.int32).repeat(m, 1)
        mxfp6.qwen35_w1_splitk_silu_mxfp8_out(
            out, scales, x.new_empty((576, 64), dtype=torch.float32),
            a.values[:m], s[:m], w.values.view(257, 512, -1),
            w.scales.view(257, 512, -1), ids,
        )
        return out, scales

    for two, four in zip(run(2), run(4)):
        assert torch.equal(two.repeat(2, 1), four)
