"""Graph replay, optional injection, fusion regimes and bit-exact downstream MXFP8 for Qwen4 GR."""

import pytest
import torch
from torch.nn import functional as F

import mxfp6

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.fixture(scope="module")
def weights():
    torch.manual_seed(513)

    def projection(n, k):
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
        packed = mxfp6.quantize_mxfp6(w)
        scales = mxfp6.unpack_scales(packed.scales, n, k)
        return (
            packed,
            mxfp6.pack_qwen4_gr_weight(packed.values.reshape(n, -1), scales),
            (packed.values.reshape(n, -1), packed.scales),
        )

    return projection(256, 8192), projection(8192, 256)


@pytest.mark.parametrize("m", [1, 3, 16, 33, 64])
@pytest.mark.parametrize("injected", [True, False])
def test_graph(weights, m, injected, monkeypatch):
    monkeypatch.setenv("MXFP6_AUTOTUNE", "off")
    (down_ref, down, _), (up_ref, up, _) = weights
    x = torch.zeros(m, 8192, device="cuda", dtype=torch.bfloat16)
    injection = (
        torch.randn((4, 8192), device=x.device, dtype=x.dtype) if injected else None
    )

    schedules = ("auto", "single", "after_partials", "after_quant", "three")
    for schedule in schedules:
        mxfp6.qwen4_gr_decode(x, down, up, injection, schedule=schedule)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [
            mxfp6.qwen4_gr_decode(x, down, up, injection, schedule=s) for s in schedules
        ]
    for amplitude in (0.0, 1.0, 4.0):
        x.normal_().mul_(amplitude)
        graph.replay()
        z = mxfp6.gemm_from_float(x, down_ref, out_dtype=x.dtype)
        h = F.silu(z.float() / 4).bfloat16()
        g = mxfp6.gemm_from_float(h, up_ref, out_dtype=x.dtype)
        ref = (x.float() * torch.sigmoid(g.float())).view(m, 4, 2048).mean(1).bfloat16()
        j_ref = (x.float() @ injection.float().T).bfloat16() if injected else None
        for mix, logits in outputs:
            # Different FP32 split-K summation can cross a BF16 rounding boundary.
            assert (mix.float() - ref.float()).norm() <= 0.005 * ref.float().norm()
            assert (logits is None) == (j_ref is None)
            if injected:
                assert (
                    logits.float() - j_ref.float()
                ).norm() <= 0.006 * j_ref.float().norm()
            torch.testing.assert_close(mix, outputs[0][0], rtol=0, atol=0)


def _ref_forward(res, prev_y, prev_inj, norm_w, down_ref, up_ref, inj_w, se_w, eps=1e-6):
    m = res.size(0)
    if prev_y is not None:
        if prev_inj is not None:
            sc = (2.0 * torch.sigmoid(prev_inj.float() / 4.0)).unsqueeze(-1)
            r_new = (res.float().view(m, 4, 2048) + sc * prev_y.float().unsqueeze(1)).view(m, 8192).bfloat16()
        else:
            r_new = (res.float().view(m, 4, 2048) + prev_y.float().unsqueeze(1)).view(m, 8192).bfloat16()
    else:
        r_new = res
    u = r_new.float().view(m, 4, 2048)
    rrms = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = ((u * rrms).view(m, 8192) * (1.0 + norm_w.float())).bfloat16()
    z = mxfp6.gemm_from_float(xn, down_ref, out_dtype=torch.bfloat16)
    h = F.silu(z.float() / 4.0).bfloat16()
    g = mxfp6.gemm_from_float(h, up_ref, out_dtype=torch.bfloat16)
    mix = (xn.float() * torch.sigmoid(g.float())).view(m, 4, 2048).mean(1).bfloat16()
    j = (xn.float() @ inj_w.float().T).bfloat16() if inj_w is not None else None
    se = (mix.float() @ se_w.float().T).bfloat16() if se_w is not None else None
    return r_new, mix, j, se


@pytest.mark.parametrize("m", [1, 7, 16, 33, 64, 128, 256, 512, 1536])
@pytest.mark.parametrize("with_combine", [True, False])
@pytest.mark.parametrize("with_se_gate", [True, False])
def test_forward_graph_and_bitexact_mxfp8(weights, m, with_combine, with_se_gate, monkeypatch):
    monkeypatch.setenv("MXFP6_AUTOTUNE", "off")
    (down_ref, down, down_cutlass), (up_ref, up, up_cutlass) = weights
    res = torch.randn(m, 8192, device="cuda", dtype=torch.bfloat16)
    prev_y = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16) if with_combine else None
    prev_inj = torch.randn(m, 4, device="cuda", dtype=torch.bfloat16) if with_combine else None
    norm_w = torch.randn(8192, device="cuda", dtype=torch.bfloat16) * 0.1
    inj_w = torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16) * (8192**-0.5)
    se_w = (
        torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16) * (2048**-0.5)
        if with_se_gate
        else None
    )

    # Warmup before CUDA graph capture
    mxfp6.qwen4_gr_forward(
        res, norm_w, down, up,
        prev_block_output=prev_y, prev_injection=prev_inj,
        injection_weight=inj_w, down_cutlass=down_cutlass, up_cutlass=up_cutlass,
        shared_expert_gate_weight=se_w, emit_mxfp8=True, schedule="auto",
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mxfp6.qwen4_gr_forward(
            res, norm_w, down, up,
            prev_block_output=prev_y, prev_injection=prev_inj,
            injection_weight=inj_w, down_cutlass=down_cutlass, up_cutlass=up_cutlass,
            shared_expert_gate_weight=se_w, emit_mxfp8=True, schedule="auto",
        )
    # Changing-input graph replays verify all self-resetting atomic counters and Stream-K barriers!
    for amp in (1.0, 2.5):
        res.normal_().mul_(amp)
        if prev_y is not None:
            prev_y.normal_().mul_(amp)
            prev_inj.normal_()
        graph.replay()
        r_ref, mix_ref, j_ref, se_ref = _ref_forward(
            res, prev_y, prev_inj, norm_w, down_ref, up_ref, inj_w, se_w
        )
        r_out, mix_out, fp8_out, sf_out, j_out, se_out = out
        assert (r_out.float() - r_ref.float()).norm() <= 1e-3 * r_ref.float().norm().clamp_min(1e-6)
        assert (mix_out.float() - mix_ref.float()).norm() <= 0.008 * mix_ref.float().norm().clamp_min(1e-6)
        assert (j_out.float() - j_ref.float()).norm() <= 0.008 * j_ref.float().norm().clamp_min(1e-6)
        if with_se_gate:
            assert (se_out.float() - se_ref.float()).norm() <= 0.015 * se_ref.float().norm().clamp_min(1e-6)
        else:
            assert se_out is None
        # Downstream MXFP8 codes and CUTLASS packed scale factors must match quantize_mxfp8 bit-exactly!
        qt = mxfp6.quantize_mxfp8(mix_out)
        assert torch.equal(fp8_out, qt.values.view(torch.uint8))
        assert torch.equal(sf_out, qt.scales.view(torch.uint8))


def test_compile_and_input_validation(weights):
    (_, down, _), (_, up, _) = weights
    x = torch.ones(2, 8192, device="cuda", dtype=torch.bfloat16)

    def call(a):
        return mxfp6.qwen4_gr_decode(a, down, up)[0]

    compiled = torch.compile(call, backend="eager", fullgraph=True, dynamic=True)
    torch.testing.assert_close(compiled(x), call(x))
    with pytest.raises(RuntimeError, match="8192"):
        call(x[:, :256].contiguous())
    offset = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)[1:].view_as(x)
    with pytest.raises(RuntimeError, match="aligned"):
        call(offset)
