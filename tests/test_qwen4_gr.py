"""Graph replay, optional injection and split-K rounding for Qwen4 GR."""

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
        return packed, mxfp6.pack_qwen4_gr_weight(packed.values.reshape(n, -1), scales)

    return projection(256, 8192), projection(8192, 256)


@pytest.mark.parametrize("m", [1, 3, 16, 33, 64])
@pytest.mark.parametrize("injected", [True, False])
def test_graph(weights, m, injected, monkeypatch):
    monkeypatch.setenv("MXFP6_AUTOTUNE", "off")
    (down_ref, down), (up_ref, up) = weights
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


def test_compile_and_input_validation(weights):
    (_, down), (_, up) = weights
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
