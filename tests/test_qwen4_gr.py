"""Graph replay, optional injection, fusion regimes and bit-exact downstream MXFP8 for Qwen4 GR."""

import ctypes
import shutil
import subprocess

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


def test_large_forward_injection_is_reproducible_under_concurrent_work(
    weights, monkeypatch
):
    """The four injection partials must be combined in a fixed order."""
    monkeypatch.setenv("MXFP6_AUTOTUNE", "off")
    (_, down, down_cutlass), (_, up, up_cutlass) = weights
    res = torch.ones((320, 8192), device="cuda", dtype=torch.bfloat16)
    norm = torch.zeros(8192, device="cuda", dtype=torch.bfloat16)
    injection = torch.zeros((4, 8192), device="cuda", dtype=torch.bfloat16)
    for stream, value in enumerate((16777216.0, 1.0, -16777216.0, 1.0)):
        injection[0, stream * 2048] = value
    kwargs = dict(
        injection_weight=injection,
        down_cutlass=down_cutlass,
        up_cutlass=up_cutlass,
        schedule="auto",
    )
    mxfp6.qwen4_gr_forward(res, norm, down, up, **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mxfp6.qwen4_gr_forward(res, norm, down, up, **kwargs)

    a = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
    b = torch.randn_like(a)
    noise_out = torch.empty_like(a)
    noise_stream = torch.cuda.Stream()
    copies = []
    for _ in range(50):
        with torch.cuda.stream(noise_stream):
            torch.mm(a, b, out=noise_out)
        graph.replay()
        copies.append(out[4].clone())
    torch.cuda.synchronize()
    for value in copies:
        assert torch.equal(value[:, 0], torch.ones_like(value[:, 0]))
        assert torch.count_nonzero(value[:, 1:]) == 0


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


def _check_tp2_graphs(rank, store_path):
    import datetime
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        device_id=torch.device("cuda", rank),
        timeout=datetime.timedelta(seconds=90),
    )
    try:
        torch.manual_seed(513)
        device = torch.device("cuda", rank)

        def projection(n, k):
            w = torch.randn(n, k, device=device, dtype=torch.bfloat16) * k**-0.5
            p = mxfp6.quantize_mxfp6(w)
            raw = p.values.reshape(n, -1), p.scales
            return mxfp6.pack_qwen4_gr_weight(
                raw[0], mxfp6.unpack_scales(p.scales, n, k)
            ), raw

        down, dw = projection(256, 8192)
        up, uw = projection(8192, 256)
        box = symm_mem.empty((2, 1024, 2048), device=device, dtype=torch.bfloat16)
        handle = symm_mem.rendezvous(box, dist.group.WORLD.group_name)
        peer = handle.get_buffer(1 - rank, box.shape, box.dtype)
        box.zero_()
        workspace = box, peer, torch.zeros(96, device=device, dtype=torch.int32)
        torch.cuda.synchronize()
        dist.barrier()

        def bf(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device=device)

        w = bf(8192)
        # One nonzero coefficient per injected branch makes the reduction exact.
        iw = torch.zeros(4, 8192, device=device, dtype=w.dtype)
        iw[:, 91] = 1
        cases = {}
        for rows in (1024, 2048):
            residual, partial, gate = bf(rows, 8192), bf(rows, 2048), bf(rows, 4)
            args = dict(
                prev_injection=gate, injection_weight=iw, down_cutlass=dw, up_cutlass=uw
            )

            def run():
                return mxfp6.qwen4_gr_forward(
                    residual,
                    w,
                    down,
                    up,
                    prev_block_output=partial,
                    tp2_workspace=workspace,
                    **args,
                )

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
            cases[rows] = graph, residual, partial, args, out
        torch.manual_seed(22 + rank)
        for rows in (1024, 2048, 1024, 1024, 2048, 2048):
            graph, residual, partial, args, out = cases[rows]
            partial.normal_()
            partial[:, ::13] = 0
            partial[:, 1::17] = -0.0
            summed = partial.clone()
            dist.all_reduce(summed)
            ref = mxfp6.qwen4_gr_forward(
                residual, w, down, up, prev_block_output=summed, **args
            )
            graph.replay()
            for actual, expected in zip(out, ref):
                if expected is None:
                    assert actual is None
                else:
                    assert torch.equal(actual, expected)
    finally:
        dist.destroy_process_group()


def test_tp2_prefill_graphs_reuse_mailboxes(tmp_path):
    if (
        torch.cuda.device_count() < 2
        or torch.cuda.get_device_capability(1) != (12, 0)
        or not torch.cuda.can_device_access_peer(0, 1)
        or min(
            torch.cuda.get_device_properties(i).multi_processor_count for i in (0, 1)
        )
        < 96
    ):
        pytest.skip("requires two peer-accessible SM120 GPUs with at least 96 SMs")
    torch.multiprocessing.spawn(
        _check_tp2_graphs, args=(str(tmp_path / "store"),), nprocs=2
    )


_QWEN4_PDL_PRODUCER_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>

__global__ void delayed_copy(uint16_t* dest, const uint16_t* src, int n) {
    cudaTriggerProgrammaticLaunchCompletion();
    unsigned long long start = clock64();
    while (clock64() - start < 18000000ULL) {}
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dest[i] = src[i];
    }
}

extern "C" int produce(void* dest, const void* src, int n, void* stream) {
    int blocks = (n + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    cudaLaunchConfig_t cfg{};
    cfg.stream = static_cast<cudaStream_t>(stream);
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(256);
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, delayed_copy,
        static_cast<uint16_t*>(dest), static_cast<const uint16_t*>(src), n));
}
"""


def test_qwen4_gr_pdl_consumers_wait_before_reading_inputs(weights, tmp_path, monkeypatch):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not found in PATH")
    monkeypatch.setenv("MXFP6_AUTOTUNE", "off")
    mxfp6.load_library()

    src = tmp_path / "qwen4_pdl_producer.cu"
    so = tmp_path / "qwen4_pdl_producer.so"
    src.write_text(_QWEN4_PDL_PRODUCER_CU)
    subprocess.run(
        [nvcc, "-arch=sm_120a", "--shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.produce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.produce.restype = ctypes.c_int

    (_, down, down_cutlass), (_, up, up_cutlass) = weights
    gen = torch.Generator(device="cuda").manual_seed(409)

    for schedule, m in (("3launch", 8), ("hybrid", 192), ("large", 384)):
        res = torch.randn((m, 8192), device="cuda", dtype=torch.bfloat16, generator=gen)
        prev_fresh = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
        prev_stale = -prev_fresh
        prev_buf = prev_fresh.clone()
        prev_inj = torch.randn((m, 4), device="cuda", dtype=torch.bfloat16, generator=gen)
        norm_w = torch.randn((8192,), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
        inj_w = torch.randn((4, 8192), device="cuda", dtype=torch.bfloat16, generator=gen) * (8192**-0.5)
        se_w = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16, generator=gen) * (2048**-0.5)

        ref_res, ref_mix, ref_fp8, _, _, _ = mxfp6.qwen4_gr_forward(
            res, norm_w, down, up,
            prev_block_output=prev_fresh, prev_injection=prev_inj,
            injection_weight=inj_w, down_cutlass=down_cutlass, up_cutlass=up_cutlass,
            shared_expert_gate_weight=se_w, emit_mxfp8=True, schedule=schedule,
        )

        for _ in range(3):
            prev_buf.copy_(prev_stale)
            torch.cuda.synchronize()
            rc = lib.produce(
                prev_buf.data_ptr(), prev_fresh.data_ptr(), prev_buf.numel(),
                torch.cuda.current_stream().cuda_stream,
            )
            assert rc == 0
            out_res, out_mix, out_fp8, _, _, _ = mxfp6.qwen4_gr_forward(
                res, norm_w, down, up,
                prev_block_output=prev_buf, prev_injection=prev_inj,
                injection_weight=inj_w, down_cutlass=down_cutlass, up_cutlass=up_cutlass,
                shared_expert_gate_weight=se_w, emit_mxfp8=True, schedule=schedule,
            )
            assert torch.equal(out_res, ref_res)
            assert torch.equal(out_mix, ref_mix)
            assert torch.equal(out_fp8, ref_fp8)

    # qwen4_gr_decode (auto PDL schedule)
    x_fresh = torch.randn((8, 8192), device="cuda", dtype=torch.bfloat16, generator=gen)
    x_stale = -x_fresh
    x_buf = x_fresh.clone()
    ref_dec, _ = mxfp6.qwen4_gr_decode(x_fresh, down, up, schedule="auto")
    for _ in range(3):
        x_buf.copy_(x_stale)
        torch.cuda.synchronize()
        rc = lib.produce(
            x_buf.data_ptr(), x_fresh.data_ptr(), x_buf.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
        out_dec, _ = mxfp6.qwen4_gr_decode(x_buf, down, up, schedule="auto")
        assert torch.equal(out_dec, ref_dec)


@pytest.mark.parametrize("m", [1, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128])
def test_gr_bf16_only_graph_matches_quantizing_path(weights, m):
    """Check early prefetch and direct stores, including incomplete tiles."""
    (_, down, _), (_, up, _) = weights
    gen = torch.Generator(device="cuda").manual_seed(507 + m)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    res, prev, gate = rand(m, 8192), rand(m, 2048), rand(m, 4)
    norm, injection = rand(8192) * 0.1, rand(4, 8192) * (8192**-0.5)

    def run(emit):
        return mxfp6.qwen4_gr_forward(
            res, norm, down, up, prev_block_output=prev, prev_injection=gate,
            injection_weight=injection, emit_mxfp8=emit,
            schedule="3launch_nopdl" if emit else "3launch",
        )

    run(False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(False)
    for _ in range(3):
        res.normal_(generator=gen)
        prev.normal_(generator=gen)
        ref = run(True)
        graph.replay()
        assert out[2] is None and out[3] is None
        for i in (0, 1, 4):
            assert torch.equal(out[i].view(torch.uint8), ref[i].view(torch.uint8))
