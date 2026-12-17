"""Verify SM-aware W6A8 MoE static dispatch parity, SM120 scaling, and all 8 pruned configs."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

import mxfp6

ROOT = Path(__file__).resolve().parents[1]
POLICY_JSON = ROOT / "python" / "mxfp6" / "w6a8_moe_dispatch.json"
GEN_SCRIPT = ROOT / "scripts" / "generate_w6a8_moe_dispatch.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_w6a8_moe_dispatch", GEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_w6a8_moe_policy_sha_and_cpp_python_parity():
    """Generated C++ w6a8_moe_dispatch_policy.hpp must match Python evaluator bit-for-bit."""
    mxfp6.load_library()
    policy = json.loads(POLICY_JSON.read_text())
    expected_sha = hashlib.sha256(POLICY_JSON.read_bytes()).hexdigest()
    assert torch.ops.mxfp6.w6a8_moe_policy_sha256() == expected_sha

    gen = _load_generator()
    m_buckets = [
        1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64,
        80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512,
        640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072,
        3584, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192,
    ]
    # (num_experts, topk, n, k) covering Qwen3.5 TP2/TP1, Mixtral/DeepSeek-like, short/non-256 K
    shapes = [
        (256, 8, 512, 2048),
        (256, 8, 2048, 256),
        (256, 8, 1024, 2048),
        (256, 8, 2048, 512),
        (16, 2, 4096, 4096),
        (64, 6, 2048, 768),
        (128, 4, 1024, 384),
        (32, 4, 256, 128),
    ]
    used_configs: set[int] = set()
    for sm_count in (30, 48, 70, 84, 110, 170, 188):
        for num_experts, topk, n, k in shapes:
            for m in m_buckets:
                total_rows = m * topk
                py_cfg = gen.evaluate_policy(policy, total_rows, num_experts, n, k, sm_count)
                cpp_cfg = int(
                    torch.ops.mxfp6.w6a8_moe_select_config(
                        total_rows, num_experts, n, k, sm_count
                    )
                )
                assert cpp_cfg == py_cfg, (
                    f"Mismatch at rows={total_rows}, E={num_experts}, N={n}, K={k}, S={sm_count}: "
                    f"cpp={cpp_cfg} vs py={py_cfg}"
                )
                assert 0 <= cpp_cfg <= 7
                used_configs.add(cpp_cfg)
    assert used_configs == set(range(8)), f"Dead MoE configs: {set(range(8)) - used_configs}"


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_pdl", [False, True])
@pytest.mark.parametrize(
    "num_experts,n,k,counts",
    [
        (8, 512, 2048, [1, 0, 3, 7, 8, 15, 33, 2]),
        (8, 2048, 256, [0, 1, 2, 8, 16, 17, 65, 5]),
        (6, 512, 384, [1, 0, 9, 32, 64, 129]),
    ],
)
def test_w6a8_moe_all_8_configs_and_policy_correctness(
    out_dtype, use_pdl, num_experts, n, k, counts
):
    """All 8 active MoE configs + default static policy must match CUTLASS reference."""
    mxfp6.load_library()
    torch.manual_seed(42 + num_experts + n + k)
    m = sum(counts)
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + c)
    eo = torch.tensor(offs, device="cuda", dtype=torch.int64)
    act_src = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w_src = torch.randn(num_experts * n, k, device="cuda", dtype=torch.bfloat16) * 0.5
    act = mxfp6.quantize_mxfp8(act_src)
    act_ls = mxfp6.unpack_scales(act.scales, m, k)
    act_s, so = mxfp6.pack_grouped_scales(act_ls, eo)
    w = mxfp6.quantize_mxfp6(w_src)
    wv = w.values.view(num_experts, n, k * 3 // 4)

    # CUTLASS 128x64x128 reference (tile_n=64)
    ref = torch.empty((m, n), device="cuda", dtype=out_dtype)
    mxfp6.grouped_gemm_w6a8_out(
        ref, act.values.view(torch.float8_e4m3fn), act_s, wv, w.scales, eo, so, tile_n=64
    )

    # Default static policy (tile_n=0)
    pol = torch.empty((m, n), device="cuda", dtype=out_dtype)
    mxfp6.grouped_gemm_w6a8_out(
        pol,
        act.values.view(torch.float8_e4m3fn),
        act_s,
        wv,
        w.scales,
        eo,
        so,
        tile_n=0,
        use_pdl=use_pdl,
    )
    torch.testing.assert_close(pol, ref, rtol=2e-3, atol=1e-2)

    # Explicit test of all 8 active configs (100..107)
    for cid in range(8):
        out = torch.empty((m, n), device="cuda", dtype=out_dtype)
        mxfp6.grouped_gemm_w6a8_out(
            out,
            act.values.view(torch.float8_e4m3fn),
            act_s,
            wv,
            w.scales,
            eo,
            so,
            tile_n=100 + cid,
            use_pdl=use_pdl,
        )
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=1e-2)


_PDL_PRODUCER_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>

__global__ void delayed_copy(uint16_t* dest, const uint16_t* src, int n) {
    cudaTriggerProgrammaticLaunchCompletion();
    unsigned long long start = clock64();
    while (clock64() - start < 18000000ULL) {}
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dest[i] = src[i];
    }
}

extern "C" int produce(void* dest, const void* src, int n, void* stream) {
    cudaLaunchConfig_t cfg{};
    cfg.stream = static_cast<cudaStream_t>(stream);
    cfg.gridDim = 1;
    cfg.blockDim = 128;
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


def test_w6a8_moe_pdl_consumers_wait_before_reading_inputs(tmp_path):
    """PDL-enabled router/W1/W2/grouped kernels must wait before reading producer outputs."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not found in PATH")
    mxfp6.load_library()

    src = tmp_path / "pdl_producer.cu"
    so = tmp_path / "pdl_producer.so"
    src.write_text(_PDL_PRODUCER_CU)
    subprocess.run(
        [nvcc, "-arch=sm_120a", "--shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.produce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.produce.restype = ctypes.c_int

    gen = torch.Generator(device="cuda").manual_seed(735)
    gate = torch.randn((257, 2048), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.01

    # 1. qwen35_router_quant_out (B=1, 4): producer delays writing hidden after PDL trigger
    for batch in (1, 4):
        fresh = torch.randn((batch, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
        stale = -fresh
        hidden = fresh.clone()
        q = torch.empty((batch, 2048), device="cuda", dtype=torch.uint8)
        ls = torch.empty((batch, 64), device="cuda", dtype=torch.uint8)
        rl = torch.empty((batch, 256), device="cuda", dtype=torch.bfloat16)
        tw = torch.empty((batch, 8), device="cuda", dtype=torch.float32)
        ti = torch.empty((batch, 8), device="cuda", dtype=torch.int32)
        sg = torch.empty((batch,), device="cuda", dtype=torch.bfloat16)

        mxfp6.qwen35_router_quant_out(q, ls, rl, tw, ti, sg, fresh, gate, renormalize=True)
        ref_rl, ref_q = rl.clone(), q.clone()

        for _ in range(5):
            hidden.copy_(stale)
            torch.cuda.synchronize()
            rc = lib.produce(
                hidden.data_ptr(), fresh.data_ptr(), hidden.numel(),
                torch.cuda.current_stream().cuda_stream,
            )
            assert rc == 0
            mxfp6.qwen35_router_quant_out(q, ls, rl, tw, ti, sg, hidden, gate, renormalize=True)
            assert torch.equal(rl, ref_rl)
            assert torch.equal(q, ref_q)

    # 2. qwen35_w2_splitk_reduce_out (B=1) and array_gemm_w6a8_reduce_out (B=2):
    #    producer delays writing topk_ids after PDL trigger
    w2 = torch.randint(0, 256, (257, 2048, 192), device="cuda", dtype=torch.uint8, generator=gen)
    w2s = torch.full((257, 2048, 8), 120, device="cuda", dtype=torch.uint8)
    for batch in (1, 2):
        ac = torch.randint(1, 100, (batch * 9, 256), device="cuda", dtype=torch.uint8, generator=gen)
        acs = torch.full((batch * 9, 8), 120, device="cuda", dtype=torch.uint8)
        ti_fresh = torch.arange(batch * 8, device="cuda", dtype=torch.int32).view(batch, 8) % 256
        ti_stale = torch.full_like(ti_fresh, 200)
        ti = ti_fresh.clone()
        tw = torch.full((batch, 8), 0.125, device="cuda", dtype=torch.float32)
        sg = torch.ones((batch,), device="cuda", dtype=torch.bfloat16)
        p2 = torch.empty((256, 9, 16), device="cuda", dtype=torch.float32)
        out = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)

        if batch == 1:
            mxfp6.qwen35_w2_splitk_reduce_out(out, p2, ac, acs, w2, w2s, ti_fresh, tw, sg)
        else:
            mxfp6.array_gemm_w6a8_reduce_out(out, ac, acs, w2, w2s, ti_fresh, tw, sg)
        ref_out = out.clone()

        for _ in range(5):
            ti.copy_(ti_stale)
            torch.cuda.synchronize()
            rc = lib.produce(
                ti.data_ptr(), ti_fresh.data_ptr(), ti.numel() * 2,
                torch.cuda.current_stream().cuda_stream,
            )
            assert rc == 0
            if batch == 1:
                mxfp6.qwen35_w2_splitk_reduce_out(out, p2, ac, acs, w2, w2s, ti, tw, sg)
            else:
                mxfp6.array_gemm_w6a8_reduce_out(out, ac, acs, w2, w2s, ti, tw, sg)
            assert torch.equal(out, ref_out)

    # 3. grouped_gemm_w6a8_out (CUTLASS tile_n=64, tile_n=-14/k=64, direct tile_n=0,
    #    and TMA sb/pt tile_n=103,105, use_pdl=True):
    #    producer delays writing expert_offsets or scale_offsets after PDL trigger
    num_experts, n, rows = 8, 256, 64
    eo_fresh = torch.arange(0, rows + 1, 8, device="cuda", dtype=torch.int64)
    eo_stale = torch.zeros_like(eo_fresh)
    eo = eo_fresh.clone()
    for tile_n, k in ((64, 256), (-14, 64), (0, 256), (103, 256), (105, 256)):
        act_src = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
        for e in range(num_experts):
            act_src[e * 8 : (e + 1) * 8] *= float(1 << (e % 4))
        w_src = torch.randn(num_experts * n, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
        act_vals, act_ls = mxfp6.quantize_mxfp8_logical(act_src)
        act_s, so_fresh = mxfp6.pack_grouped_scales(act_ls, eo_fresh)
        w = mxfp6.quantize_mxfp6(w_src)
        wv = w.values.view(num_experts, n, k * 3 // 4)
        act_fp8 = act_vals.view(torch.float8_e4m3fn)

        ref_out = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)
        mxfp6.grouped_gemm_w6a8_out(
            ref_out, act_fp8, act_s, wv, w.scales, eo_fresh, so_fresh, tile_n=tile_n, use_pdl=False
        )
        out = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)

        for _ in range(5):
            eo.copy_(eo_stale)
            if tile_n >= 100:
                mxfp6.grouped_gemm_w6a8_out(
                    out, act_fp8, act_s, wv, w.scales, eo_stale, so_fresh, tile_n=tile_n, use_pdl=False
                )
            out.fill_(-123.0)
            torch.cuda.synchronize()
            rc = lib.produce(
                eo.data_ptr(), eo_fresh.data_ptr(), eo.numel() * 4,
                torch.cuda.current_stream().cuda_stream,
            )
            assert rc == 0
            mxfp6.grouped_gemm_w6a8_out(
                out, act_fp8, act_s, wv, w.scales, eo, so_fresh, tile_n=tile_n, use_pdl=True
            )
            assert torch.equal(out, ref_out)

        if tile_n in (64, 0, 105):
            so_stale = torch.zeros_like(so_fresh)
            so = so_fresh.clone()
            for _ in range(5):
                so.copy_(so_stale)
                out.fill_(-123.0)
                torch.cuda.synchronize()
                rc = lib.produce(
                    so.data_ptr(), so_fresh.data_ptr(), so.numel() * 4,
                    torch.cuda.current_stream().cuda_stream,
                )
                assert rc == 0
                mxfp6.grouped_gemm_w6a8_out(
                    out, act_fp8, act_s, wv, w.scales, eo_fresh, so, tile_n=tile_n, use_pdl=True
                )
                assert torch.equal(out, ref_out)

    # 4. moe_reduce_out and silu_and_mul_mxfp8_grouped_out (use_pdl=True):
    #    producer delays writing routed_output / input after PDL trigger
    tokens_r, topk_r, hidden_r = 8, 8, 256
    routed_fresh = torch.randn((tokens_r * topk_r, hidden_r), device="cuda", dtype=torch.bfloat16, generator=gen)
    routed_stale = -routed_fresh
    routed_buf = routed_fresh.clone()
    tw_r = torch.full((tokens_r, topk_r), 1.0 / topk_r, device="cuda", dtype=torch.float32)
    inv_r = torch.arange(tokens_r * topk_r, device="cuda", dtype=torch.int32)
    ref_red = torch.empty((tokens_r, hidden_r), device="cuda", dtype=torch.bfloat16)
    mxfp6.moe_reduce_out(ref_red, routed_fresh, tw_r, inv_r, use_pdl=False)
    out_red = torch.empty_like(ref_red)
    for _ in range(5):
        routed_buf.copy_(routed_stale)
        torch.cuda.synchronize()
        rc = lib.produce(
            routed_buf.data_ptr(), routed_fresh.data_ptr(), routed_buf.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
        mxfp6.moe_reduce_out(out_red, routed_buf, tw_r, inv_r, use_pdl=True)
        assert torch.equal(out_red, ref_red)

    silu_fresh = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
    silu_stale = -silu_fresh
    silu_buf = silu_fresh.clone()
    silu_q_ref = torch.empty((rows, 256), device="cuda", dtype=torch.uint8)
    packed_rows_s = rows + min(rows, num_experts) * 127
    silu_s_ref = torch.zeros((packed_rows_s * 8,), device="cuda", dtype=torch.uint8)
    mxfp6.silu_and_mul_mxfp8_grouped_out(
        silu_q_ref, silu_s_ref, silu_fresh, eo_fresh, so_fresh, use_pdl=False
    )
    silu_q = torch.empty_like(silu_q_ref)
    silu_s = torch.zeros_like(silu_s_ref)
    for _ in range(5):
        silu_buf.copy_(silu_stale)
        torch.cuda.synchronize()
        rc = lib.produce(
            silu_buf.data_ptr(), silu_fresh.data_ptr(), silu_buf.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
        mxfp6.silu_and_mul_mxfp8_grouped_out(
            silu_q, silu_s, silu_buf, eo_fresh, so_fresh, use_pdl=True
        )
        assert torch.equal(silu_q, silu_q_ref)
        assert torch.equal(silu_s, silu_s_ref)


def test_w6a8_moe_select_config_sm_count_and_python_wrapper():
    """sm_count=0 must resolve to active GPU SMs and match Python wrapper."""
    mxfp6.load_library()
    active_sms = torch.cuda.get_device_properties(0).multi_processor_count
    for total_rows, experts, n, k in (
        (8, 256, 512, 2048),
        (512, 256, 2048, 256),
        (4096, 256, 512, 2048),
    ):
        default_cfg = int(torch.ops.mxfp6.w6a8_moe_select_config(total_rows, experts, n, k, 0))
        explicit_cfg = int(
            torch.ops.mxfp6.w6a8_moe_select_config(total_rows, experts, n, k, active_sms)
        )
        assert default_cfg == explicit_cfg
        assert mxfp6.select_w6a8_moe_config(total_rows, experts, n, k) == default_cfg

    with pytest.raises(RuntimeError, match="sm_count must be non-negative"):
        torch.ops.mxfp6.w6a8_moe_select_config(64, 256, 512, 2048, -1)
    with pytest.raises(ValueError, match="sm_count must be non-negative"):
        mxfp6.select_w6a8_moe_config(64, 256, 512, 2048, sm_count=-1)


@pytest.mark.parametrize("bad_tile_n", [-8, 8, 16, 32, 128])
def test_w6a8_moe_rejects_legacy_dead_tile_n(bad_tile_n):
    """Dead legacy tile_n values must raise instead of silently falling back."""
    mxfp6.load_library()
    eo = torch.tensor([0, 4], device="cuda", dtype=torch.int64)
    so = torch.tensor([0, 128], device="cuda", dtype=torch.int64)
    act = torch.zeros((4, 128), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
    act_s = torch.full((128 * 4,), 127, device="cuda", dtype=torch.uint8)
    w = torch.zeros((1, 128, 96), device="cuda", dtype=torch.uint8)
    ws = torch.full((128 * 4,), 127, device="cuda", dtype=torch.uint8)
    out = torch.empty((4, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="tile_n must be"):
        mxfp6.grouped_gemm_w6a8_out(out, act, act_s, w, ws, eo, so, tile_n=bad_tile_n)




@pytest.mark.parametrize(
    "k,rows,tile_n",
    [
        (512, 8, 0), (2048, 32, 0), (512, 63, 0), (512, 64, 0),
        (256, 63, 0), (256, 257, 0),
        (256, 63, -11), (256, 257, -11),
    ],
)
@pytest.mark.parametrize("use_pdl", [False, True])
def test_sparse_decode_graph_replay(k, rows, tile_n, use_pdl):
    """Change expert ownership at replay, including hot experts and empty groups."""
    torch.manual_seed(123)
    # TP2 W2 uses weight reuse for ordinary dispatch and prefetch for
    # tile_n=-11 with PDL. Exercise both sparse and expert-major grids.
    n = 2048 if k == 256 else 128
    src = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    a, logical = mxfp6.quantize_mxfp8_logical(src)
    w = mxfp6.quantize_mxfp6(
        torch.randn(256 * n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    )
    weight = w.values.view(256, n, -1)
    out = src.new_empty(rows, n)
    ref = torch.empty_like(out)
    eo = torch.empty(257, device="cuda", dtype=torch.int64)
    so = torch.empty_like(eo)
    scales = logical.new_empty(rows * 128 * (k // 32))

    def run(output, tile_n):
        mxfp6.grouped_gemm_w6a8_out(
            output, a, scales, weight, w.scales, eo, so,
            tile_n=tile_n, use_pdl=use_pdl,
        )

    graph = torch.cuda.CUDAGraph()
    for i, experts in enumerate(([0, 7, 8, 15, 16, 247, 248, 255], [255], [31, 32, 224])):
        ids = torch.tensor(experts, device="cuda")[torch.arange(rows, device="cuda") % len(experts)]
        eo[0] = 0
        eo[1:] = ids.bincount(minlength=256).cumsum(0)
        packed, offsets = mxfp6.pack_grouped_scales(logical, eo)
        so.copy_(offsets)
        scales[:packed.numel()].copy_(packed.flatten())
        run(ref, 64)
        if i == 0:
            run(out, tile_n)
            with torch.cuda.graph(graph):
                run(out, tile_n)
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=1e-2)
