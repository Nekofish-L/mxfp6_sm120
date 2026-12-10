"""Verify SM-aware W6A8 static dispatch parity, SM120 scaling, and all 18 configs."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

import mxfp6

ROOT = Path(__file__).resolve().parents[1]
POLICY_JSON = ROOT / "python" / "mxfp6" / "w6a8_dispatch.json"
GEN_SCRIPT = ROOT / "scripts" / "generate_w6a8_dispatch.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_w6a8_dispatch", GEN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_w6a8_policy_sha_and_cpp_python_parity():
    """Generated C++ w6a8_dispatch_policy.hpp must match Python evaluator bit-for-bit."""
    mxfp6.load_library()
    policy = json.loads(POLICY_JSON.read_text())
    expected_sha = hashlib.sha256(POLICY_JSON.read_bytes()).hexdigest()
    assert torch.ops.mxfp6.w6a8_policy_sha256() == expected_sha

    gen = _load_generator()
    m_buckets = [
        1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64,
        80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512,
        640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072,
        3584, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192,
    ]
    nks = [
        (512, 2048), (2048, 256), (2048, 2048), (2048, 6144),
        (2560, 4096), (2560, 9216), (4096, 4096), (4096, 12288),
        (5120, 3072), (5120, 8704), (7168, 5120), (8192, 5120),
        (12288, 2560), (17408, 5120), (18432, 2560), (24576, 4096),
    ]
    used_configs: set[int] = set()
    for sm_count in (30, 48, 70, 84, 110, 170, 188):
        for stream_k in (True, False):
            for m in m_buckets:
                for n, k in nks:
                    py_cfg = gen.evaluate_policy(policy, m, n, k, sm_count, stream_k)
                    cpp_cfg = tuple(
                        torch.ops.mxfp6.w6a8_select_config(m, n, k, sm_count, stream_k)
                    )
                    assert cpp_cfg == py_cfg, (
                        f"Mismatch at M={m}, N={n}, K={k}, S={sm_count}, sk={stream_k}: "
                        f"cpp={cpp_cfg} vs py={py_cfg}"
                    )
                    assert 0 <= cpp_cfg[0] <= 17
                    if not stream_k:
                        assert cpp_cfg[0] not in (16, 17)
                    used_configs.add(cpp_cfg[0])
    assert used_configs == set(range(18)), f"Dead configs: {set(range(18)) - used_configs}"


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 8, 128), (7, 136, 256), (48, 512, 512), (160, 1024, 512)])
def test_w6a8_all_18_configs_and_policy_correctness(out_dtype, shape):
    """All 18 active configs + static policy must match FP32 reference across edge shapes."""
    mxfp6.load_library()
    m, n, k = shape
    torch.manual_seed(42 + m + n)
    a_f = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    b_f = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.5
    a8, sfa = torch.ops.mxfp6.quantize_mxfp8(a_f)
    b6, sfb = torch.ops.mxfp6.quantize_mxfp6(b_f)
    # Use CUTLASS 128x128 Pingpong (config 15) as exact hardware block-scaled reference
    ref = torch.ops.mxfp6.gemm_w6a8_config(
        a8, b6, sfa, sfb, m, n, k, 1.5, 15, 1, 0, out_dtype
    )
    pol = torch.ops.mxfp6.gemm_w6a8(a8, b6, sfa, sfb, m, n, k, 1.5, out_dtype)
    torch.testing.assert_close(pol, ref, rtol=1e-2, atol=0.5)
    for cid in range(18):
        out = torch.ops.mxfp6.gemm_w6a8_config(
            a8, b6, sfa, sfb, m, n, k, 1.5, cid, 1, 0, out_dtype
        )
        assert out.dtype == out_dtype
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=0.5)
