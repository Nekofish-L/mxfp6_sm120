"""Public API and native workspace regressions shared with the MXFP6 workflow."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
import mxfp6
import mxfp6.mxfp8 as mxfp8

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,n,k", [(3, 128, 128), (17, 256, 512), (65, 384, 1024)])
def test_public_gemm_and_float_activation(m, n, k, dtype):
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    qa = mxfp8.quantize_activation(a)
    qb = mxfp8.quantize_mxfp8(b)
    expected = mxfp8.gemm(qa, qb)
    torch.testing.assert_close(mxfp8.gemm(a, qb), expected, rtol=0, atol=0)
    torch.testing.assert_close(mxfp8.gemm_from_float(a, qb), expected, rtol=0, atol=0)
    torch.testing.assert_close(mxfp8.gemm_w8a8(qa, qb), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        mxfp8.gemm_packed(qa.values, qb.values, qa.scales, qb.scales, m, n, k),
        expected,
        rtol=0,
        atol=0,
    )
    assert mxfp8.warmup(a, qb, iterations=1) == mxfp8.select_config(m, n, k)
    for alpha, dtype in [(2.0, torch.bfloat16), (1.0, torch.float16)]:
        with pytest.raises(ValueError):
            mxfp8.gemm(qa, qb, alpha, out_dtype=dtype)


def test_compiled_policy_matches_source_intervals():
    import importlib.util

    mxfp8.load_library()
    path = ROOT / "python/mxfp6/mxfp8_dispatch.json"
    policy = json.loads(path.read_text())
    assert policy["version"] == 3
    assert (
        torch.ops.mxfp8_sm120.policy_sha256()
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )

    spec = importlib.util.spec_from_file_location(
        "generate_mxfp8_dispatch", ROOT / "scripts/generate_mxfp8_dispatch.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    valid_tactics = set(mxfp8.available_configs())
    policy_tactics = {cfg[0] for cfg in policy["tactics"].values()}
    assert valid_tactics == policy_tactics
    assert mxfp8.available_configs() == tuple(sorted(policy_tactics))
    assert mxfp8.available_configs(stream_k_only=True) == (815, 816, 916)

    with pytest.raises(ValueError, match="m, n, and k must be positive"):
        mxfp8.select_config(0, 128, 128)
    with pytest.raises(ValueError, match="sm_count must be non-negative"):
        mxfp8.select_config(16, 128, 128, sm_count=-1)

    device_sms = torch.cuda.get_device_properties(0).multi_processor_count
    sm_variants = (30, 36, 48, 70, 84, 110, 170, 188)
    ms = (1, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 384, 512, 1024, 2048, 4096, 8192, 16384)
    ns = (128, 512, 1024, 2048, 2560, 5120, 7168, 8192, 10240, 12288, 14336, 18432, 28672)
    ks = (128, 1024, 2048, 2560, 3584, 4096, 6144, 9216, 17408)

    for sm in sm_variants:
        for m in ms:
            for n in ns:
                for k in ks:
                    actual = tuple(mxfp8.select_config(m, n, k, sm_count=sm))
                    expected = gen.evaluate_policy(policy, m, n, k, sm)
                    assert actual == expected, (sm, m, n, k, actual, expected)
                    assert actual[0] in policy_tactics

    # Default sm_count=0 must resolve to the active CUDA device's SM count.
    for m, n, k in [(16, 2048, 2048), (128, 2560, 9216), (512, 12288, 2560), (8192, 18432, 2560)]:
        assert mxfp8.select_config(m, n, k) == mxfp8.select_config(m, n, k, sm_count=device_sms)

    # Verify SM-count adaptation across SM120 variants:
    # 1) Deep-K transition Split-K scales down with SM count (4 -> 2 -> 1).
    c170 = mxfp8.select_config(128, 2560, 9216, sm_count=170)
    c84 = mxfp8.select_config(128, 2560, 9216, sm_count=84)
    c48 = mxfp8.select_config(128, 2560, 9216, sm_count=48)
    assert c170.splits == 4 and c84.splits == 2 and c48.splits == 1
    # 2) Wave-quantized prefill adapts tile size to SM count (512x12288: 192 CTAs is 1.13 waves
    #    on 170 SMs -> 128x128 wins, but exact 4.00 waves on 48 SMs -> 128x256 wins).
    assert mxfp8.select_config(512, 12288, 2560, sm_count=170).config_id == 781
    assert mxfp8.select_config(512, 12288, 2560, sm_count=48).config_id == 1262


def test_native_workspace_lanes_and_backend_isolation():
    code = r"""
import torch,mxfp6
import mxfp6.mxfp8 as api
runs=[]
for m,n,k,t in [(1,128,8704,815),(17,256,4096,816),(96,384,2048,916)]:
    a=api.quantize_mxfp8(torch.randn(m,k,device='cuda',dtype=torch.bfloat16))
    b=api.quantize_mxfp8(torch.randn(n,k,device='cuda',dtype=torch.bfloat16))
    config=api.W8A8Config(t,4,1,0)
    runs.append((a,b,lambda a=a,b=b,c=config:api.gemm_w8a8(a,b,config=c)))
refs=[fn().clone() for a,b,fn in runs]
api.begin_workspace_planning()
for a,b,fn in runs:fn()
assert api.workspace_stats()['layouts']>=2
assert mxfp6.workspace_stats()['planning']==0
stats=api.finalize_workspace_planning()
assert stats['frozen'] and stats['arena_bytes']>0
streams=[torch.cuda.Stream(),torch.cuda.Stream()]
graphs=[]
for i,stream in enumerate(streams):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runs[i][2]()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=runs[i][2]()
    graphs.append((graph,out))
for _ in range(50):
    for stream,(graph,out) in zip(streams,graphs):
        with torch.cuda.stream(stream):graph.replay()
torch.cuda.synchronize()
for i,(_,out) in enumerate(graphs):torch.testing.assert_close(out,refs[i],rtol=0,atol=0)
# Mutate values and scales without allocating replacement workspace.
for i,(a,b,fn) in enumerate(runs[:2]):
    replacement=api.quantize_mxfp8(torch.randn(a.rows,a.k,device='cuda',dtype=torch.bfloat16)*.125)
    a.values.copy_(replacement.values);a.scales.copy_(replacement.scales)
    replacement=api.quantize_mxfp8(torch.randn(b.rows,b.k,device='cuda',dtype=torch.bfloat16)*8)
    b.values.copy_(replacement.values);b.scales.copy_(replacement.scales)
    graph,out=graphs[i];graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(out,fn(),rtol=0,atol=0)
assert api.workspace_barriers_zero()
assert api.workspace_stats()['fallback_launches']==0
assert api.workspace_stats()['lanes']==3
assert mxfp6.workspace_stats()['frozen']==0
# Planned ordinary GEMM replay contains no allocation/reset GPU kernels.
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    graphs[0][0].replay();torch.cuda.synchronize()
events=[e for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA]
assert len(events)==1,[e.name for e in events]
try:api.begin_workspace_planning()
except RuntimeError as e:assert 'already frozen' in str(e)
else:raise AssertionError('a frozen arena must not be resized')
print('PASS native pool, two concurrent graph lanes and independent backend pools')
"""
    env = dict(os.environ, MXFP6_AUTOTUNE="off")
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=180)
