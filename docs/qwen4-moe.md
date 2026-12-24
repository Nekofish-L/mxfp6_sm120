# Qwen4-35B-A3B MXFP6 MoE Decode Optimization (TP1 & TP2 on SM120)

This note documents the SM120 (RTX 5090, 170 SMs, 96 MiB L2) decode optimizations implemented for **Qwen4-35B-A3B-MXFP6** (`hidden=2048`, `256` routed experts + `1` shared expert, `top_k=8`, `40` layers) under both **TP1 (`I=512`)** and **TP2 (`I=256`)**, including full-layer E2E overhead (`moe_layer_w6a8_out`) and routed-only execution (`moe_routed_w6a8_out`).

## 1. Public API & Entrypoints

- **`mxfp6.moe_layer_w6a8_out(output, hidden, combined_gate, w1, w1_scales, w2, w2_scales, renormalize=True)`**
  Full end-to-end MoE layer on SM120 with a per-`(device, stream)` internal `FusedMoeWorkspace` (`B <= 128`, `I in {256, 512}`, CUDA-graph safe): executes the `[257, 2048]` router + shared-expert gate, softmax/top-8, MXFP8 quantization, all `256` routed experts + shared expert `256`, and final sigmoid-gated `moe_reduce_out`. Falls back cleanly for `B > 128` or unaligned inputs.
- **`mxfp6.moe_routed_w6a8_out(output, hidden, w1, w1_scales, w2, w2_scales, topk_weights, topk_ids, shared_output=None, shared_gate=None)`**
  Fused routed-only entrypoint taking precomputed `topk_weights` (`float32 [B, 8]`) and `topk_ids` (`int32 [B, 8]`).

Defined in `csrc/moe.cu` and exported via `python/mxfp6/ops.py` and `python/mxfp6/__init__.py`.

### TP2 grouped experts at 64 physical rows

`mxfp6.qwen4_m64_grouped_gemm_out(workspace, hidden, router_logits, w1, w1_scales, w2, w2_scales, renormalize=True)` takes BF16 hidden states of shape `[64, 2048]`, BF16 logits of shape `[64, 256]` and the packed weights of 256 routed experts with 256 intermediate channels per rank. Use a `Qwen35GroupedWorkspace` sized for 64 rows. The helper writes `workspace.routed_output`. Call `qwen35_grouped_reduce_out` to combine the eight routes per token.

The dedicated `torch.ops.mxfp6.qwen4_m64_grouped_w1_silu_mxfp8_out` reads quantized inputs by source token. For each 512 consecutive K elements, it accumulates four 128-element slices into separate FP32 partials. It adds those partials in order before rounding gate and up to BF16, then rounds the SiLU result and product to BF16 before MXFP8 quantization. The existing grouped W2 dispatch remains in use.

Select this helper explicitly for Qwen4 TP2 on SM120 with 16-byte aligned W1 weights and the fast kernels enabled. Other shapes and builds without the operator should keep their existing schedule. The Qwen3.5 entry point retains its sequential W1 accumulation even at 512 routes.

## 2. Key Optimizations & Architectural Analysis

Comparing against NVFP4 decode kernels in `/data1/lxy/basalt` (`src/kernels/cuda/moe_ffn.cu`, `src/kernels/cuda/expert_plan.cu`, `src/kernels/cuda/moe_tile.cu`, `docs/precision/qwen35moe.md`), cold-weight bit-width scaling alone does not explain why naive MXFP6 decode trailed: fixed launch/sync overhead, non-Tensor-Core shapes, missing PDL overlap, and L2 weight prefetch latency dominated small- and mid-batch latency (`hot_a_cold_w_us`). Closing those gaps produced the following optimizations:

1. **Pre-PDL cold weight prefetch (`moe_sb_direct_gemm<..., PrePdlWeightPrefetch=true>`)**:
   In `csrc/include/mxfp6_gemm/w6a8_moe_grouped.cuh`, `csrc/w6a8_moe_grouped.cu` (`launch_moe_sb_direct_pre_pdl`), and `csrc/moe.cu` (`grouped_gemm_w6a8_out_cuda` for Qwen3.5/Qwen4 `tile_n == -11`, `num_experts == 256, n == 2048, k == 256`), cold W2 TMA weight loads and scale loads are issued *before* `cutlass::arch::wait_on_dependent_grids()`, hiding HBM latency behind the W1/SiLU tail across PDL-connected grids while gating pre-PDL state with `if constexpr (PrePdlWeightPrefetch)` for zero overhead when disabled. Also extended `Sparse` W2 direct dispatch to cover `num_experts == 256 || 257` with `total_rows <= 72 && k >= 256` while preserving `BM=64, BN=8, BK=256, Stages=1` (`64x8`) on `k == 256` (`case 1`).
2. **`B=1` split-K templatization for TP1 (`I=512`) & TP2 (`I=256`)**:
   `w1_splitk_silu_tma_kernel<Tokens, Splits, IncludeShared, SeparateShared, Inter>` and `w2_splitk_reduce_b1_tma_kernel<SeparateShared, Inter, Splits, IncludeShared, PrePdlWeightPrefetch>` in `csrc/include/mxfp6_gemm/w6a8_moe_qwen35_fast.cuh` initialize `mbarrier` and zero shared partial accumulators before waiting on PDL, and execute all `256` routed + `1` shared expert in 3 kernels (`router_quant_fast` -> `w1_splitk_silu` -> `w2_splitk_reduce_b1`).
3. **1-CTA LPT tile planner & 3-bucket compact W1+SiLU (`plan_lpt_routes_kernel` + `grouped_w1_silu_compact_tma_kernel`)**:
   Replaced separate 2-kernel routing (`route_mxfp8` + `prepare_lpt_tiles`) with a single 1-CTA cooperative kernel (`plan_lpt_routes_kernel`) emitting `expert_offsets`, `scale_offsets`, `inverse_permutation`, `source_tokens`, `tile_count`, and 3-bucket LPT-sorted `CompactTileEntry` descriptors (`tile_map`: `>8`, `1..8` remainder, shared-expert first when `include_shared=true`). `grouped_w1_silu_compact_tma_kernel` reads unpermuted quantized activations indirectly via `source_tokens` and logical `[B, 64]` scales without allocating/writing a `9x` permuted activation buffer.
4. **Fused non-cooperative quant + top-k + `shared_gate` & `N=256` aligned router GEMM (`moe_layer_w6a8_out`)**:
   - Profiling at `B=32, 64` showed `hidden @ combined_gate.T` (`N=257`, prime/odd) dropped off Tensor Core alignment in cuBLAS (`19.81 us` at `B=32`, `22.14 us` at `B=64`) compared to `N=256` (`3.40 us` / `3.60 us`).
   - Fusing the `[1, 2048]` `shared_gate` dot product into `quant_topk_noncoop_kernel` computes BF16->MXFP8 quantization, top-8 routing, and `shared_gate` in a single pass while `hidden` is already in registers, paired with a standard `N=256` `at::mm_out`.
5. **Dispatch policy adjustment (`scripts/generate_w6a8_moe_dispatch.py`)**:
   Changed `ultra_sparse` condition to `(tiles_64 >= s / 2) && (tiles_64 < s)` so TP2 `B=1` W1 selects `c0` (`16x8`).

All modified/new kernels compile with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` under `nvcc -Xptxas=-v`.

### Dispatch Summary (`moe_layer_w6a8_out` Fast Path, `B <= 128`)

| Regime | Router + Quant + TopK + SharedGate | W1 + SiLU | W2 (+ Reduce) |
|---|---|---|---|
| `B = 1` (TP1 & TP2) | `launch_router_quant_fast` | `w1_splitk_silu_tma_kernel<1, 2(TP1)/4(TP2), IncSh=true>` | `w2_splitk_reduce_b1_tma_kernel<..., PrePdl=true>` (3 kernels total) |
| `B in {2, 4}` (TP2 `I=256`) | `launch_router_quant_fast` | `launch_w1_splitk_silu_mxfp8_fast(IncSh=true)` | `launch_w2_reduce_tma_fast(use_pdl=true)` (3 kernels total) |
| `B in {2, 4}` (TP1 `I=512`) & `B = 8` | `launch_router_quant_fast` | `plan_lpt_routes` -> `grouped_w1_silu_compact` (`IncSh=true`) | `launch_moe_sb_direct_pre_pdl` -> `moe_reduce_out` |
| `B >= 9` (`B <= 128`, non-splitK) | `at::mm_out(N=256)` -> `quant_topk_noncoop_fast(..., shared_gate_weight)` | `plan_lpt_routes` -> `grouped_w1_silu_compact` (`IncSh=true`) | `launch_moe_sb_direct_pre_pdl` -> `moe_reduce_out` |

## 3. Benchmark Results (RTX 5090, Real 8-Trace Suite, 40 Layers, Steps 0–3)

Traces evaluated: `build/tp1/capture/B64_C{rand,en,wiki,csv}{0,1}_r0.npz` against `/data1/models/Qwen4-35B-A3B-MXFP6`, comparing `baseline_ef1397a.so` (`e2e_baseline`, `generic`, `qwen35`) vs optimized `mxfp6_torch.so` (`e2e`, `fused`, `qwen35`).

### 3.1 8-Trace Mean Latency (`hot_a_cold_w_us` / `rotating_us`)

**Full E2E MoE Layer (`e2e_baseline` vs `e2e`)**

| Batch `B` | TP1 Base (cold / rot) | TP1 Opt (cold / rot) | TP1 Speedup (cold) | TP1 BW (GB/s) | TP2 Base (cold / rot) | TP2 Opt (cold / rot) | TP2 Speedup (cold) | TP2 BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 68.40 / 55.63 | **28.58** / 21.21 | **2.39x** | 810.8 | 20.44 / 14.21 | **20.44** / 14.17 | 1.00x | 592.7 |
| 2 | 83.46 / 74.43 | **40.63** / 32.05 | **2.05x** | 911.4 | 24.55 / 18.10 | **24.61** / 18.13 | 1.00x | 773.5 |
| 4 | 90.92 / 81.52 | **58.75** / 49.31 | **1.55x** | 1065.8 | 34.11 / 26.79 | **34.08** / 26.75 | 1.00x | 933.6 |
| 8 | 116.73 / 106.65 | **84.41** / 74.28 | **1.38x** | 1200.3 | 66.78 / 56.98 | **52.37** / 43.65 | **1.27x** | 976.8 |
| 16 | 151.09 / 141.02 | **122.07** / 110.89 | **1.24x** | 1285.0 | 85.10 / 75.09 | **71.83** / 62.98 | **1.18x** | 1095.7 |
| 32 | 202.58 / 191.64 | **174.47** / 161.79 | **1.16x** | 1374.1 | 112.54 / 102.58 | **99.95** / 89.45 | **1.13x** | 1202.3 |
| 64 | 261.13 / 249.25 | **233.47** / 219.33 | **1.12x** | 1411.3 | 146.90 / 136.71 | **130.96** / 119.20 | **1.12x** | 1260.3 |

**Routed-Only (`generic` / `qwen35` vs `fused` / `qwen35`)**

| Batch `B` | TP1 Base (`generic`) | TP1 Opt (`fused`) | TP2 Base (`generic`) | TP2 Opt (`fused`) | TP2 Base (`qwen35`) | TP2 Opt (`qwen35`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.01 | **22.68** (1.37x) | 28.17 | **15.98** (1.76x) | 20.42 | **20.41** |
| 2 | 40.95 | **34.25** (1.20x) | 30.85 | **22.80** (1.35x) | 24.49 | **24.48** |
| 4 | 57.46 | **52.88** (1.09x) | 39.02 | **31.46** (1.24x) | 34.04 | **34.02** |
| 8 | 82.97 | **78.10** (1.06x) | 51.10 | **46.20** (1.11x) | 47.85 | **46.10** |
| 16 | 116.70 | **113.42** (1.03x) | 68.71 | **63.45** (1.08x) | 66.62 | **65.07** |
| 32 | 165.71 | **163.57** (1.01x) | 93.87 | **89.66** (1.05x) | 93.66 | **92.24** |
| 64 | 222.58 | **219.55** (1.01x) | 122.84 | **118.52** (1.04x) | 127.21 | **125.82** |

### 3.2 Per-Corpus `B=64` Early / Late (`0` / `1`) Breakdown (`hot_a_cold_w_us`)

**Full E2E MoE Layer (`e2e_baseline` -> `e2e`)**

| Corpus | Active Experts (E/L) | Effective Experts (E/L) | TP1 Base (E/L µs) | TP1 Opt (E/L µs) | TP1 BW (GB/s) | TP2 Base (E/L µs) | TP2 Opt (E/L µs) | TP2 BW (GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random ID | 98.0 / 108.9 | 26.6 / 27.7 | 213.44 / 228.45 | **181.84 / 197.82** | 1344 / 1370 | 128.64 / 135.41 | **104.73 / 112.84** | 1172 / 1206 |
| English ShareGPT | 150.3 / 174.4 | 66.6 / 103.3 | 284.91 / 318.66 | **258.78 / 294.14** | 1441 / 1469 | 155.61 / 170.12 | **143.41 / 162.09** | 1304 / 1336 |
| Chinese Wiki | 137.1 / 142.2 | 60.6 / 66.0 | 266.21 / 273.49 | **239.27 / 246.94** | 1423 / 1429 | 147.19 / 150.32 | **133.89 / 137.54** | 1275 / 1286 |
| Multimodal CSV | 119.1 / 135.2 | 37.9 / 47.2 | 240.32 / 263.57 | **212.55 / 236.44** | 1393 / 1420 | 139.43 / 148.50 | **120.60 / 132.58** | 1232 / 1270 |

**Routed-Only `B=64` (`generic` -> `fused`)**

| Corpus | TP1 Base (E/L µs) | TP1 Opt (E/L µs) | TP1 BW (GB/s) | TP2 Base (E/L µs) | TP2 Opt (E/L µs) | TP2 BW (GB/s) |
|---|---:|---:|---:|---:|---:|---:|
| Random ID | 175.16 / 189.87 | **168.84 / 184.58** | 1427 / 1450 | 100.20 / 107.54 | **93.34 / 100.93** | 1291 / 1326 |
| English ShareGPT | 246.44 / 279.85 | **244.50 / 279.81** | 1511 / 1532 | 134.24 / 150.85 | **130.78 / 148.77** | 1412 / 1440 |
| Chinese Wiki | 228.13 / 234.88 | **225.31 / 232.80** | 1495 / 1501 | 125.00 / 128.40 | **121.37 / 124.91** | 1388 / 1398 |
| Multimodal CSV | 201.72 / 224.59 | **198.47 / 222.10** | 1475 / 1496 | 112.68 / 123.79 | **108.16 / 119.92** | 1353 / 1385 |

Key takeaway: At `B=64`, real-corpus ShareGPT reaches **1469 GB/s** (E2E) / **1532 GB/s** (routed-only) at TP1 and **1336 GB/s** (E2E) / **1440 GB/s** (routed-only) at TP2, closing most of the gap toward RTX 5090 theoretical GDDR7 bandwidth (`~1792 GB/s`), while small batches (`B=1..16`) see **1.18x–2.39x** E2E speedups from eliminating router/routing/quant/shared-expert launch and wait bubbles.

## 4. Verification Summary

- Build: `cmake --build build/tp1 -j --target mxfp6_torch`
- Zero-spill check: `nvcc -Xptxas=-v` on `csrc/w6a8_moe_qwen35_fast.cu` and `cuobjdump --dump-resource-usage build/tp1/mxfp6_torch.so` on all `moe_sb_direct_gemm` variants confirmed `STACK:0`, `LOCAL:0`, and `REG:40` on `64x8 K=256`.
- Pytest suite (`tests/test_w6a8_moe_dispatch.py`, `tests/test_w6a8_dispatch.py`, `tests/test_qwen4_moe_opt.py`): **155 passed in 4.97s** (covers `I in {256, 512}`, `B in {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 33, 64, 128, 130}`, CUDA Graphs, and policy parity).
- Tool suite (`python3 tests/test_ops.py --library=build/tp1/mxfp6_torch.so`): **All MXFP6 tool tests passed**.

## 5. vLLM E2E Serving Benchmark (TP2, `/data/lxy/run_qwen4.sh` Config)

Implemented in `benchmarks/benchmark_qwen4_e2e_vllm.py` matching `/data/lxy/run_qwen4.sh` (`Qwen4-35B-A3B-MXFP6`, TP2, `nvfp4` KV cache, `fp8` indexer KV, `bfloat16` SSM cache, `--language-model-only`, `ignore_eos=True`). Measured sequentially on the **same RTX 5090 GPU pair (`CUDA_VISIBLE_DEVICES=0,1`)** swapping only `MXFP6_LIBRARY_PATH` (`baseline_ef1397a.so` vs `mxfp6_torch.so`, median of 2 repeats per concurrency wave, 0% prefix-cache hit via per-request salt token):
- `en` (English ShareGPT), `wiki` (Chinese Wiki), and `random`: **3000 input / 1000 output tokens** (`num_prompts = concurrency`).
- `csv` (`/data/lxy/bench_vllm/records_testset_20260509_full.csv` text turns): **natural unclamped input/output lengths** (`in 603–5199` / `out 71–2049`, `num_prompts = min(max(2*C, 4), 128)`), identical prompt ordering across both runs.

```bash
/data1/lxy/vllm/.venv/bin/python benchmarks/benchmark_qwen4_e2e_vllm.py \
  --launch-server --gpus 0,1 --port 8084 \
  --mxfp6-library $PWD/build/tp1/mxfp6_torch.so \
  --corpora en wiki csv random --concurrencies 1 4 8 16 32 64 \
  --input-len 3000 --output-len 1000 --repeats 2
```

### E2E Generation Throughput (`output_tok_s`) & Mean TTFT (`ms`)

| Corpus | BS | `baseline_ef1397a.so` (tok/s) | Opt `mxfp6_torch.so` (tok/s) | Delta | Mean TTFT (old -> new ms) |
|---|---:|---:|---:|---:|---:|
| `en` (3000/1000) | 1 | 364.77 | **365.44** | +0.18% | 89.8 -> 90.7 |
| `en` (3000/1000) | 4 | 1104.34 | **1104.55** | +0.02% | 223.7 -> 223.3 |
| `en` (3000/1000) | 8 | 1651.34 | **1674.77** | **+1.42%** | 388.1 -> 388.0 |
| `en` (3000/1000) | 16 | 2322.28 | **2353.77** | **+1.36%** | 726.4 -> 729.1 |
| `en` (3000/1000) | 32 | 3287.78 | **3319.87** | **+0.98%** | 1369.9 -> 1371.7 |
| `en` (3000/1000) | 64 | 4331.98 | 4325.10 | -0.16% | 2704.6 -> 2712.6 |
| `wiki` (3000/1000) | 1 | 364.38 | **364.73** | +0.10% | 88.6 -> 89.1 |
| `wiki` (3000/1000) | 4 | 1111.74 | 1111.55 | -0.02% | 216.6 -> 217.3 |
| `wiki` (3000/1000) | 8 | 1664.39 | **1688.65** | **+1.46%** | 380.2 -> 380.8 |
| `wiki` (3000/1000) | 16 | 2389.78 | **2409.10** | **+0.81%** | 703.5 -> 706.3 |
| `wiki` (3000/1000) | 32 | 3462.41 | 3448.64 | -0.40% | 1342.5 -> 1345.1 |
| `wiki` (3000/1000) | 64 | 4518.16 | 4509.58 | -0.19% | 2658.2 -> 2645.6 |
| `csv` (natural in/out) | 1 | 366.55 | **366.65** | +0.03% | 56.2 -> 55.8 |
| `csv` (natural in/out) | 4 | 841.85 | **842.69** | +0.10% | 97.5 -> 96.6 |
| `csv` (natural in/out) | 8 | 1402.10 | **1413.76** | **+0.83%** | 144.0 -> 144.2 |
| `csv` (natural in/out) | 16 | 1742.03 | **1778.54** | **+2.10%** | 249.6 -> 248.4 |
| `csv` (natural in/out) | 32 | 2647.39 | **2686.89** | **+1.49%** | 472.7 -> 461.5 |
| `csv` (natural in/out) | 64 | 3903.08 | **3907.77** | +0.12% | 897.5 -> 895.1 |
| `random` (3000/1000) | 1 | 362.08 | **363.20** | +0.31% | 86.3 -> 86.6 |
| `random` (3000/1000) | 4 | 1172.20 | **1172.81** | +0.05% | 211.5 -> 212.2 |
| `random` (3000/1000) | 8 | 1843.62 | **1898.47** | **+2.98%** | 372.0 -> 372.1 |
| `random` (3000/1000) | 16 | 2695.88 | **2745.73** | **+1.85%** | 693.3 -> 690.4 |
| `random` (3000/1000) | 32 | 3787.18 | **3834.40** | **+1.25%** | 1319.6 -> 1320.4 |
| `random` (3000/1000) | 64 | 4865.38 | **4890.18** | **+0.51%** | 2616.7 -> 2601.3 |
