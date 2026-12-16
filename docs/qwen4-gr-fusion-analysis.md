# Qwen4-35B-A3B-MXFP6 Gated Residual (GR) Kernel Fusion Boundary Analysis & SM120 Optimization

This report documents the roofline analysis, Nsight Compute root-cause profiling, upstream/internal/downstream kernel fusion boundary design (**B0–B7**), and measured SM120 (RTX 5090) optimization results for Gated Residual (HyperConnection) in `/data1/models/Qwen4-35B-A3B-MXFP6` vs the matched BF16-GR checkpoint `/data1/models/Qwen4-35B-A3B-MXFP6-BF16GR`.

All benchmark numbers below were measured via CUDA Graph replay across **all 81 real GR weight stations** (40 attention + 40 MoE + 1 final mixer) on NVIDIA RTX 5090 (SM120a, 170 SMs, 96 MiB L2, 1792 GB/s GDDR7, CUDA 13.0).

---

## 1. Exact GR Architecture & Roofline Analysis

Qwen4-35B-A3B-MXFP6 uses 40 decoder layers (30 GDN `linear_attention` + 10 QSA `full_attention`), each with two GR stations (pre-attention / pre-MoE) plus one final mixer without injection (**81 GR stations total**):

- **Dimensions**: $C = 4$ residual streams, $D = 2048$ hidden size, $K = C \cdot D = 8192$, bottleneck rank $r = 256$.
- **Exact computation per station**:
  1. **Residual combine** (omitted on layer 0): $R \leftarrow R + 2 \cdot \sigma(j_{\text{prev}} / 4) \odot Y_{\text{prev}}$ (`[M, 4, 2048]`, BF16)
  2. **Grouped RMSNorm**: $X_n = \text{RMSNorm}_D(R) \odot (1 + w_{\text{norm}})$ (`[M, 8192]`, BF16)
  3. **Down projection (MXFP6 W6A8)**: $Z = X_n W_{\text{down}}^\top$ (`[M, 8192] × [256, 8192]`)
  4. **Branch injection (BF16)**: $J = X_n W_{\text{inject}}^\top$ (`[M, 8192] × [4, 8192]`, omitted on final mixer)
  5. **Activation**: $H = \text{SiLU}(Z / 4)$ (`[M, 256]`, BF16)
  6. **Up projection (MXFP6 W6A8)**: $G = H W_{\text{up}}^\top$ (`[M, 256] × [8192, 256]`)
  7. **Gate & stream mix**: $X_{\text{mix}} = \frac{1}{4}\sum_{s=0}^{3} X_{n,s} \odot \sigma(G_s)$ (`[M, 2048]`, BF16)
  8. **Downstream MXFP8 producer**: $Q(X_{\text{mix}}) \to (\text{FP8 E4M3}, \text{CUTLASS packed UE8M0})$ feeding `in_proj_qkvz` / `qkv_proj` / MoE projections
  9. **MoE-only scalar gate (40 stations)**: $s_{\text{se}} = X_{\text{mix}} W_{\text{se\_gate}}^\top$ (`[M, 2048] × [1, 2048]`, BF16)

### Weight Footprint & Theoretical Floor (RTX 5090)

| Weight Tensor | MXFP6 GR | BF16 GR | Ratio |
|---|---:|---:|---:|
| `hc_norm` BF16 `[8192]` | 16 KiB | 16 KiB | 1.00× |
| `W_down` `[256, 8192]` (+ UE8M0 scales) | 1,600 KiB | 4,096 KiB | 2.56× |
| `W_inject` BF16 `[4, 8192]` | 64 KiB | 64 KiB | 1.00× |
| `W_up` `[8192, 256]` (+ UE8M0 scales) | 1,600 KiB | 4,096 KiB | 2.56× |
| **Total per GR station** | **3.203 MiB** | **8.078 MiB** | **2.52× smaller** |
| **Ideal DRAM time @ 1792 GB/s** | **1.87 µs** | **4.73 µs** | **2.52× faster** |

MXFP6 GR moves **2.52× fewer weight bytes** than BF16 GR, so MXFP6 should beat BF16 decisively across all batch sizes—yet before optimization, MXFP6 GR was **2.2× slower** than BF16 GR at decode (`27.7 µs` vs `12.5 µs` at `M=1`) and `2.3×` slower at `M=128` (`46.0 µs` vs `19.9 µs`).

---

## 2. Root-Cause Profiling (Nsight Compute & Component Breakdown)

Per-component timings (`build/qwen4-gr-check/baseline_breakdown.csv`) and `ncu` profiling exposed four structural bottlenecks:

1. **Unfused MXFP6 Split Pipeline (9 launches)**:
   - `down_mxfp6` (`gemm_w6a8`, `N=256, K=8192`): At `M=1..64` takes `13.7–16.7 µs`; at `M=128..2048` launches `grid=(1, 4, 1)` (**only 4 CTAs on 170 SMs!**, **3.64% DRAM BW**), stalling at a flat **28.7 µs**!
   - Three standalone quantizers (`quant_xn` + `quant_h` + `quant_xmix`) + `combine_norm` + `inject_bf16` + `silu` + `gate_mix` add **7.7–13.5 µs** of pure launch overhead and redundant global memory round-trips at `M ≤ 64`.
2. **Initial WIP `qwen4_gr_decode` (`post_mxfp6_wip`, `M ≤ 64` only)**:
   - Left `hc_combine_norm` before (+1.1–1.7 µs) and `quant_xmix` after (+1.4–1.5 µs) unfused -> full `M=1` took **12.44 µs**, tying BF16 (`12.51 µs`).
   - At `M=1`, its 1-launch cooperative kernel achieved only **15.17% DRAM BW**, **14.36% active warps**, and **4.62% SM throughput** because:
     - 2× `grid.sync()` barriers (~3–4 µs) forced 340 CTAs even though only 136 were active in Phase 1 and 64 in Phase 3 (**204/340 CTAs idle**).
     - Synchronous unpipelined loads (`SlabRaw::load`) and `expand4` inside the token loop.
   - At `M=32`, its `split_down` kernel achieved only **18.81% DRAM BW** (6.78 µs alone) because it reloaded `W_down` 4× and re-quantized `xn` 4× across tiles.
3. **Prefill L2 Thrashing (`M=2048`)**:
   - At `M=1024`, active intermediates `res (16 MiB) + xn (16 MiB) + xn_fp8 (8 MiB) + g (16 MiB) + x_mix (4 MiB) = 60 MiB < 96 MiB L2`.
   - At `M=2048`, working set doubles to **120 MiB > 96 MiB L2**, causing `combine_norm` alone to jump 4× (`12.75 µs -> 50.59 µs`) and full GR to jump 2.5× (`60 µs -> 150 µs`).

---

## 3. Kernel Fusion Boundary Analysis (B0–B7)

We systematically evaluated every candidate fusion boundary upstream, internally, and downstream. The measurements below predate the fixed-order injection reduction now used for `M > 256`:

| Boundary | Candidate Fusion | Decision | Measured / Architectural Justification |
|---|---|---|---|
| **B0** (Upstream) | Fuse `o_proj`/`out_proj` + `hc_combine_norm` | **DO NOT FUSE** | `RMSNorm` requires a full `D=2048` reduction incompatible with N-tiled GEMM epilogues; fusing only `combine` increases traffic from 56 -> 64 KiB/tok and breaks TP=2 `AllReduce` between `o_proj` and residual combine. |
| **B1** (Upstream) | Fuse `hc_combine_norm` + `quant_xn` | **ALWAYS FUSE** | Eliminates `quant_xn` launch (1.46–11.9 µs) and avoids reloading BF16 `xn` (`16 KiB/tok`). At `M ≤ 128`, keep `W_inject` **out** of K1 so `4*M` CTAs stay ultra-fast (~1.1 µs) and trigger PDL early. At `M > 256`, fuse `W_inject` into 4-CTA/tok K1; each CTA writes a partial that K3 reduces in a fixed order. |
| **B2** (Internal) | 1-Launch Cooperative vs **3-Launch PDL** (`M ≤ 128`) | **3-LAUNCH PDL** | Measured on 81 weights: **6.62 vs 9.81 µs at M=1**, **6.81 vs 10.32 µs at M=8**. Eliminates 2–3× `grid.sync()` (~3.5 µs), lets each phase pick its optimal grid (`4*M` -> `(8*SP+8, m_tiles)` -> `(64, m_tiles)`), and PDL overlaps weight prefetching across K1->K2->K3 saving **0.80–1.38 µs**. |
| **B3** (Internal) | Fuse `down` + parallel Tensor Core `inject` + atomic `reduce + /4 + SiLU + quant_h` | **FUSE (`M ≤ 256`)** | `TileN=32` matches MXFP8 group width exactly so the last arriving Split-K CTA does warp-shuffle `quantize_warp32(SiLU(z/4))` in-register—`z [M,256]` never hits DRAM. 8 parallel CTAs compute BF16 `inject` via `mma.sync.aligned.m16n8k16` (replacing scalar loop cut M=16 from 13.48 -> 9.05 µs). |
| **B4 / B5** (Internal) | Stream-interleaved `W_up` (`[2048, 4]`) + register-only `gate_mix` | **FUSE (`M ≤ 128`)** | Reordering `W_up` at load time from `[4, 2048]` to `[2048, 4]` places all 4 streams of 4 channels inside one warp -> 2-shuffle (`xor 4`, `xor 8`) reduction in registers, zero gate SMEM transpose, and `g [M, 8192]` is **never materialized**! |
| **B5-alt** (Ablation) | Drop BF16 `xn`, dequant `xn_fp8` in `gate_mix` | **REJECTED** | Saves 35 µs at `M=2048`, **but degrades `rel_l2(x_mix)` from `1.7e-4` to `0.0718` (7.2%)**—unacceptable for lossless serving. |
| **B6** (Downstream) | Fuse bit-exact `quant_xmix` (FP8 + CUTLASS packed UE8M0 scales) into GR epilogue | **ALWAYS FUSE** | Zero extra launch, bit-exact match (`torch.equal`) to `mxfp6.quantize_mxfp8(x_mix)` including `kUe8m0One=127` padding rows, saving **1.43–3.96 µs** across 80 stations. |
| **B7-light** (Downstream) | Fuse MoE `shared_expert_gate [1, 2048]` into GR epilogue | **FUSE (40 MoE layers)** | Only 4 KiB weight. Adds only **+0.36 to +0.67 µs** inside K3/K5 while eliminating a **1.64–6.76 µs** standalone GEMV (**4.93 µs at M=1**, net saving **~4.4 µs × 40 layers**!). |
| **B7-heavy** (Downstream) | Fuse `in_proj_qkvz` (`[12288,2048]`), `in_proj_ba` (`[64,2048]`), `mlp.gate` (`[256,2048]`) | **DO NOT FUSE** | Heavy downstream GEMMs require tiling across `N`; fusing would either recompute `up_gate_mix` per output tile or bloat register/SMEM pressure. Emit packed MXFP8 + PDL release at B6 instead. |

---

## 4. Three-Regime Auto-Dispatch Architecture (`csrc/qwen4_gr.cu`)

Because the bottleneck shifts from **launch latency + weight bandwidth** (`M ≤ 128`) to **hardware 6-bit unpack throughput** (`M = 129..256`) to **Tensor Core compute + L2 capacity** (`M > 256`), `qwen4_gr_forward(..., schedule="auto")` dispatches across three regimes:

```
M <= 128 (Regime 1: 3-Launch PDL)
  K1: combine_norm_quant_small          [grid = 4*M]         (BF16 xn + logical xn_fp8/scales)
  K2: down_smallm_mma_inj               [grid = (8*SP+8, mT)] (L1-direct Split-K W6A8 + MMA inject + last-CTA SiLU + quant_h)
  K3: up_smallm_l1                      [grid = (64, mT)]    (stream-interleaved W_up + register gate_mix + B6 MXFP8 + B7 se_gate)

129 <= M <= 256 (Regime 2: 4-Launch Hybrid PDL)
  K1: combine_norm_quant_small          [grid = 4*M]
  K2: down_smallm_mma_inj<PackedHSf=1>  [grid = (40, mT)]    (custom Down beats CUTLASS Stream-K N=256; emits CUTLASS-packed h_sf!)
  K3: CUTLASS UpNormalCoop128x128       [TMA + SM100_SU6_DU8x16_x4_LDSM_N hardware 6-bit unpack]
  K4: gate_mix_quant_fast               [grid = 2*M]         (vectorized gate_mix + B6 MXFP8 + B7 se_gate)

M > 256 (Regime 3: 5-Launch CUTLASS TMA + Fused Glue PDL, L2-Chunked at kL2ChunkM=1024)
  for m0 = 0; m0 < M; m0 += 1024:       // keeps active working set ~60 MiB < 96 MiB L2; exact 128-row scale boundary!
    K1: combine_norm_quant_inject_4cta  [grid = 4*cm]        (zero-spill 8 BF16/thr, injection partials, packed xn_sf)
    K2: CUTLASS DownSwappedSK128x32/64  [Stream-K SplitK=4]  (fixes 4-CTA starvation -> full 170 SM utilization!)
    K3: silu_quant_h_and_inj            [grid = cm]          (SiLU + packed h_sf + fixed-order injection reduction)
    K4: CUTLASS UpNormalCoop128x128     [TMA Cooperative]
    K5: gate_mix_quant_fast             [grid = 2*cm]        (B6 bit-exact MXFP8 + B7 se_gate)
```

### SM120 Engineering Notes
- **Wave-aligned Split-K**: `Splits = 16` (`M ≤ 8`, 136 CTAs), `32` (`M ∈ [9,16]`, 264 CTAs), `16` (`M ∈ [17,32]`, 272 CTAs = 1 wave instead of 528), `8` (`M ∈ [33,128]`), `4` (`M ∈ [129,256]`). Tuning `M ∈ [17,32]` from `SP=32` to `SP=16` cut `M=32` full latency from `10.85 -> 9.45 µs` and post-norm from `12.95 -> 8.41 µs`.
- **SM120 PDL `ptxas` `LDG.E.CONSTANT` Hoisting Fix**: On SM120, `const T* __restrict__` and `__ldg()` emit `LDG.E.CONSTANT` (`ld.global.nc`), which `ptxas` can legally hoist **above** `griddepcontrol.wait` (`ACQBULK`), causing a subtle non-deterministic race under CUDA Graph replay when reading buffers produced by the immediately preceding PDL kernel. Removing `__restrict__` / `__ldg` from PDL-dependent input buffers while retaining `const __restrict__` + `__ldg` for immutable weights eliminates all hoisting (verified via `cuobjdump --dump-sass`) with zero latency penalty.
- **L2-Resident M-Chunking (`kL2ChunkM = 1024`)**: Because CUTLASS packed scale factors use 128-row tiles, chunking `M > 1024` on 1024-row boundaries advances `x_sf` linearly by `m0 * (Hidden / 32)`, cutting `M=2048` latency from `149.8 -> 137.4 µs` and capping scratch VRAM at 1024 tokens.

---

## 5. Final Measured Results (All 81 Real Weights, RTX 5090)

### 5.1 Full End-to-End GR (`combine_norm` + GR + Bit-Exact Downstream `quant_xmix`)

Source: `build/qwen4-gr-check/final_full_v5.csv` (and `baseline_breakdown.csv` for initial WIP `full_mxfp6_wip`).

| M | Unfused Split (µs) | BF16 GR (µs) | Initial WIP (µs) | **Ours `auto` (µs)** | **vs BF16** | **vs Split** | **vs WIP** | `auto + se_gate` (µs) | `rel_l2(mix)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 27.76 | 12.54 | 12.44 | **6.62** | **1.89×** | **4.19×** | **1.88×** | 7.14 (+0.52) | `0.00e+0` |
| **2** | 29.02 | 12.65 | — | **6.63** | **1.91×** | **4.38×** | — | 7.15 (+0.52) | `4.83e-5` |
| **4** | 29.19 | 12.85 | 12.94 | **6.67** | **1.93×** | **4.38×** | **1.94×** | 7.20 (+0.53) | `2.09e-5` |
| **8** | 29.39 | 15.29 | 12.87 | **6.81** | **2.25×** | **4.32×** | **1.89×** | 7.38 (+0.57) | `4.66e-5` |
| **16** | 29.19 | 15.66 | 13.10 | **9.05** | **1.73×** | **3.22×** | **1.45×** | 9.62 (+0.57) | `0.00e+0` |
| **32** | 33.23 | 18.43 | 13.66 | **9.45** | **1.95×** | **3.52×** | **1.45×** | 10.00 (+0.55) | `6.21e-5` |
| **64** | 32.42 | 17.04 | 14.85 | **11.88** | **1.43×** | **2.73×** | **1.25×** | 12.53 (+0.65) | `9.53e-5` |
| **128** | 46.30 | 19.92 | *(N/A)* | **18.82** | **1.06×** | **2.46×** | — | 19.50 (+0.68) | `2.55e-5` |
| **256** | 51.98 | 29.10 | *(N/A)* | **28.21** | **1.03×** | **1.84×** | — | 28.64 (+0.43) | `6.66e-5` |
| **512** | 61.35 | 47.26 | *(N/A)* | **37.46** | **1.26×** | **1.64×** | — | 38.22 (+0.76) | `6.00e-5` |
| **1024** | 83.95 | 86.24 | *(N/A)* | **60.02** | **1.44×** | **1.40×** | — | 60.73 (+0.71) | `1.85e-4` |
| **2048** | 151.96 | 195.46 | *(N/A)* | **137.40** | **1.42×** | **1.11×** | — | 139.69 (+2.29) | `1.67e-4` |

### 5.2 Schedule Ablation (Full End-to-End, 81 Real Weights)

| M | `1launch` Coop (µs) | `3launch_nopdl` (µs) | `3launch` PDL (µs) | `hybrid` (µs) | `large` CUTLASS (µs) | Winning Regime |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 9.81 | 7.42 | **6.62** | — | — | `3launch` (PDL saves 0.80 µs; beats 1-launch by 3.19 µs) |
| 8 | 10.32 | 7.94 | **6.81** | — | — | `3launch` (PDL saves 1.13 µs; beats 1-launch by 3.51 µs) |
| 16 | — | 10.43 | **9.05** | — | — | `3launch` (PDL saves 1.38 µs) |
| 64 | — | 12.68 | **11.88** | 17.39 | 24.81 | `3launch` |
| 128 | — | 19.16 | **18.82** | 19.48 | 24.60 | `3launch` |
| 256 | — | 32.30 | 31.87 | **28.21** | 28.69 | `hybrid` |
| 512 | — | — | — | 51.31 | **37.46** | `large` |

### 5.3 Backward-Compatible Post-Norm `qwen4_gr_decode` (`M=1..64`)

Source: `build/qwen4-gr-check/final_postnorm_v5.csv` vs initial WIP (`build/qwen4-gr-check/final.csv`).

| M | Split (µs) | BF16 (µs) | Initial WIP (µs) | **Upgraded `auto` (µs)** | **vs BF16** | **vs WIP** |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 24.50 | 9.73 | 9.20 | **5.90** | **1.65×** | **1.56×** |
| **2** | 25.78 | 9.52 | 9.54 | **5.93** | **1.61×** | **1.61×** |
| **4** | 25.94 | 10.05 | 9.58 | **5.98** | **1.68×** | **1.60×** |
| **8** | 26.09 | 12.42 | 9.50 | **6.33** | **1.96×** | **1.50×** |
| **16** | 25.90 | 12.82 | 9.78 | **8.70** | **1.47×** | **1.12×** |
| **32** | 29.95 | 15.44 | 10.33 | **8.41** | **1.84×** | **1.23×** |
| **64** | 28.82 | 13.46 | 11.33 | **10.24** | **1.31×** | **1.11×** |

### 5.4 Full-Model Impact (81 GR Stations + 40 MoE `shared_expert_gate` Stations)

- **Decode `M=1`**: Full GR drops from `2.25 ms` (unfused MXFP6) / `1.02 ms` (BF16 GR) / `1.01 ms` (WIP) to **`0.536 ms`** across 81 stations (**-480 µs/step vs BF16 GR**, **-1.71 ms/step vs unfused MXFP6**). Fusing B7 `shared_expert_gate` across the 40 MoE layers saves another **~176 µs/step** (`40 × (4.93 - 0.52) µs`), for a combined **~656 µs/step** saving vs BF16 GR!
- **Decode `M=8`**: Full GR drops from `2.38 ms` (unfused) / `1.24 ms` (BF16 GR) to **`0.552 ms`** (**-687 µs/step vs BF16 GR**).
- **Prefill `M=1024`**: Full GR drops from `6.99 ms` (BF16 GR) / `6.80 ms` (unfused MXFP6) to **`4.86 ms`** (**-2.12 ms/forward vs BF16 GR**).
- **Prefill `M=2048`**: Full GR drops from `15.83 ms` (BF16 GR) to **`11.13 ms`** (**-4.70 ms/forward vs BF16 GR**).

---

## 6. Verification & Reproducibility

- **Unit & CUDA Graph tests**: `pytest -v tests/test_qwen4_gr.py` — **47/47 passed** covering `qwen4_gr_decode` (`M ∈ {1,3,16,33,64}`), `qwen4_gr_forward` (`M ∈ {1,7,16,33,64,128,256,512,1536}` with/without combine & `shared_expert_gate`), changing-input CUDA Graph replay, and bit-exact (`torch.equal`) downstream `x_mix_fp8` and CUTLASS packed `x_mix_sf` against `mxfp6.quantize_mxfp8(x_mix)`.
- **Reproduce benchmarks**:
  ```bash
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=python MXFP6_LIB_PATH=build/mxfp6/mxfp6_torch.so \
    python3 benchmarks/benchmark_qwen4_gr.py --full \
    --model /data1/models/Qwen4-35B-A3B-MXFP6 \
    --bf16-gr /data1/models/Qwen4-35B-A3B-MXFP6-BF16GR \
    --tokens 1 2 4 8 16 32 64 128 256 512 1024 2048
  ```
