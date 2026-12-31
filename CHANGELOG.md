# Changelog

## Unreleased

### Added

- Added [`set_qwen35_tp2_compat`](docs/qwen35-moe.md#qwen35-35b-a3b-tp2-compatibility) to preserve v5 accumulation order for Qwen3.5-35B-A3B TP2 workers using the v6 W6A8 ABI. The policy is disabled by default.

- Added `qwen4_m64_grouped_gemm_out` for Qwen4-35B-A3B TP2 at 64 physical rows. It fuses W1, SiLU and MXFP8 quantization while preserving the four-way FP32 accumulation order of grouped W1. Existing Qwen3.5 entry points keep their original dispatch.

### Fixed

- Include the W6A8 MoE dispatch table in source distributions and wheels so the policy header can be regenerated during a source build.

### Removed

- Removed W6A6 GEMM, including `torch.ops.mxfp6.gemm`, `mxfp6.gemm_packed`,
  and `mxfp6.gemm_from_codes`. Use FP16, BF16, or MXFP8 activations with
  `mxfp6.gemm` for packed MXFP6 weights.

## 0.3.2 - 2026-11-19

### Added

- Added `qwen35_compact_gemm_out` for the Qwen3.5-35B-A3B TP2 routed
  experts at 97–160 token rows. It uses the generic router's FP32 softmax
  reduction order, schedules W1 by nonempty eight-row tiles, and writes the
  grouped W2 result into the existing Qwen3.5 workspace.

## 0.3.1 - 2026-11-16

### Changed

- refreshed vLLM 0.33 serving performance data, figures, and reproduction
  documentation for the native integration; the arithmetic and native
  libraries are unchanged from 0.3.0.

## 0.3.0 - 2026-11-12

### Added

- package build-local `build_info.json` with the actual Torch/CUDA/CXX ABI,
  Python, compiler/CMake configuration and SHA-256 of both dispatcher DSOs;
- added four MXFP8 tile configurations and interval scheduling for compact
  Qwen3.5-0.8B projections, with checkpoint-weight paired comparisons against
  independently autotuned FlashInfer CUTLASS and b12x; see
  `docs/mxfp8.md`;
- added opt-in dual MXFP8 activation quantization and GEMM for every M=1–128
  at N18432/N12288, K2560, with tail masking and independent FP32
  accumulators and BF16 residual/output rounding; see `docs/mxfp8-dual.md`;
- added opt-in native MXFP8 PDL operators `quantize_mxfp8_pdl`,
  `gemm_pdl` and `gemm_from_float_pdl`, covering default decode and prefill
  dispatch, including vector-store/TMA eightwarp and a dependency wait before
  scale-padding stores into allocations reused from Stream-K workspace;
- added `silu_and_mul_mxfp8` and `gemm_from_swiglu`, preserving the source
  dtype's SiLU/product rounding and signed-zero boundary;
- added `gemm_w6a8_pdl` and the exact SM120 TP2 GDN producer
  `gated_norm_mxfp8` / `gemm_from_gdn`, preserving the vLLM 0.29 norm
  reduction layout and BF16 boundary;
- added an explicit opt-in TP2 attention sigmoid-gate producer; it is not
  selected by the current Mach integration;
- added independent padding/quantization oracles and changing-input graph
  replay coverage for the producer operations;
- added model-scoped community conversion instructions for the validated
  Qwen3.5-27B and Qwen3.5-35B-A3B MXFP6 checkpoints;
- added a CPU-only checkpoint validator for the Quark configuration, complete
  tensor name/dtype/shape contract, packed weight/scale pairing, safetensors
  payload integrity and optional SHA-256 manifests.

### Changed

- initialize allocating packed-quantizer scale padding inside the producer,
  with disjoint ownership of logical scale bytes and padding;
- reject incompatible packaged Torch/CUDA/CXX ABI identities or mismatched
  DSO hashes before loading; explicit library overrides and manual builds
  without packaged metadata retain their existing loading behavior;
- retain source builds against the active Torch runtime without adding Torch
  to isolated build requirements; the producer APIs above require this source
  version rather than the original 0.2.1 wheel.

### Build qualification

- built and checked a Linux CPython 3.12 wheel with Torch 2.14.0+cu130,
  CUDA 13.0 / NVCC 13.0.88 and CXX11 ABI enabled; both packaged DSO hashes
  match their build identities and contain SM120 device code.

## 0.2.1 - 2026-08-24

### Added

- added a fixed-concurrency TP2 serving sweep for Qwen3.8-27B across FP8,
  MXFP6 and standard NVFP4 W4A4, including two service lifecycles per format;
- added machine-readable concurrency evidence and an absolute-throughput curve.

### Changed

- replaced the Qwen3.5-35B-A3B combined-weight B4 W1 global split-K reduction
  with a two-block cluster-local reduction; the measured internal integration
  combines it with the existing packed W2 path;
- updated the c4 full-service and production-layer artifacts. The new path is
  bitwise identical to the previous MXFP6 Champion at the tested operator
  boundary and improves c4 output throughput by 4.41% over that Champion.

### Documentation

- expanded the Qwen3.8-27B report with 256-record BF16-fidelity results,
  c1-c32 throughput, checkpoint size, model load and KV-cache capacity;
- reframed MXFP6 as a measured quality-throughput-memory operating point rather
  than a universal replacement for FP8 or NVFP4;
- identified the public BF16 and official FP8 baselines and tightened the
  reproducibility and claim boundaries.

## 0.2.0 - 2026-08-22

### Added

- added a version-locked vLLM v0.25.1 reproducer for Qwen3.5-27B Dense and
  Qwen3.5-35B-A3B routed MoE, including public conversion, loading and serving
  checks;
- added systematic Dense, MoE layer and TP2 full-service benchmark artifacts,
  plus a reproducible concurrency-sweep plot;
- added an occupancy-aware cooperative W1 schedule for Qwen3.5 MoE batches 4-8
  on lower-SM-count SM120 devices.

### Changed

- extended exact Dense dispatch for the measured M24 Qwen3.5 shapes;
- reorganized runtime, checkpoint, integration and benchmark documentation
  around the two validated Qwen3.5 execution paths;
- made the public reproducer build its runtime and converter from their pinned
  source revisions.

### Fixed

- replaced profiler-backed autotune timing with CUDA Graph-safe event timing;
- fixed the large-token split-K MoE path covered by the 5,000-token regression;
- tightened packaging and Docker provenance so source artifacts are built from
  the checked-out revision.

### Compatibility boundary

- native kernels remain specific to SM120 and are built against the active
  PyTorch CUDA ABI;
- the vLLM integration is a model-scoped, version-locked reproducer, not an
  upstream vLLM backend or a stable cross-version checkpoint ABI.

### Documentation

- organized Qwen3.5-27B and Qwen3.5-35B-A3B performance evidence into matching
  layer-level and end-to-end serving sections;
- added reviewed TP2 serving manifests for both models and clarified the
  boundary between measured internal integration and supported public runtime
  integration;
- documented the publication rules for environment-bound integration snapshots.

## 0.1.1 - 2026-08-12

First GitHub release, covering both dense and Qwen3.5 MoE execution on SM120.

### Added

- native W6A8 dense GEMM with packed E3M2 weights and dynamic E4M3 activations;
- deterministic small-shape dispatch, deployment-safe autotune cache policy
  and persistent Stream-K workspace planning;
- allocation-free Qwen3.5-35B-A3B MoE layer schedules for TP2 CUDA Graph use;
- reviewed dense and MoE benchmark manifests;
- explicit compatibility, checkpoint-format and vLLM/SGLang integration
  documentation;
- source metadata checks and third-party notices.

### Compatibility boundary

- exact SM120 only;
- source build against the active PyTorch CUDA ABI;
- no stable serialized checkpoint format or runtime loader yet;
- no supported vLLM or SGLang serving integration in this release.
