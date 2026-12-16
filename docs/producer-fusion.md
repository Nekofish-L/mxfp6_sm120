# Activation producer contracts

These explicit APIs prepare the packed activation layout consumed by native W6A8 GEMM. Model-level eligibility, serving gains and runtime configuration belong to [Mach's producer integration guide](https://github.com/troycheng/vllm-mach/blob/main/docs/dense-producer-fusion.md). Operator rounding and graph contracts remain defined here.

## SwiGLU

`gemm_from_swiglu` consumes contiguous `[M,2K]` gate/up activations, rounds
SiLU and the product to the source dtype, produces the existing packed
MXFP8 layout, and calls the existing PDL-enabled W6A8 dispatch. The producer
initializes all padding scales on every invocation. It preserves the
separate vLLM activation's `up + positive-zero` signed-zero boundary.
The standalone `silu_and_mul_mxfp8` API exposes the same producer.

No weight format, collective, residual operation, or output precision changes.
Workspace planning and warmup use the existing down-projection `[M,K]`
contract. The new entry uses installed dispatch overrides; it does not run
a separate autotuner during graph capture.

Validation covers FP16/BF16, M1/2/4/8/16/24/32, poisoned scales and changing-input graph replay. Mach's seven TP2 down-shape comparisons match separate vLLM activation, FP8 codes/scales and final BF16 GEMM output exactly. Use the PDL-enabled fused entry for integration; a separate ordinary GEMM call has a different launch dependency contract.

## GDN norm

`gemm_from_gdn` fuses gated RMSNorm/MXFP8 preparation for BF16 `[M,24,128]` at M1/2/4/8/16/24/32 using the pinned vLLM 0.29 norm reduction layout. Workspace planning follows the resulting projection shape; warm the configured call before capture. The explicit entry is model scoped; it does not imply eligibility for every GDN implementation.

## Attention sigmoid gate

`mxfp6.attention.sigmoid_gate_mxfp8(x, gate)` returns uint8 FP8 codes and
packed UE8M0 scales for native SM120 TP2 attention output projection.
Supported inputs are contiguous BF16 `[M,3072]`, with
`M ∈ {1,2,4,8,16,24,32}`. The BF16 gate may have a larger row stride.
The result feeds the existing `gemm_w6a8_pdl` entry point, without another
activation quantizer or a collective.

The producer preserves eager PyTorch's FP32 exp/division, sigmoid→BF16,
product→BF16, and block32 MXFP8 quantization boundaries. It initializes all
unused packed-scale rows to 127 within the producer. `rounded_out` is an
optional diagnostic buffer; production does not materialize the product.
It does not modify QKV, QK norm, RoPE, attention or KV-cache management.

`tests/test_attention_gate_quant.py` checks every finite BF16 gate value and every finite BF16 attention
value (including subnormals) against five gate values,
14 contiguous/strided cases with 120 changing-input poisoned graph replays,
and seven projection shapes with 120 changing-input PDL graph replays.
Rounded BF16 values and quantization codes/scales must be bitwise equal;
the independent FP64 analytic gate check uses rtol 0.008 and atol 1e-34
(the absolute allowance covers FP32 sigmoid underflow on saturated inputs).
Projection outputs must exactly match the public float-input GEMM route.

This is an opt-in producer. Model-level acceptance belongs to the Mach
TP2 optimization measurements, with default BF16 activations/head and
FP32 recurrent state held fixed.

## Packed-scale initialization

The allocating packed quantizer initializes only padding in the quantization
kernel; the owning quantization subgroup writes each logical scale. These
sets are disjoint and cover the complete physical scale allocation. No barrier,
workspace reset, quantization arithmetic or packed layout is changed. Both
FP6/FP8 allocation paths retain initialized UE8M0 padding bytes (127).
The dual/out quantizers keep their existing initialization contracts.

Validation on RTX 5090: 120 FP16/BF16 × row/K cases with an independent
FP64/frexp exponent and scale-layout oracle; changing-input captured replay
poisons output/scales before every replay. The original library passes the same
oracle. FP6 codec, scales, dynamic quantization, float GEMM and nondefault-stream
checks pass. The existing stress harness passes 28 boundary row sizes,
10,000 randomized launches and 1,000 dual-stream launches, with zero fallback
launches and reset barriers. The rebuilt wheel contains the tested shared library.

[Raw preparation timings](tp2-scale-initialization.json) record the component measurement. Full-model experiment contracts and fidelity checks remain in [Mach's development results](https://github.com/troycheng/vllm-mach/blob/7e841db8dc07b1d8329d10ef14ea0cbe45a3f074/docs/tp2-optimization-results.md); component timings are not HTTP service gains.

## Qwen4-35B-A3B gated residual (`qwen4_gr_decode` & `qwen4_gr_forward`)

Two explicit SM120 APIs cover Qwen4-35B-A3B-MXFP6 Gated Residual (4 streams × 2048 channels, `K=8192`, `r=256`). See [qwen4-gr-fusion-analysis.md](qwen4-gr-fusion-analysis.md) for the full B0–B7 fusion boundary analysis, Nsight Compute breakdown, and 81-station RTX 5090 benchmarks.

`pack_qwen4_gr_weight` reorders checkpoint MXFP6 weights and logical UE8M0 scales once at load time (preserving packed 6-bit storage size). For `up` (`[8192, 256]`), it automatically interleaves the four streams `[4, 2048] -> [2048, 4]` so `up` warps reduce the 4 gated streams in registers without materializing `g [M, 8192]`.

```python
from mxfp6 import pack_qwen4_gr_weight, qwen4_gr_decode, qwen4_gr_forward

down = pack_qwen4_gr_weight(down_weight, down_weight_scale)
up = pack_qwen4_gr_weight(up_weight, up_weight_scale)

# Post-norm decode (M=1..64, backward-compatible):
mixed, injection = qwen4_gr_decode(xn, down, up, injection_weight)

# Full upstream + internal + downstream fused GR (all M=1..2048+):
res_out, mixed, x_fp8, x_sf, injection, se_gate = qwen4_gr_forward(
    residual, norm_weight, down, up,
    prev_block_output=prev_y, prev_injection=prev_inj,
    injection_weight=injection_weight,
    down_cutlass=(down_weight, down_weight_scale_packed),
    up_cutlass=(up_weight, up_weight_scale_packed),
    shared_expert_gate_weight=se_gate_weight,
    emit_mxfp8=True, schedule="auto",
)
```

`qwen4_gr_forward` supports all token counts `M >= 1` via three PDL-overlapped auto-dispatch regimes:

1. **Decode (`M <= 128`, 3-Launch PDL)**: fused `combine_norm + quant_xn` -> L1-direct Split-K W6A8 `down` + parallel Tensor Core `m16n8k16` BF16 `inject` + last-CTA atomic `SiLU(z/4) + quant_h` -> stream-interleaved `up + gate_mix` + bit-exact downstream MXFP8 (`x_fp8`, CUTLASS packed `x_sf`) + optional fused `shared_expert_gate [1, 2048]`.
2. **Mid-batch (`129 <= M <= 256`, 4-Launch Hybrid PDL)**: custom Split-K `down + inject` emitting CUTLASS-packed `h_sf` -> CUTLASS TMA Cooperative `up` -> vectorized `gate_mix + MXFP8 + se_gate`.
3. **Prefill (`M > 256`, 5-Launch CUTLASS TMA + Fused Glue PDL)**: L2-resident 1024-token chunking (`kL2ChunkM=1024`, aligned to 128-row scale tiles) combining zero-spill 4-CTA/tok `combine_norm_quant_inject` -> CUTLASS Stream-K Split-K `down` -> `silu_quant_h_and_inj` -> CUTLASS TMA Cooperative `up` -> `gate_mix + MXFP8 + se_gate`.

For prefill injection, the four CTA partials are reduced in a fixed order by
`silu_quant_h_and_inj`. This avoids schedule-dependent FP32 atomic addition;
the result can differ from older builds that used atomic addition.

All outputs (`x_fp8`, `x_sf`) match `mxfp6.quantize_mxfp8(mixed)` bit-exactly (`torch.equal`), including initialized UE8M0 padding bytes (127), and support changing-input CUDA Graph replay via self-resetting atomic counters and Stream-K barrier reinitialization.

`benchmarks/benchmark_qwen4_gr.py` benchmarks all 81 real GR weight stations from `--model` vs `--bf16-gr` in both post-norm mode and full end-to-end mode (`--full`).

### TP2 prefill reduction in Qwen4 GR

On two peer-accessible SM120 GPUs with at least 96 SMs each, the optional
`tp2_workspace` argument to `qwen4_gr_forward` fuses addition of the two
ranks' BF16 block outputs with the large schedule's first combine, norm,
quantization and injection kernel. It accepts 1024 or 2048 rows, the previous
injection, the next injection weight and both CUTLASS layouts. All other
forward arguments and the six outputs retain their usual meaning.

Supply three contiguous tensors on each rank. The first owns two banks of
1024 × 2048 BF16 values. The second maps the peer's mailbox into the local
device address space. The third contains 96 local int32 generation counters.
Zero each rank's mailbox and counters, synchronize both ranks, and retain
the tensors and peer mappings through graph replay. Use one compute stream
per rank and issue identical calls in identical order on both ranks.
Only the local partial block output is reduced. Combined residuals, normalized
activations, MXFP8 packing and the four injection logits remain local.
