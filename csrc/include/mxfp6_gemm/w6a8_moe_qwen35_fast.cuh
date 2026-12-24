#pragma once
// High-throughput SM120 M<=64 whole-layer MoE fast kernels for Qwen3.5-35B-A3B TP2
// (and compatible H=2048, I=256, E=256, topk=8 MoE layers).
//
// Optimized specifically for deployment L2 (cold expert weights, warm activations):
//   1. `router_quant_fast`: 1-wave 129-CTA non-cooperative BF16 router GEMV + MXFP8
//      quantization + last-CTA atomic top-8 softmax (eliminates 257-CTA cooperative
//      grid.sync(); uses streaming __ldcs on cold gate weights; works on ANY SM count).
//   2. `w1_splitk_silu_mxfp8_fast`: 2-stage pipelined TMA 16U6_ALIGN16B (EVICT_FIRST)
//      with BM=64 (32 gate + 32 up = 1 exact MXFP8 scale group, 38 KiB SMEM -> 2 CTAs/SM)
//      + SM120 Cluster DSMEM Split-K reduce (4-CTA cluster for B=1, 2-CTA for B=2,
//      no-split for B=4/8 -> ZERO grid.sync(), ZERO global w1_partial, 1-wave B=1..4!).
//   3. `w2_splitk_reduce_b1_fast` & `w2_reduce_tma_fast`: 9-warp TMA 16U6_ALIGN16B
//      (EVICT_FIRST) W2 + weighted top-8 + shared-expert reduction (2-CTA Cluster DSMEM
//      for B=1, 2-stage TMA overlap for B=2/4/8 -> ZERO grid.sync(), ZERO scalar FP6 loads!).
//   4. `grouped_w1_silu_mxfp8_fast`: 2-stage pipelined TMA 16U6_ALIGN16B + 2-stage cp.async
//      activation/scale prefetch with per-expert EVICT_FIRST (rows <= 8) for M=5..160
//      indirect & permuted schedules (38 KiB SMEM -> 2 CTAs/SM!).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/copy_sm75.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/grid_dependency_control.h"
#include "cutlass/cuda_host_adapter.hpp"
#include "mxfp6_gemm/w6a8_moe_qwen35_fast_launch.hpp"
#include "mxfp_common/launch_utils.cuh"
#include "mxfp_common/pdl.cuh"

namespace mxfp6_w6a8_qwen35_fast {

constexpr int kHidden = 2048;
constexpr int kInter = 256;
constexpr int kGateUp = 512;
constexpr int kRoutedExperts = 256;
constexpr int kTopK = 8;
constexpr int kMxGroup = 32;
constexpr uint8_t kUe8m0One = 0x7f;

// ============================================================================
// Common Device Helpers
// ============================================================================

template <uint16_t Bid>
__device__ __forceinline__ void mma_e3m2_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr uint16_t tid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e3m2.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(Bid), "h"(tid),
        "r"(sfb), "h"(Bid), "h"(tid));
#endif
}

__device__ __forceinline__ uint4 ldcs_u4(void const* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void copy4(uint8_t* dst, const uint8_t* src, bool valid) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
               "r"(addr), "l"(src), "r"(valid ? 4 : 0));
}

__device__ __forceinline__ void copy16(uint8_t* dst, const uint8_t* src, bool valid) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
               "r"(addr), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* bar, uint32_t bytes) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(bytes));
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, uint32_t phase) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT_%=;\n"
      "}\n" :: "r"(addr), "r"(phase));
}

__device__ __forceinline__ int64_t sf_index64(int64_t r, int g, int k) {
  return (r >> 7) * int64_t(k >> 7) * 512 + int64_t(g >> 2) * 512 +
         ((r & 31) << 4) + (((r & 127) >> 5) << 2) + (g & 3);
}

template <int BK, int Rows>
__device__ __forceinline__ int sm_index(int r, int c) {
  return (c / 128) * Rows * 128 + r * 128 + ((c % 128) ^ ((r % 8) * 16));
}

__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ uint16_t quantize_e4m3_pair(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void load_bf16x8(uint4 const& packed, float (&v)[8]) {
  auto const* p = reinterpret_cast<__nv_bfloat162 const*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    v[i * 2] = f.x;
    v[i * 2 + 1] = f.y;
  }
}

__device__ __forceinline__ float load_gate_val(void const* gate, int gate_type, int64_t idx) {
  if (gate_type == 1) {
    return static_cast<float const*>(gate)[idx];
  }
  if (gate_type == 2) {
    return __half2float(static_cast<__half const*>(gate)[idx]);
  }
  return __bfloat162float(static_cast<__nv_bfloat16 const*>(gate)[idx]);
}

// Per-(device, stream) zero-initialized atomic counter for router_quant_fast.
inline int32_t* get_router_counter(int device_index, cudaStream_t stream) {
  static std::mutex mu;
  static std::unordered_map<mxfp_common::StreamKey, at::Tensor, mxfp_common::StreamKeyHash> pool;
  mxfp_common::StreamKey key{device_index, reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lock(mu);
  auto& t = pool[key];
  if (!t.defined()) {
    t = at::zeros({1}, at::TensorOptions().device(at::kCUDA, device_index).dtype(at::kInt));
  }
  return t.data_ptr<int32_t>();
}

inline CUtensorMap make_fp6_tma_3d(void* ptr, int64_t rows, int k, int box_rows, int box_k) {
  return mxfp_common::make_tma_map_3d_fp6(
      ptr, rows, k, box_rows, box_k,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, "Qwen3.5 fast FP6 TMA");
}

// ============================================================================
// 1. Fast 1-Wave Non-Cooperative Router + MXFP8 Quantization (M=1,2,4,8,16)
// ============================================================================

// Each lane owns eight nonnegative, finite probabilities in expert-ID
// order. Signed integer max preserves their FP32 ordering and ranks the
// negative sentinel below zero, including when softmax underflows.
__device__ __forceinline__ void warp_select_top8(
    float (&probs)[8], int const (&ids)[8], int lane, bool renormalize,
    float* weights, int32_t* indices) {
  float selected[kTopK];
  float sum = 0.0f;
#pragma unroll
  for (int choice = 0; choice < kTopK; ++choice) {
    int best = __float_as_int(probs[0]);
#pragma unroll
    for (int i = 1; i < 8; ++i) best = max(best, __float_as_int(probs[i]));
    float const value = __int_as_float(__reduce_max_sync(0xffffffffu, best));
    // Prefer the smallest expert ID on ties, both within and across lanes.
    int id = kRoutedExperts;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
      if (probs[i] == value) id = ids[i];
    }
    id = __reduce_min_sync(0xffffffffu, id);
    if (lane == 0) indices[choice] = id;
    selected[choice] = value;
    sum += value;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (ids[i] == id) probs[i] = -1.0f;
    }
  }
  if (lane == 0) {
    float const inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int i = 0; i < kTopK; ++i) {
      weights[i] = renormalize ? selected[i] * inv : selected[i];
    }
  }
}

template <int Tokens, bool SeparateShared>
__global__ __launch_bounds__(256, 2)
void router_quant_fast_kernel(
    __nv_bfloat16 const* __restrict__ hidden,
    __nv_bfloat16 const* __restrict__ gate_weight,
    __nv_bfloat16 const* __restrict__ shared_gate_weight,
    uint8_t* __restrict__ quantized,
    uint8_t* __restrict__ logical_scales,
    __nv_bfloat16* __restrict__ routed_logits,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ shared_gate,
    int32_t* __restrict__ arrive_counter,
    bool renormalize) {
  static_assert(Tokens == 1 || Tokens == 2 || Tokens == 4 || Tokens == 8 || Tokens == 16);
  // Wait for any upstream PDL producer (e.g. fused AR+Norm writing hidden) before
  // reading any global input tensor.
  cutlass::arch::wait_on_dependent_grids();

  constexpr int kGridBlocks = 129;  // 128 blocks x 2 routed experts + 1 block for shared gate
  int const blk = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;

  __shared__ float warp_sums[2][Tokens][4];
  __shared__ int is_last_block;

  // CTAs 0..7 warp 0: quantize hidden -> MXFP8 + logical_scales (exact match to original)
  if (blk < 8 && warp == 0) {
    int const thread_in_group = lane & 3;
    int const group_in_warp = lane >> 2;
    int const group = blk * 8 + group_in_warp;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      int const value_offset = token * kHidden + group * 32 + thread_in_group * 8;
      uint4 const packed = *reinterpret_cast<uint4 const*>(hidden + value_offset);
      float values[8];
      load_bf16x8(packed, values);

      float absmax = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) absmax = fmaxf(absmax, fabsf(values[i]));
      absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 1, 4));
      absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 2, 4));

      float inv_scale = 1.0f;
      if (thread_in_group == 0) {
        float const raw_scale = fmaxf(absmax / 448.0f, 1.0e-30f);
        uint32_t scale_bits = (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u;
        inv_scale = 1.0f / __uint_as_float(scale_bits);
        logical_scales[token * 64 + group] = static_cast<uint8_t>(scale_bits >> 23);
      }
      inv_scale = __shfl_sync(0xffffffffu, inv_scale, 0, 4);

      uint16_t pairs[4];
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        pairs[i >> 1] = quantize_e4m3_pair(values[i] * inv_scale, values[i + 1] * inv_scale);
      }
      uint2 const out_val{
          static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16),
          static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16)};
      *reinterpret_cast<uint2*>(quantized + value_offset) = out_val;
    }
  }

  // Each CTA 0..127 processes 2 routed experts (4 warps = 128 threads each);
  // CTA 128 processes shared expert 256 using warps 0..3.
  int const sub = warp >> 2;        // 0 or 1
  int const sub_warp = warp & 3;    // 0..3
  int const sub_tid = tid & 127;    // 0..127
  bool const active_sub = (blk < 128) || (sub == 0);
  int const expert = (blk < 128) ? (blk * 2 + sub) : kRoutedExperts;

  if (active_sub) {
    float acc[Tokens]{};
    __nv_bfloat16 const* ew = (SeparateShared && expert == kRoutedExperts)
        ? shared_gate_weight
        : gate_weight + static_cast<int64_t>(expert) * kHidden;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int const col = it * 1024 + sub_tid * 8;
      uint4 const wp = ldcs_u4(ew + col);
      float wv[8];
      load_bf16x8(wp, wv);
#pragma unroll
      for (int t = 0; t < Tokens; ++t) {
        uint4 const hp = *reinterpret_cast<uint4 const*>(hidden + t * kHidden + col);
        float hv[8];
        load_bf16x8(hp, hv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[t] = fmaf(hv[i], wv[i], acc[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      float sum = acc[t];
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
      }
      if (lane == 0) {
        warp_sums[sub][t][sub_warp] = sum;
      }
    }
  }
  __syncthreads();

  if (sub_tid == 0 && active_sub) {
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      float sum = (warp_sums[sub][t][0] + warp_sums[sub][t][1]) +
                  (warp_sums[sub][t][2] + warp_sums[sub][t][3]);
      __nv_bfloat16 const logit = __float2bfloat16(sum);
      if (expert < kRoutedExperts) {
        routed_logits[t * kRoutedExperts + expert] = logit;
      } else {
        shared_gate[t] = logit;
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int arrived = atomicAdd(arrive_counter, 1);
    is_last_block = (arrived == kGridBlocks - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last_block) {
    return;
  }
  if (tid == 0) {
    *arrive_counter = 0;
  }

  // Last CTA runs top-8 softmax for all Tokens (up to 8 warps in parallel; 2 passes for Tokens==16)
  for (int token = warp; token < Tokens; token += 8) {
    float probabilities[8];
    int expert_ids[8];
#pragma unroll
    for (int load = 0; load < 4; ++load) {
      int const column = lane * 2 + load * 64;
      probabilities[load * 2] = __bfloat162float(routed_logits[token * kRoutedExperts + column]);
      probabilities[load * 2 + 1] = __bfloat162float(routed_logits[token * kRoutedExperts + column + 1]);
      expert_ids[load * 2] = column;
      expert_ids[load * 2 + 1] = column + 1;
    }

    float row_max = probabilities[0];
#pragma unroll
    for (int v = 1; v < 8; ++v) row_max = fmaxf(row_max, probabilities[v]);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, mask));
    }

    float row_sum = 0.0f;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      probabilities[v] = expf(probabilities[v] - row_max);
      row_sum += probabilities[v];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      row_sum += __shfl_xor_sync(0xffffffffu, row_sum, mask);
    }
    float const inv_sum = 1.0f / row_sum;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      probabilities[v] *= inv_sum;
      if (isnan(probabilities[v]) || isinf(probabilities[v])) probabilities[v] = 0.0f;
    }

    warp_select_top8(probabilities, expert_ids, lane, renormalize,
                     topk_weights + token * kTopK, topk_ids + token * kTopK);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    cutlass::arch::launch_dependent_grids();
  }
}

// ============================================================================
// 2. Fast 2-Stage TMA + Cluster DSMEM Split-K W1 + SiLU + MXFP8 (M=1,2,4,8)
//    BM=64 (32 gate + 32 up = 1 exact scale group), BN=8, BK=256, Stages=2
//    4 warps (128 threads), 38 KiB SMEM -> 2 CTAs/SM = 340 concurrent CTAs!
// ============================================================================

template <int Tokens, int Splits, bool IncludeShared, bool SeparateShared, int Inter = kInter>
__global__ __launch_bounds__(128, 2)
void w1_splitk_silu_tma_kernel(
    uint8_t const* activation,
    uint8_t const* logical_scales,
    uint8_t const* __restrict__ weight_scales,
    uint8_t const* __restrict__ shared_weight_scales,
    int32_t const* topk_ids,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ output_scales,
    const __grid_constant__ CUtensorMap mw,
    const __grid_constant__ CUtensorMap mw_shared) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  static_assert(Inter == 256 || Inter == 512);
  constexpr int kGateUpDim = 2 * Inter;
  constexpr int kBM = 64;       // 32 gate + 32 up
  constexpr int kPairs = 32;
  constexpr int kBN = 8;
  constexpr int kBK = 256;
  constexpr int kStages = 2;
  constexpr int kPairBlocks = Inter / kPairs;  // 8 or 16
  constexpr int kRoutesPerToken = IncludeShared ? 9 : 8;
  constexpr int kSplitK = kHidden / Splits;
  constexpr int kIters = kSplitK / kBK;
  constexpr int kStageA = kBM * kBK;           // 16384
  constexpr int kStageB = kBN * kBK;           // 2048
  constexpr int kStageSF = kBM * (kBK / 32);   // 512
  constexpr int kStageBytes = ((kStageA + kStageB + kStageSF) + 1023) / 1024 * 1024;  // 19456
  constexpr uint32_t kTxPerHalf = (kPairs * kBK * 3) / 4;  // 6144 bytes

  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const row_in_atom = lane >> 2;

  extern __shared__ __align__(1024) uint8_t storage[];
  __shared__ uint64_t barriers[kStages];
  __shared__ float smem_partial[kBM];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbarrier_init(&barriers[s], 1);
    cutlass::arch::fence_barrier_init();
  }
  // Zero activation SMEM rows 1..7 before PDL wait, overlapping with upstream producer.
  for (int s = 0; s < kStages; ++s) {
    uint8_t* sb = storage + s * kStageBytes + kStageA;
    for (int v = tid; v < kStageB / 16; v += 128) {
      *reinterpret_cast<uint4*>(sb + v * 16) = uint4{0, 0, 0, 0};
    }
  }
  __syncthreads();

  cutlass::arch::wait_on_dependent_grids();

  int const work = static_cast<int>(blockIdx.x);
  int const split = work % Splits;
  int const pair_group = (work / Splits) % kPairBlocks;
  int const route = work / (Splits * kPairBlocks);
  int const token = route / kRoutesPerToken;
  int const route_lane = route - token * kRoutesPerToken;
  bool const shared_route = IncludeShared && route_lane == 8;
  int expert = shared_route ? 256 : topk_ids[token * 8 + route_lane];
  constexpr int kNumExperts = (IncludeShared && !SeparateShared) ? 257 : 256;
  if (expert < 0 || expert >= kNumExperts) expert = 0;

  int const pair_block = pair_group * kPairs;
  uint8_t const* expert_sw = (SeparateShared && shared_route)
      ? shared_weight_scales
      : weight_scales + static_cast<int64_t>(expert) * kGateUpDim * 64;
  uint8_t const* source_act = activation + token * kHidden;
  uint8_t const* source_scales = logical_scales + token * 64;

  uint64_t const hint_w = (Tokens > 1 && shared_route)
      ? uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL)
      : uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST);
  int const k_begin = split * kSplitK;

  auto prefetch = [&](int s, int k_off) {
    uint8_t* sm = storage + s * kStageBytes;
    if (tid == 0) {
      mbarrier_expect_tx(&barriers[s], 2 * kTxPerHalf);
      int const k_slab = k_off / 128;
      if constexpr (SeparateShared) {
        if (shared_route) {
          cute::SM90_TMA_LOAD_3D::copy(&mw_shared, &barriers[s], hint_w, sm, 0, pair_block, k_slab);
          cute::SM90_TMA_LOAD_3D::copy(&mw_shared, &barriers[s], hint_w, sm + kPairs * kBK, 0, Inter + pair_block, k_slab);
        } else {
          int const base_r = expert * kGateUpDim + pair_block;
          cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm, 0, base_r, k_slab);
          cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm + kPairs * kBK, 0, base_r + Inter, k_slab);
        }
      } else {
        int const base_r = expert * kGateUpDim + pair_block;
        cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm, 0, base_r, k_slab);
        cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm + kPairs * kBK, 0, base_r + Inter, k_slab);
      }
    }
    // Load 256B activation row 0 into sm_index<256, 8>(0, col) (16 uint4 loads)
    if (tid < 16) {
      int const c = tid * 16;
      copy16(sm + kStageA + sm_index<kBK, kBN>(0, c), source_act + k_off + c, true);
    }
    // Load 64 rows x 2 slabs (4 bytes each = 128 copy4s -> 1 per thread!)
    {
      int const r = tid >> 1;      // 0..63
      int const slab = tid & 1;    // 0 or 1
      int const w_row = pair_block + (r < kPairs ? r : (Inter + r - kPairs));
      int const g = k_off / 32 + slab * 4;
      copy4(sm + kStageA + kStageB + r * 8 + slab * 4,
            expert_sw + sf_index64(w_row, g, kHidden), true);
    }
    asm volatile("cp.async.commit_group;");
  };

  // Prefetch stage 0
  prefetch(0, k_begin);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  // Each warp owns 16 weight rows: warps 0,1 = gate[0..31], warps 2,3 = up[0..31]
  int const wm = warp * 16;
  int const sf_r = wm + row_in_atom + (lane & 1) * 8;

#pragma unroll 1
  for (int it = 0; it < kIters; ++it) {
    int const cur = it & 1;
    uint32_t const phase = (it >> 1) & 1;
    if (it + 1 < kIters) {
      prefetch(cur ^ 1, k_begin + (it + 1) * kBK);
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    mbarrier_wait(&barriers[cur], phase);
    __syncthreads();

    uint8_t const* sm = storage + cur * kStageBytes;
    uint8_t const* sm_half = sm + (warp >> 1) * (kPairs * kBK);
    int const local_wm = (warp & 1) * 16;
    uint32_t const sfa0 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + sf_r * 8);
    uint32_t const sfa1 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + sf_r * 8 + 4);
    int const k_grp = (k_begin + it * kBK) / 32;
    uint32_t const sfb0 = *reinterpret_cast<uint32_t const*>(source_scales + k_grp);
    uint32_t const sfb1 = *reinterpret_cast<uint32_t const*>(source_scales + k_grp + 4);

    auto step = [&]<uint16_t Bid>(int kk, uint32_t sfa, uint32_t sfb) {
      uint32_t a0, a1, a2, a3, b0, b1;
      auto const* pa = reinterpret_cast<cute::uint128_t const*>(
          sm_half + sm_index<kBK, kPairs>(local_wm + (lane & 15), kk + ((lane >> 4) << 4)));
      cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*pa, a0, a1, a2, a3);
      auto const* pb = reinterpret_cast<cute::uint128_t const*>(
          sm + kStageA + sm_index<kBK, kBN>(lane & 7, kk + (((lane >> 3) & 1) << 4)));
      cute::SM75_U32x2_LDSM_N::copy(*pb, b0, b1);
      mma_e3m2_e4m3<Bid>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    };

    step.template operator()<0>(0, sfa0, sfb0);
    step.template operator()<1>(32, sfa0, sfb0);
    step.template operator()<2>(64, sfa0, sfb0);
    step.template operator()<3>(96, sfa0, sfb0);
    step.template operator()<0>(128, sfa1, sfb1);
    step.template operator()<1>(160, sfa1, sfb1);
    step.template operator()<2>(192, sfa1, sfb1);
    step.template operator()<3>(224, sfa1, sfb1);
    __syncthreads();
  }

  // Write local 64 FP32 accumulators (column 0 of m16n8) into smem_partial
  if ((lane & 3) == 0) {
    int const r0 = wm + row_in_atom;
    smem_partial[r0] = acc0;
    smem_partial[r0 + 8] = acc2;
  }

  float gate_val = 0.0f;
  float up_val = 0.0f;
  if constexpr (Splits > 1) {
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    if (split == 0 && tid < kPairs) {
      gate_val = smem_partial[tid];
      up_val = smem_partial[kPairs + tid];
#pragma unroll
      for (int r = 1; r < Splits; ++r) {
        float const* peer = cluster.map_shared_rank(smem_partial, r);
        gate_val += peer[tid];
        up_val += peer[kPairs + tid];
      }
    }
    cluster.sync();
    if (tid == 0) {
      cutlass::arch::launch_dependent_grids();
    }
    if (split != 0) {
      return;
    }
  } else {
    __syncthreads();
    if (tid == 0) {
      cutlass::arch::launch_dependent_grids();
    }
    if (tid < kPairs) {
      gate_val = smem_partial[tid];
      up_val = smem_partial[kPairs + tid];
    }
  }

  // Warp 0 (all 32 lanes = 1 exact MXFP8 scale group of 32 elements!)
  if (warp == 0) {
    float g = round_bf16(gate_val);
    float u = round_bf16(up_val);
    g = round_bf16(g / (1.0f + expf(-g)));
    float val = round_bf16(g * u);

    float absmax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, off));
    }
    float inv_scale = 1.0f;
    if (lane == 0) {
      float raw_scale = fmaxf(absmax / 448.0f, 1.0e-30f);
      uint32_t scale_bits = (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u;
      inv_scale = 1.0f / __uint_as_float(scale_bits);
      output_scales[route * (Inter / 32) + pair_group] = static_cast<uint8_t>(scale_bits >> 23);
    }
    inv_scale = __shfl_sync(0xffffffffu, inv_scale, 0);
    float q_val = val * inv_scale;
    float q_odd = __shfl_down_sync(0xffffffffu, q_val, 1);
    if ((lane & 1) == 0) {
      uint16_t pair = quantize_e4m3_pair(q_val, q_odd);
      *reinterpret_cast<uint16_t*>(output + static_cast<int64_t>(route) * Inter + pair_block + lane) = pair;
    }
  }
#else
  asm volatile("trap;");
#endif
}

// ============================================================================
// 3. Fast TMA W2 + Weighted Reduce (B=1 Cluster Split-K, B=2/4/8 2-Stage TMA)
//    9 warps (288 threads): 1 warp per route (8 routed + 1 shared), 16 output cols/CTA
// ============================================================================

template <bool SeparateShared, int Inter = kInter, int Splits = 2,
          bool IncludeShared = true, bool PrePdlWeightPrefetch = false>
__global__ __launch_bounds__((IncludeShared ? 9 : 8) * 32, 2)
void w2_splitk_reduce_b1_tma_kernel(
    uint8_t const* activation,
    uint8_t const* logical_scales,
    uint8_t const* __restrict__ weight_scales,
    uint8_t const* __restrict__ shared_weight_scales,
    int32_t const* topk_ids,
    float const* topk_weights,
    __nv_bfloat16 const* shared_gate,
    __nv_bfloat16* __restrict__ output,
    const __grid_constant__ CUtensorMap mw,
    const __grid_constant__ CUtensorMap mw_shared) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  static_assert(Inter == 256 || Inter == 512);
  static_assert(Splits == 2 || Splits == 4);
  constexpr int kRoutes = IncludeShared ? 9 : 8;
  constexpr int kTileM = 16;
  constexpr int kTileK = 128;
  constexpr int kSlabsPerSplit = (Inter / kTileK) / Splits;
  static_assert(kSlabsPerSplit * Splits * kTileK == Inter);
  constexpr uint32_t kTxPerWarp = (kTileM * kTileK * 3) / 4;  // 1536 bytes
  constexpr int kNumExperts = (IncludeShared && !SeparateShared) ? 257 : 256;

  int const work = static_cast<int>(blockIdx.x);
  int const split = work % Splits;
  int const output_tile = work / Splits;
  int const tile_m = output_tile * kTileM;
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  bool const shared_route = IncludeShared && (warp == kRoutes - 1);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA_base = smem;
  uint8_t* sB_base = smem + kRoutes * kTileM * kTileK;
  __shared__ uint64_t bar;
  __shared__ float partial[kRoutes][kTileM];

  if (tid == 0) {
    mbarrier_init(&bar, 1);
    cutlass::arch::fence_barrier_init();
  }
  for (int v = tid; v < (kRoutes * 8 * kTileK) / 16; v += kRoutes * 32) {
    *reinterpret_cast<uint4*>(sB_base + v * 16) = uint4{0, 0, 0, 0};
  }
  __syncthreads();

  if constexpr (!PrePdlWeightPrefetch) {
    // Wait for upstream PDL producer before reading ANY global memory (topk_ids, activation, scales).
    cutlass::arch::wait_on_dependent_grids();
  }

  int expert = (IncludeShared && shared_route) ? 256 : topk_ids[warp];
  if (expert < 0 || expert >= kNumExperts) expert = 0;

  constexpr uint64_t kHintW = uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST);
  uint8_t const* expert_sw = (SeparateShared && shared_route)
      ? shared_weight_scales
      : weight_scales + static_cast<int64_t>(expert) * kHidden * (Inter / 32);
  int const sf_row = (lane >> 2) + (lane & 1) * 8;

  auto issue_w_slab = [&](int k_slab) {
    if (tid == 0) {
      mbarrier_expect_tx(&bar, kRoutes * kTxPerWarp);
    }
    __syncthreads();
    if (lane == 0) {
      uint8_t* dst = sA_base + warp * (kTileM * kTileK);
      if constexpr (SeparateShared) {
        if (shared_route) {
          cute::SM90_TMA_LOAD_3D::copy(&mw_shared, &bar, kHintW, dst, 0, tile_m, k_slab);
        } else {
          cute::SM90_TMA_LOAD_3D::copy(&mw, &bar, kHintW, dst, 0, expert * kHidden + tile_m, k_slab);
        }
      } else {
        cute::SM90_TMA_LOAD_3D::copy(&mw, &bar, kHintW, dst, 0, expert * kHidden + tile_m, k_slab);
      }
    }
  };

  auto load_a_slab = [&](int k_slab) -> uint32_t {
    if (lane < 8) {
      int const c = lane * 16;
      *reinterpret_cast<uint4*>(sB_base + warp * (8 * kTileK) + sm_index<kTileK, 8>(0, c)) =
          *reinterpret_cast<uint4 const*>(activation + warp * Inter + k_slab * kTileK + c);
    }
    return *reinterpret_cast<uint32_t const*>(
        logical_scales + warp * (Inter / 32) + k_slab * 4);
  };

  int const k_slab0 = split * kSlabsPerSplit;
  issue_w_slab(k_slab0);
  uint32_t sfa = *reinterpret_cast<uint32_t const*>(
      expert_sw + sf_index64(tile_m + sf_row, k_slab0 * 4, Inter));

  if constexpr (PrePdlWeightPrefetch) {
    // Wait for W1's activation + logical_scales AFTER issuing cold W2 TMA loads.
    cutlass::arch::wait_on_dependent_grids();
  }

  uint32_t sfb = load_a_slab(k_slab0);
  uint8_t const* sA = sA_base + warp * (kTileM * kTileK);
  uint8_t const* sB = sB_base + warp * (8 * kTileK);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  auto run_slab = [&](uint32_t cur_sfa, uint32_t cur_sfb) {
    auto step = [&]<uint16_t Bid>(int kk) {
      uint32_t a0, a1, a2, a3, b0, b1;
      auto const* pa = reinterpret_cast<cute::uint128_t const*>(
          sA + sm_index<kTileK, kTileM>(lane & 15, kk + ((lane >> 4) << 4)));
      cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*pa, a0, a1, a2, a3);
      auto const* pb = reinterpret_cast<cute::uint128_t const*>(
          sB + sm_index<kTileK, 8>(lane & 7, kk + (((lane >> 3) & 1) << 4)));
      cute::SM75_U32x2_LDSM_N::copy(*pb, b0, b1);
      mma_e3m2_e4m3<Bid>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, cur_sfa, cur_sfb);
    };
    step.template operator()<0>(0);
    step.template operator()<1>(32);
    step.template operator()<2>(64);
    step.template operator()<3>(96);
  };

  mbarrier_wait(&bar, 0);
  __syncthreads();
  run_slab(sfa, sfb);

#pragma unroll
  for (int sl = 1; sl < kSlabsPerSplit; ++sl) {
    __syncthreads();
    int const k_slab = split * kSlabsPerSplit + sl;
    issue_w_slab(k_slab);
    sfa = *reinterpret_cast<uint32_t const*>(
        expert_sw + sf_index64(tile_m + sf_row, k_slab * 4, Inter));
    sfb = load_a_slab(k_slab);
    mbarrier_wait(&bar, sl & 1);
    __syncthreads();
    run_slab(sfa, sfb);
  }

  if ((lane & 3) == 0) {
    int const r0 = lane >> 2;
    partial[warp][r0] = acc0;
    partial[warp][r0 + 8] = acc2;
  }

  auto cluster = cooperative_groups::this_cluster();
  cluster.sync();

  if (split == 0 && warp == 0 && lane < kTileM) {
    float res = 0.0f;
    if constexpr (IncludeShared) {
      float sh_sum = partial[kRoutes - 1][lane];
#pragma unroll
      for (int s = 1; s < Splits; ++s) {
        auto const* peer = cluster.map_shared_rank(partial, s);
        sh_sum += peer[kRoutes - 1][lane];
      }
      float const sh_val = round_bf16(sh_sum);
      float const sh_scale = 1.0f / (1.0f + expf(-__bfloat162float(shared_gate[0])));
      res = sh_scale * sh_val;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float r_sum = partial[r][lane];
#pragma unroll
      for (int s = 1; s < Splits; ++s) {
        auto const* peer = cluster.map_shared_rank(partial, s);
        r_sum += peer[r][lane];
      }
      res += topk_weights[r] * round_bf16(r_sum);
    }
    output[tile_m + lane] = __float2bfloat16(res);
  }
  cluster.sync();
#else
  asm volatile("trap;");
#endif
}

template <class Id, class ElementD, bool UsePdl, bool SeparateShared>
__global__ __launch_bounds__(288, 2)
void w2_reduce_2stage_tma_kernel(
    uint8_t const* __restrict__ activation,
    uint8_t const* __restrict__ logical_scales,
    uint8_t const* __restrict__ weight_scales,
    uint8_t const* __restrict__ shared_weight_scales,
    Id const* __restrict__ topk_ids,
    float const* __restrict__ topk_weights,
    void const* __restrict__ shared_gate,
    ElementD* __restrict__ output,
    int gate_type,
    int gate_stride,
    int gate_column,
    int num_experts,
    int n_cols,
    const __grid_constant__ CUtensorMap mw,
    const __grid_constant__ CUtensorMap mw_shared) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr int kRoutes = 9;
  constexpr int kTileM = 16;
  constexpr int kTileK = 128;
  constexpr int kStageA = kRoutes * kTileM * kTileK;  // 18432 B
  constexpr int kStageB = kRoutes * 8 * kTileK;       // 9216 B
  constexpr uint32_t kTxPerWarp = (kTileM * kTileK * 3) / 4;  // 1536 B

  int const token = static_cast<int>(blockIdx.y);
  int const tile_m = static_cast<int>(blockIdx.x) * kTileM;
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const route = token * kRoutes + warp;
  bool const shared_route = (warp == kRoutes - 1);

  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sA1 = smem + kStageA;
  uint8_t* sB_base = smem + 2 * kStageA;
  __shared__ uint64_t bar[2];
  __shared__ float partial[kRoutes][kTileM];

  if (tid == 0) {
    mbarrier_init(&bar[0], 1);
    mbarrier_init(&bar[1], 1);
    cutlass::arch::fence_barrier_init();
  }
  for (int v = tid; v < kStageB / 16; v += 288) {
    *reinterpret_cast<uint4*>(sB_base + v * 16) = uint4{0, 0, 0, 0};
  }
  __syncthreads();

  // Wait for upstream PDL producer before reading ANY global memory (topk_ids, activation, scales).
  if constexpr (UsePdl) {
    cutlass::arch::wait_on_dependent_grids();
  }

  int expert = (shared_route && SeparateShared) ? 0 : (num_experts - 1);
  if (!shared_route) {
    expert = static_cast<int>(topk_ids[static_cast<int64_t>(token) * 8 + warp]);
  }
  bool const valid_expert = (SeparateShared && shared_route) ||
                            (expert >= 0 && expert < num_experts);
  if (!valid_expert) expert = 0;

  // Keep shared expert in L2 when reused across multiple tokens (gridDim.y > 1)!
  uint64_t const hint_w = (gridDim.y > 1 && shared_route)
      ? uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL)
      : uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST);
  if (tid == 0) {
    mbarrier_expect_tx(&bar[0], kRoutes * kTxPerWarp);
    mbarrier_expect_tx(&bar[1], kRoutes * kTxPerWarp);
  }
  __syncthreads();

  if (lane == 0) {
    uint8_t* d0 = sA0 + warp * (kTileM * kTileK);
    uint8_t* d1 = sA1 + warp * (kTileM * kTileK);
    if constexpr (SeparateShared) {
      if (shared_route) {
        cute::SM90_TMA_LOAD_3D::copy(&mw_shared, &bar[0], hint_w, d0, 0, tile_m, 0);
        cute::SM90_TMA_LOAD_3D::copy(&mw_shared, &bar[1], hint_w, d1, 0, tile_m, 1);
      } else {
        int const r = expert * n_cols + tile_m;
        cute::SM90_TMA_LOAD_3D::copy(&mw, &bar[0], hint_w, d0, 0, r, 0);
        cute::SM90_TMA_LOAD_3D::copy(&mw, &bar[1], hint_w, d1, 0, r, 1);
      }
    } else {
      int const r = expert * n_cols + tile_m;
      cute::SM90_TMA_LOAD_3D::copy(&mw, &bar[0], hint_w, d0, 0, r, 0);
      cute::SM90_TMA_LOAD_3D::copy(&mw, &bar[1], hint_w, d1, 0, r, 1);
    }
  }

  uint8_t const* expert_sw = (SeparateShared && shared_route)
      ? shared_weight_scales
      : weight_scales + static_cast<int64_t>(expert) * n_cols * 8;
  int const sf_row = (lane >> 2) + (lane & 1) * 8;
  uint32_t const sfa0 = *reinterpret_cast<uint32_t const*>(expert_sw + sf_index64(tile_m + sf_row, 0, kInter));
  uint32_t const sfa1 = *reinterpret_cast<uint32_t const*>(expert_sw + sf_index64(tile_m + sf_row, 4, kInter));

  // Load k_slab=0 activation row 0 into sB
  if (lane < 8) {
    int const c = lane * 16;
    *reinterpret_cast<uint4*>(sB_base + warp * (8 * kTileK) + sm_index<kTileK, 8>(0, c)) =
        *reinterpret_cast<uint4 const*>(activation + static_cast<int64_t>(route) * kInter + c);
  }
  uint32_t const sfb0 = *reinterpret_cast<uint32_t const*>(logical_scales + static_cast<int64_t>(route) * 8);
  uint32_t const sfb1 = *reinterpret_cast<uint32_t const*>(logical_scales + static_cast<int64_t>(route) * 8 + 4);

  mbarrier_wait(&bar[0], 0);
  __syncthreads();

  uint8_t const* sB = sB_base + warp * (8 * kTileK);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  auto run_slab = [&](uint8_t const* sA, uint32_t sfa, uint32_t sfb) {
    auto step = [&]<uint16_t Bid>(int kk) {
      uint32_t a0, a1, a2, a3, b0, b1;
      auto const* pa = reinterpret_cast<cute::uint128_t const*>(
          sA + sm_index<kTileK, kTileM>(lane & 15, kk + ((lane >> 4) << 4)));
      cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*pa, a0, a1, a2, a3);
      auto const* pb = reinterpret_cast<cute::uint128_t const*>(
          sB + sm_index<kTileK, 8>(lane & 7, kk + (((lane >> 3) & 1) << 4)));
      cute::SM75_U32x2_LDSM_N::copy(*pb, b0, b1);
      mma_e3m2_e4m3<Bid>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    };
    step.template operator()<0>(0);
    step.template operator()<1>(32);
    step.template operator()<2>(64);
    step.template operator()<3>(96);
  };

  run_slab(sA0 + warp * (kTileM * kTileK), sfa0, sfb0);
  __syncwarp();

  // Load k_slab=1 activation row 0 into sB (only touches this warp's own sB!)
  if (lane < 8) {
    int const c = lane * 16;
    *reinterpret_cast<uint4*>(sB_base + warp * (8 * kTileK) + sm_index<kTileK, 8>(0, c)) =
        *reinterpret_cast<uint4 const*>(activation + static_cast<int64_t>(route) * kInter + kTileK + c);
  }
  mbarrier_wait(&bar[1], 0);
  __syncwarp();

  run_slab(sA1 + warp * (kTileM * kTileK), sfa1, sfb1);

  float route_scale = 0.0f;
  if (lane == 0 && valid_expert) {
    if (!shared_route) {
      route_scale = topk_weights[static_cast<int64_t>(token) * 8 + warp];
    } else {
      float const gate = load_gate_val(shared_gate, gate_type, static_cast<int64_t>(token) * gate_stride + gate_column);
      route_scale = 1.0f / (1.0f + expf(-gate));
    }
  }
  route_scale = __shfl_sync(0xffffffffu, route_scale, 0);
  if ((lane & 3) == 0) {
    int const r0 = lane >> 2;
    partial[warp][r0] = route_scale * static_cast<float>(static_cast<ElementD>(acc0));
    partial[warp][r0 + 8] = route_scale * static_cast<float>(static_cast<ElementD>(acc2));
  }
  __syncthreads();

  if (warp == 0 && lane < kTileM) {
    float res = partial[kRoutes - 1][lane];
#pragma unroll
    for (int r = 0; r < kRoutes - 1; ++r) res += partial[r][lane];
    output[static_cast<int64_t>(token) * n_cols + tile_m + lane] = static_cast<ElementD>(res);
  }
#else
  asm volatile("trap;");
#endif
}

// ============================================================================
// 4. Fast 2-Stage Pipelined Grouped W1 + SiLU + MXFP8 (M=5..160)
//    BM=64 (32 gate + 32 up = 1 exact scale group), BN=8, BK=256, Stages=2
//    4 warps (128 threads), 38 KiB SMEM -> 2 CTAs/SM = 340 concurrent CTAs!
// ============================================================================

template <bool UsePdl, bool Indirect, bool Compact, bool SplitRows = false,
          bool OrderedM64 = false>
__global__ __launch_bounds__(128, 2)
void grouped_w1_silu_2stage_tma_kernel(
    uint8_t const* __restrict__ activation,
    uint8_t const* __restrict__ activation_scales,
    uint8_t const* __restrict__ weight_scales,
    int64_t const* __restrict__ expert_offsets,
    int64_t const* __restrict__ scale_offsets,
    int32_t const* __restrict__ source_tokens,
    int2 const* __restrict__ compact_tiles,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ output_scales,
    int num_experts,
    const __grid_constant__ CUtensorMap mw) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  if constexpr (UsePdl) {
    cutlass::arch::wait_on_dependent_grids();
  }
  constexpr int kBM = 64;     // 32 gate + 32 up
  constexpr int kPairs = 32;
  constexpr int kBN = 8;
  constexpr int kBK = 256;
  constexpr int kStages = 2;
  constexpr int kIters = kHidden / kBK;  // 8
  constexpr int kStageA = kBM * kBK;           // 16384
  constexpr int kStageB = kBN * kBK;           // 2048
  constexpr int kStageSF = (kBM + kBN) * 8;    // 576
  constexpr int kStageBytes = ((kStageA + kStageB + kStageSF) + 1023) / 1024 * 1024;  // 19456
  constexpr uint32_t kTxPerHalf = (kPairs * kBK * 3) / 4;  // 6144 bytes

  int const task = static_cast<int>(blockIdx.y);
  int expert = task;
  int first_row = 0;
  if constexpr (SplitRows) {
    // Find the owner of this routed row among 256 experts. Each warp
    // searches 32 groups of eight, then the eight offsets in its group.
    // Only the first row of each kBN tile issues work, so a hot expert
    // can occupy multiple CTAs without a separate tile-map launch.
    int const lane_id = threadIdx.x & 31;
    int const group = __popc(__ballot_sync(
        0xffffffffu, expert_offsets[(lane_id + 1) * 8] <= task));
    if (group == 32) {
      expert = num_experts;  // trailing padding
    } else {
      int const start = expert_offsets[group * 8 + min(lane_id, 8)];
      int const index = __popc(__ballot_sync(
          0xffffffffu, lane_id < 8 && start <= task)) - 1;
      if (index < 0) {
        expert = num_experts;
      } else {
        first_row = task - __shfl_sync(0xffffffffu, start, index);
        expert = first_row % kBN == 0 ? group * 8 + index : num_experts;
      }
    }
  } else if constexpr (Compact) {
    if (task >= compact_tiles[0].x) {
      if constexpr (UsePdl) {
        if (threadIdx.x == 0) cutlass::arch::launch_dependent_grids();
      }
      return;
    }
    int2 const tile = compact_tiles[1 + task];
    expert = tile.x;
    first_row = tile.y;
  }
  if (expert >= num_experts) {
    if constexpr (UsePdl) {
      if (threadIdx.x == 0) cutlass::arch::launch_dependent_grids();
    }
    return;
  }
  int64_t const row_start = expert_offsets[expert];
  int const rows = static_cast<int>(expert_offsets[expert + 1] - row_start);
  if (rows <= 0) {
    if constexpr (UsePdl) {
      if (threadIdx.x == 0) cutlass::arch::launch_dependent_grids();
    }
    return;
  }

  int const pair_group = static_cast<int>(blockIdx.x);
  int const pair_block = pair_group * kPairs;
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const row_in_atom = lane >> 2;
  int const wm = warp * 16;

  uint8_t const* expert_sw = weight_scales + static_cast<int64_t>(expert) * kGateUp * 64;
  int64_t const expert_scale_base = scale_offsets[expert];

  extern __shared__ __align__(1024) uint8_t storage[];
  __shared__ uint64_t barriers[kStages];
  __shared__ int32_t src_rows[kBN];
  __shared__ float epi_smem[kBN][kBM];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbarrier_init(&barriers[s], 1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  uint64_t const hint_w = (rows <= kBN)
      ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
      : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  int const row_limit = (Compact || SplitRows) ? min(rows, first_row + kBN) : rows;
  int global_stage = 0;
  uint32_t bar_phase = 0;

  for (int row_base = first_row; row_base < row_limit; row_base += kBN) {
    if (tid < kBN) {
      int const rr = row_base + tid;
      if (rr < rows) {
        src_rows[tid] = Indirect ? source_tokens[row_start + rr] : static_cast<int32_t>(row_start + rr);
      } else {
        src_rows[tid] = 0;
      }
    }
    __syncthreads();

    auto prefetch = [&](int s, int k_off) {
      uint8_t* sm = storage + s * kStageBytes;
      if (tid == 0) {
        mbarrier_expect_tx(&barriers[s], 2 * kTxPerHalf);
        int const k_slab = k_off / 128;
        int const base_r = expert * kGateUp + pair_block;
        cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm, 0, base_r, k_slab);
        cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm + kPairs * kBK, 0, base_r + kInter, k_slab);
      }
      {
        int const lr = tid >> 4;
        int const c = (tid & 15) * 16;
        bool const valid = (row_base + lr) < rows;
        int const act_r = src_rows[lr];
        copy16(sm + kStageA + sm_index<kBK, kBN>(lr, c),
               activation + static_cast<int64_t>(act_r) * kHidden + k_off + c, valid);
      }
      {
        int const r = tid >> 1;
        int const slab = tid & 1;
        int const w_row = pair_block + (r < kPairs ? r : (kInter + r - kPairs));
        int const g = k_off / 32 + slab * 4;
        copy4(sm + kStageA + kStageB + r * 8 + slab * 4,
              expert_sw + sf_index64(w_row, g, kHidden), true);
      }
      if (tid < 16) {
        int const lr = tid >> 1;
        int const slab = tid & 1;
        bool const valid = (row_base + lr) < rows;
        int64_t const sr = Indirect ? static_cast<int64_t>(src_rows[lr])
                                    : (expert_scale_base + row_base + lr);
        int const g = k_off / 32 + slab * 4;
        copy4(sm + kStageA + kStageB + kBM * 8 + lr * 8 + slab * 4,
              activation_scales + (valid ? sf_index64(sr, g, kHidden) : 0), valid);
      }
      asm volatile("cp.async.commit_group;");
    };

    prefetch(global_stage, 0);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    // Qwen4 M64 grouped W1 uses BK=512 with four K warps. Each warp
    // accumulates the same 128-wide slice across all four K tiles.
    float parts[4][4] = {};
    int const sf_a_r = wm + row_in_atom + (lane & 1) * 8;
    int const sf_b_r = row_in_atom;
    int const local_wm = (warp & 1) * 16;
    int const half_off = (warp >> 1) * (kPairs * kBK);

#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
      int const cur = global_stage;
      uint32_t const phase = bar_phase;
      if (it + 1 < kIters) {
        prefetch(cur ^ 1, (it + 1) * kBK);
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
      mbarrier_wait(&barriers[cur], phase);
      __syncthreads();

      uint8_t const* sm = storage + cur * kStageBytes;
      uint8_t const* sm_half = sm + half_off;
      uint32_t const sfa0 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + sf_a_r * 8);
      uint32_t const sfa1 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + sf_a_r * 8 + 4);
      uint32_t const sfb0 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + kBM * 8 + sf_b_r * 8);
      uint32_t const sfb1 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + kBM * 8 + sf_b_r * 8 + 4);

      auto step = [&]<uint16_t Bid, int Half>(int kk, uint32_t sfa, uint32_t sfb) {
        uint32_t a0, a1, a2, a3, b0, b1;
        auto const* pa = reinterpret_cast<cute::uint128_t const*>(
            sm_half + sm_index<kBK, kPairs>(local_wm + (lane & 15), kk + ((lane >> 4) << 4)));
        cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*pa, a0, a1, a2, a3);
        auto const* pb = reinterpret_cast<cute::uint128_t const*>(
            sm + kStageA + sm_index<kBK, kBN>(lane & 7, kk + (((lane >> 3) & 1) << 4)));
        cute::SM75_U32x2_LDSM_N::copy(*pb, b0, b1);
        if constexpr (OrderedM64) {
          auto issue = [&](float* v) {
            mma_e3m2_e4m3<Bid>(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
          };
          if ((it & 1) == 0) {
            issue(parts[Half]);
          } else {
            issue(parts[2 + Half]);
          }
        } else {
          mma_e3m2_e4m3<Bid>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      };

      step.template operator()<0, 0>(0, sfa0, sfb0);
      step.template operator()<1, 0>(32, sfa0, sfb0);
      step.template operator()<2, 0>(64, sfa0, sfb0);
      step.template operator()<3, 0>(96, sfa0, sfb0);
      step.template operator()<0, 1>(128, sfa1, sfb1);
      step.template operator()<1, 1>(160, sfa1, sfb1);
      step.template operator()<2, 1>(192, sfa1, sfb1);
      step.template operator()<3, 1>(224, sfa1, sfb1);

      if (++global_stage == kStages) {
        global_stage = 0;
        bar_phase ^= 1;
      }
      __syncthreads();
    }

    {
      if constexpr (OrderedM64) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc0 = __fadd_rn(acc0, parts[k][0]);
          acc1 = __fadd_rn(acc1, parts[k][1]);
          acc2 = __fadd_rn(acc2, parts[k][2]);
          acc3 = __fadd_rn(acc3, parts[k][3]);
        }
      }
      int const m0 = wm + row_in_atom;
      int const m1 = m0 + 8;
      int const n0 = (lane & 3) * 2;
      epi_smem[n0][m0] = acc0;
      epi_smem[n0 + 1][m0] = acc1;
      epi_smem[n0][m1] = acc2;
      epi_smem[n0 + 1][m1] = acc3;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      int const lr = warp + pass * 4;
      int const out_r = row_base + lr;
      if (out_r < rows) {
        float g = round_bf16(epi_smem[lr][lane]);
        float u = round_bf16(epi_smem[lr][kPairs + lane]);
        g = round_bf16(g / (1.0f + expf(-g)));
        float val = round_bf16(g * u);

        float absmax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, off));
        }
        float inv_scale = 1.0f;
        if (lane == 0) {
          float raw_scale = fmaxf(absmax / 448.0f, 1.0e-30f);
          uint32_t scale_bits = (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u;
          inv_scale = 1.0f / __uint_as_float(scale_bits);
          output_scales[sf_index64(expert_scale_base + out_r, pair_group, kInter)] =
              static_cast<uint8_t>(scale_bits >> 23);
        }
        inv_scale = __shfl_sync(0xffffffffu, inv_scale, 0);
        float q_val = val * inv_scale;
        float q_odd = __shfl_down_sync(0xffffffffu, q_val, 1);
        if ((lane & 1) == 0) {
          uint16_t pair = quantize_e4m3_pair(q_val, q_odd);
          *reinterpret_cast<uint16_t*>(
              output + (row_start + out_r) * kInter + pair_block + lane) = pair;
        }
      }
    }
    if (row_base + kBN < row_limit) {
      __syncthreads();
    }
  }

  if constexpr (UsePdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
#else
  asm volatile("trap;");
#endif
}

// ============================================================================
// 5. Step 3: Non-Coop Quant + 1-CTA LPT Planner + Compact LPT Dynamic-NB W1
// ============================================================================

struct CompactTileWorkspace {
  at::Tensor tile_count;
  at::Tensor tile_map;
};

inline std::pair<int32_t*, CompactTileEntry*> get_compact_tile_workspace(
    int device_index, cudaStream_t stream, int64_t max_tiles) {
  static std::mutex mu;
  static std::unordered_map<mxfp_common::StreamKey, CompactTileWorkspace, mxfp_common::StreamKeyHash> pool;
  mxfp_common::StreamKey key{device_index, reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lock(mu);
  auto& ws = pool[key];
  auto opts = at::TensorOptions().device(at::kCUDA, device_index);
  if (!ws.tile_count.defined()) {
    ws.tile_count = at::empty({1}, opts.dtype(at::kInt));
  }
  int64_t const needed_bytes = max_tiles * static_cast<int64_t>(sizeof(CompactTileEntry));
  if (!ws.tile_map.defined() || ws.tile_map.numel() < needed_bytes) {
    int64_t const alloc_bytes = std::max<int64_t>(needed_bytes, 4096 * sizeof(CompactTileEntry));
    ws.tile_map = at::empty({alloc_bytes}, opts.dtype(at::kByte));
  }
  return {
      ws.tile_count.data_ptr<int32_t>(),
      reinterpret_cast<CompactTileEntry*>(ws.tile_map.data_ptr<uint8_t>())};
}

template <bool UsePdl>
__global__ __launch_bounds__(256, 2)
void quant_mxfp8_fast_kernel(
    __nv_bfloat16 const* hidden,
    uint8_t* __restrict__ quantized,
    uint8_t* __restrict__ logical_scales,
    uint8_t* __restrict__ dense_scales) {
  if constexpr (UsePdl) {
    cutlass::arch::wait_on_dependent_grids();
  }
  int const token = static_cast<int>(blockIdx.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const thread_in_group = tid & 3;
  int const group = tid >> 2;
  int const value_offset = token * kHidden + group * kMxGroup + thread_in_group * 8;

  uint4 const packed = *reinterpret_cast<uint4 const*>(hidden + value_offset);
  float values[8];
  load_bf16x8(packed, values);

  float absmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) absmax = fmaxf(absmax, fabsf(values[i]));
  absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 1, 4));
  absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 2, 4));

  float inv_scale = 1.0f;
  if (thread_in_group == 0) {
    float const raw_scale = fmaxf(absmax / 448.0f, 1.0e-30f);
    uint32_t scale_bits = (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u;
    uint8_t const scale_code = static_cast<uint8_t>(scale_bits >> 23);
    inv_scale = 1.0f / __uint_as_float(scale_bits);
    logical_scales[token * 64 + group] = scale_code;
    if (dense_scales != nullptr) {
      dense_scales[sf_index64(token, group, kHidden)] = scale_code;
    }
  }
  inv_scale = __shfl_sync(0xffffffffu, inv_scale, 0, 4);

  uint16_t pairs[4];
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    pairs[i >> 1] = quantize_e4m3_pair(values[i] * inv_scale, values[i + 1] * inv_scale);
  }
  uint2 const out_val{
      static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16),
      static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16)};
  *reinterpret_cast<uint2*>(quantized + value_offset) = out_val;

  if constexpr (UsePdl) {
    __syncthreads();
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
}

template <bool UsePdl>
__global__ __launch_bounds__(256, 2)
void quant_topk_noncoop_kernel(
    __nv_bfloat16 const* hidden,
    __nv_bfloat16 const* routed_logits,
    uint8_t* __restrict__ quantized,
    uint8_t* __restrict__ logical_scales,
    uint8_t* __restrict__ dense_scales,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ shared_gate_out,
    __nv_bfloat16 const* shared_gate_weight,
    int tokens,
    int logits_stride,
    bool renormalize) {
  if constexpr (UsePdl) {
    cutlass::arch::wait_on_dependent_grids();
  }
  int const token = static_cast<int>(blockIdx.x);
  if (token >= tokens) return;
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const thread_in_group = tid & 3;
  int const group = tid >> 2;
  int const value_offset = token * kHidden + group * kMxGroup + thread_in_group * 8;

  __shared__ float warp_sg[8];

  uint4 const packed = *reinterpret_cast<uint4 const*>(hidden + value_offset);
  float values[8];
  load_bf16x8(packed, values);

  if (shared_gate_weight != nullptr && shared_gate_out != nullptr) {
    uint4 const g_packed = *reinterpret_cast<uint4 const*>(shared_gate_weight + tid * 8);
    float g_vals[8];
    load_bf16x8(g_packed, g_vals);
    float sg_part = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sg_part = fmaf(values[i], g_vals[i], sg_part);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sg_part += __shfl_xor_sync(0xffffffffu, sg_part, mask);
    }
    if (lane == 0) warp_sg[warp] = sg_part;
    __syncthreads();
  }

  float absmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) absmax = fmaxf(absmax, fabsf(values[i]));
  absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 1, 4));
  absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, 2, 4));

  float inv_scale = 1.0f;
  if (thread_in_group == 0) {
    float const raw_scale = fmaxf(absmax / 448.0f, 1.0e-30f);
    uint32_t scale_bits = (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u;
    uint8_t const scale_code = static_cast<uint8_t>(scale_bits >> 23);
    inv_scale = 1.0f / __uint_as_float(scale_bits);
    logical_scales[token * 64 + group] = scale_code;
    if (dense_scales != nullptr) {
      dense_scales[sf_index64(token, group, kHidden)] = scale_code;
    }
  }
  inv_scale = __shfl_sync(0xffffffffu, inv_scale, 0, 4);

  uint16_t pairs[4];
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    pairs[i >> 1] = quantize_e4m3_pair(values[i] * inv_scale, values[i + 1] * inv_scale);
  }
  uint2 const out_val{
      static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16),
      static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16)};
  *reinterpret_cast<uint2*>(quantized + value_offset) = out_val;

  if (warp == 0) {
    if (shared_gate_weight != nullptr && shared_gate_out != nullptr && lane == 0) {
      float total_sg = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) total_sg += warp_sg[w];
      shared_gate_out[token] = __float2bfloat16(total_sg);
    } else if (shared_gate_out != nullptr && logits_stride >= 257 && lane == 0) {
      shared_gate_out[token] = routed_logits[token * logits_stride + kRoutedExperts];
    }
    float probs[8];
    int eids[8];
#pragma unroll
    for (int load = 0; load < 4; ++load) {
      int const column = lane * 2 + load * 64;
      probs[load * 2] = __bfloat162float(routed_logits[token * logits_stride + column]);
      probs[load * 2 + 1] = __bfloat162float(routed_logits[token * logits_stride + column + 1]);
      eids[load * 2] = column;
      eids[load * 2 + 1] = column + 1;
    }
    float row_max = probs[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) row_max = fmaxf(row_max, probs[i]);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, mask));
    }
    float row_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      probs[i] = expf(probs[i] - row_max);
      row_sum += probs[i];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      row_sum += __shfl_xor_sync(0xffffffffu, row_sum, mask);
    }
    float const inv_sum = 1.0f / row_sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      probs[i] *= inv_sum;
      if (isnan(probs[i]) || isinf(probs[i])) probs[i] = 0.0f;
    }
    warp_select_top8(probs, eids, lane, renormalize,
                     topk_weights + token * kTopK, topk_ids + token * kTopK);
  }

  if constexpr (UsePdl) {
    __syncthreads();
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
}

template <int TileRow, bool IncludeShared = false>
__device__ __forceinline__ void emit_lpt_tiles_3bucket(
    int32_t tid,
    int32_t cnt,
    int32_t row_start,
    int32_t sh_row_start,
    int32_t sh_cnt,
    int32_t* __restrict__ tile_count_out,
    CompactTileEntry* __restrict__ tile_map,
    int32_t (&wp0)[8],
    int32_t (&wp1)[8],
    int32_t (&wp2)[8]) {
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int32_t const full = cnt / TileRow;
  int32_t const rem = cnt - full * TileRow;
  int32_t const med = (rem > 8) ? 1 : 0;
  int32_t const cold = (rem > 0 && rem <= 8) ? 1 : 0;

  int32_t p0 = full;
  int32_t p1 = med;
  int32_t p2 = cold;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int32_t a0 = __shfl_up_sync(0xffffffffu, p0, off);
    int32_t a1 = __shfl_up_sync(0xffffffffu, p1, off);
    int32_t a2 = __shfl_up_sync(0xffffffffu, p2, off);
    if (lane >= off) {
      p0 += a0;
      p1 += a1;
      p2 += a2;
    }
  }
  if (lane == 31) {
    wp0[warp] = p0;
    wp1[warp] = p1;
    wp2[warp] = p2;
  }
  __syncthreads();

  if (warp == 0) {
    int32_t v0 = lane < 8 ? wp0[lane] : 0;
    int32_t v1 = lane < 8 ? wp1[lane] : 0;
    int32_t v2 = lane < 8 ? wp2[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      int32_t a0 = __shfl_up_sync(0xffffffffu, v0, off);
      int32_t a1 = __shfl_up_sync(0xffffffffu, v1, off);
      int32_t a2 = __shfl_up_sync(0xffffffffu, v2, off);
      if (lane >= off) {
        v0 += a0;
        v1 += a1;
        v2 += a2;
      }
    }
    if (lane < 8) {
      wp0[lane] = v0;
      wp1[lane] = v1;
      wp2[lane] = v2;
    }
  }
  __syncthreads();

  int32_t const sh_full = IncludeShared ? (sh_cnt / TileRow) : 0;
  int32_t const sh_rem = IncludeShared ? (sh_cnt - sh_full * TileRow) : 0;
  int32_t const sh_med = (sh_rem > 8) ? 1 : 0;
  int32_t const sh_cold = (sh_rem > 0 && sh_rem <= 8) ? 1 : 0;

  int32_t const prior0 = warp == 0 ? 0 : wp0[warp - 1];
  int32_t const prior1 = warp == 0 ? 0 : wp1[warp - 1];
  int32_t const prior2 = warp == 0 ? 0 : wp2[warp - 1];
  int32_t const total0 = wp0[7];
  int32_t const total1 = wp1[7];
  int32_t const total2 = wp2[7];
  int32_t const b1_base = sh_full + total0;
  int32_t const b2_base = b1_base + sh_med + total1;
  int32_t const off0 = sh_full + prior0 + p0 - full;
  int32_t const off1 = b1_base + sh_med + prior1 + p1 - med;
  int32_t const off2 = b2_base + sh_cold + prior2 + p2 - cold;

  if constexpr (IncludeShared) {
    if (tid == 0) {
      for (int32_t t = 0; t < sh_full; ++t) {
        tile_map[t] = CompactTileEntry{kRoutedExperts, sh_row_start, sh_cnt, t * TileRow};
      }
      if (sh_med) {
        tile_map[b1_base] = CompactTileEntry{kRoutedExperts, sh_row_start, sh_cnt, sh_full * TileRow};
      }
      if (sh_cold) {
        tile_map[b2_base] = CompactTileEntry{kRoutedExperts, sh_row_start, sh_cnt, sh_full * TileRow};
      }
    }
  }
  for (int32_t t = 0; t < full; ++t) {
    tile_map[off0 + t] = CompactTileEntry{tid, row_start, cnt, t * TileRow};
  }
  if (med) {
    tile_map[off1] = CompactTileEntry{tid, row_start, cnt, full * TileRow};
  }
  if (cold) {
    tile_map[off2] = CompactTileEntry{tid, row_start, cnt, full * TileRow};
  }
  if (tid == 0) {
    *tile_count_out = b2_base + sh_cold + total2;
  }
}

template <int TileRow, bool EmitTiles, bool WaitPdlBeforeHistogram,
          bool EmitSourceTokens, bool UsePdl, bool IncludeShared = false>
__global__ __launch_bounds__(256, 1)
void plan_lpt_routes_kernel(
    int32_t const* topk_ids,
    int tokens,
    int64_t* expert_offsets,
    int64_t* scale_offsets,
    int32_t* inverse_permutation,
    int32_t* source_tokens,
    int32_t* tile_count_out,
    CompactTileEntry* tile_map) {
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const routes = tokens * kTopK;
  if (routes > 1024) return;

  __shared__ int32_t hist[kRoutedExperts];
  __shared__ int32_t in_exp_idx[1024];
  __shared__ int32_t row_off_smem[kRoutedExperts];
  __shared__ int64_t warp_rp[8];
  __shared__ int64_t warp_sp[8];
  __shared__ int32_t wp0[8];
  __shared__ int32_t wp1[8];
  __shared__ int32_t wp2[8];

  hist[tid] = 0;
  __syncthreads();

  if constexpr (UsePdl && WaitPdlBeforeHistogram) {
    cutlass::arch::wait_on_dependent_grids();
  }

  for (int r = tid; r < routes; r += 256) {
    int32_t const e = topk_ids[r];
    in_exp_idx[r] = (e >= 0 && e < kRoutedExperts) ? atomicAdd(&hist[e], 1) : 0;
  }
  __syncthreads();

  int32_t const cnt = hist[tid];
  int64_t const rows = static_cast<int64_t>(cnt);
  int64_t const padded = (rows + 127) & ~int64_t(127);
  int64_t r_pre = rows;
  int64_t s_pre = padded;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int64_t const ra = __shfl_up_sync(0xffffffffu, r_pre, off);
    int64_t const sa = __shfl_up_sync(0xffffffffu, s_pre, off);
    if (lane >= off) {
      r_pre += ra;
      s_pre += sa;
    }
  }
  if (lane == 31) {
    warp_rp[warp] = r_pre;
    warp_sp[warp] = s_pre;
  }
  __syncthreads();

  if (warp == 0) {
    int64_t wr = lane < 8 ? warp_rp[lane] : 0;
    int64_t ws = lane < 8 ? warp_sp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      int64_t const ra = __shfl_up_sync(0xffffffffu, wr, off);
      int64_t const sa = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= off) {
        wr += ra;
        ws += sa;
      }
    }
    if (lane < 8) {
      warp_rp[lane] = wr;
      warp_sp[lane] = ws;
    }
  }
  __syncthreads();

  int64_t const prior_r = warp == 0 ? 0 : warp_rp[warp - 1];
  int64_t const prior_s = warp == 0 ? 0 : warp_sp[warp - 1];
  int64_t const row_off = prior_r + r_pre - rows;
  int64_t const scale_off = prior_s + s_pre - padded;
  expert_offsets[tid] = row_off;
  scale_offsets[tid] = scale_off;
  row_off_smem[tid] = static_cast<int32_t>(row_off);
  if (tid == kRoutedExperts - 1) {
    int64_t const total_routed_r = prior_r + r_pre;
    int64_t const total_routed_s = prior_s + s_pre;
    expert_offsets[kRoutedExperts] = total_routed_r;
    scale_offsets[kRoutedExperts] = total_routed_s;
    if constexpr (IncludeShared) {
      int64_t const sh_padded = (static_cast<int64_t>(tokens) + 127) & ~int64_t(127);
      expert_offsets[kRoutedExperts + 1] = total_routed_r + tokens;
      scale_offsets[kRoutedExperts + 1] = total_routed_s + sh_padded;
    }
  }
  __syncthreads();

  for (int r = tid; r < routes; r += 256) {
    int32_t const e = topk_ids[r];
    if (e >= 0 && e < kRoutedExperts) {
      int32_t const dst = row_off_smem[e] + in_exp_idx[r];
      inverse_permutation[r] = dst;
      if constexpr (EmitSourceTokens) {
        source_tokens[dst] = r >> 3;
      }
    } else {
      inverse_permutation[r] = 0;
    }
  }
  if constexpr (EmitSourceTokens && IncludeShared) {
    for (int t = tid; t < tokens; t += 256) {
      source_tokens[routes + t] = t;
    }
  }

  if constexpr (EmitTiles) {
    emit_lpt_tiles_3bucket<TileRow, IncludeShared>(
        tid, cnt, row_off_smem[tid], routes, tokens,
        tile_count_out, tile_map, wp0, wp1, wp2);
  }

  __syncthreads();
  if constexpr (UsePdl) {
    if constexpr (!WaitPdlBeforeHistogram) {
      cutlass::arch::wait_on_dependent_grids();
    }
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
}

template <int TileRow, bool UsePdl>
__global__ __launch_bounds__(256, 1)
void prepare_lpt_tiles_kernel(
    int64_t const* expert_offsets,
    int32_t* tile_count_out,
    CompactTileEntry* tile_map) {
  if constexpr (UsePdl) {
    cutlass::arch::wait_on_dependent_grids();
  }
  int const tid = static_cast<int>(threadIdx.x);
  __shared__ int32_t wp0[8];
  __shared__ int32_t wp1[8];
  __shared__ int32_t wp2[8];

  int64_t const rs = expert_offsets[tid];
  int64_t const re = expert_offsets[tid + 1];
  emit_lpt_tiles_3bucket<TileRow, false>(
      tid, static_cast<int32_t>(re - rs), static_cast<int32_t>(rs), 0, 0,
      tile_count_out, tile_map, wp0, wp1, wp2);
  __syncthreads();
  if constexpr (UsePdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
}

template <int Inter, int MaxBN, bool UsePdl, bool Indirect, bool UseLogicalScales>
__global__ __launch_bounds__(128, 2)
void grouped_w1_silu_compact_tma_kernel(
    uint8_t const* activation,
    uint8_t const* activation_scales,
    uint8_t const* __restrict__ weight_scales,
    int64_t const* scale_offsets,
    int32_t const* source_tokens,
    int32_t const* tile_count_ptr,
    CompactTileEntry const* tile_map,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ output_scales,
    const __grid_constant__ CUtensorMap mw) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  static_assert(Inter == 256 || Inter == 512);
  static_assert(MaxBN == 16);
  constexpr int kGateUpDim = 2 * Inter;
  constexpr int kPairBlocks = Inter / 32;  // 8 or 16
  constexpr int kBM = 64;
  constexpr int kPairs = 32;
  constexpr int kBK = 256;
  constexpr int kStages = 2;
  constexpr int kIters = kHidden / kBK;  // 8
  constexpr int kStageA = kBM * kBK;           // 16384
  constexpr int kStageB = MaxBN * kBK;         // 4096
  constexpr int kStageSF = (kBM + MaxBN) * 8;  // 640
  constexpr int kStageBytes = ((kStageA + kStageB + kStageSF) + 1023) / 1024 * 1024;  // 21504
  constexpr uint32_t kTxPerHalf = (kPairs * kBK * 3) / 4;  // 6144 B

  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const row_in_atom = lane >> 2;
  int const wm = warp * 16;

  extern __shared__ __align__(1024) uint8_t storage[];
  float (*epi_smem)[kBM] = reinterpret_cast<float (*)[kBM]>(storage + kStages * kStageBytes);
  __shared__ uint64_t barriers[kStages];
  __shared__ int32_t src_rows[MaxBN];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) mbarrier_init(&barriers[s], 1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  if constexpr (UsePdl) {
    cutlass::arch::wait_on_dependent_grids();
  }

  int const n_tiles = tile_count_ptr[0];
  int const total_work = n_tiles * kPairBlocks;
  int const cta_id = static_cast<int>(blockIdx.x);
  int const grid_x = static_cast<int>(gridDim.x);
  if (cta_id >= total_work) {
    if constexpr (UsePdl) {
      if (tid == 0) cutlass::arch::launch_dependent_grids();
    }
    return;
  }

  int global_stage = 0;
  uint32_t bar_phase = 0;
  int const sf_a_r = wm + row_in_atom + (lane & 1) * 8;
  int const sf_b_r = row_in_atom;
  int const local_wm = (warp & 1) * 16;
  int const half_off = (warp >> 1) * (kPairs * kBK);

  for (int work = cta_id; work < total_work; work += grid_x) {
    int const row_tile_idx = work / kPairBlocks;
    int const pair_group = work - row_tile_idx * kPairBlocks;
    int const pair_block = pair_group * kPairs;

    CompactTileEntry const tile = tile_map[row_tile_idx];
    int const expert = tile.expert;
    int64_t const row_start = tile.row_start;
    int const rows = tile.rows;
    int const row_base = tile.row_base;
    int const tile_rows = min(MaxBN, rows - row_base);
    bool const is_nb2 = (tile_rows > 8);

    uint8_t const* expert_sw = weight_scales + static_cast<int64_t>(expert) * kGateUpDim * 64;
    int64_t const expert_scale_base = scale_offsets[expert];
    uint64_t const hint_w = (rows <= MaxBN)
        ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
        : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    if (tid < MaxBN) {
      if (tid < tile_rows) {
        int const rr = row_base + tid;
        src_rows[tid] = Indirect ? source_tokens[row_start + rr] : static_cast<int32_t>(row_start + rr);
      } else {
        src_rows[tid] = 0;
      }
    }
    __syncthreads();

    auto prefetch = [&](int s, int k_off) {
      uint8_t* sm = storage + s * kStageBytes;
      if (tid == 0) {
        mbarrier_expect_tx(&barriers[s], 2 * kTxPerHalf);
        int const k_slab = k_off / 128;
        int const base_r = expert * kGateUpDim + pair_block;
        cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm, 0, base_r, k_slab);
        cute::SM90_TMA_LOAD_3D::copy(&mw, &barriers[s], hint_w, sm + kPairs * kBK, 0, base_r + Inter, k_slab);
      }
      {
        int const lr0 = tid >> 4;
        int const c = (tid & 15) * 16;
        copy16(sm + kStageA + sm_index<kBK, MaxBN>(lr0, c),
               activation + static_cast<int64_t>(src_rows[lr0]) * kHidden + k_off + c,
               lr0 < tile_rows);
        if (is_nb2) {
          int const lr1 = lr0 + 8;
          copy16(sm + kStageA + sm_index<kBK, MaxBN>(lr1, c),
                 activation + static_cast<int64_t>(src_rows[lr1]) * kHidden + k_off + c,
                 lr1 < tile_rows);
        }
      }
      {
        int const r = tid >> 1;
        int const slab = tid & 1;
        int const w_row = pair_block + (r < kPairs ? r : (Inter + r - kPairs));
        int const g = (k_off >> 5) + slab * 4;
        copy4(sm + kStageA + kStageB + r * 8 + slab * 4,
              expert_sw + sf_index64(w_row, g, kHidden), true);
      }
      int const n_sf_copies = is_nb2 ? 32 : 16;
      if (tid < n_sf_copies) {
        int const lr = tid >> 1;
        int const slab = tid & 1;
        bool const valid = lr < tile_rows;
        int const g = (k_off >> 5) + slab * 4;
        uint8_t const* src_sf = activation_scales;
        if (valid) {
          if constexpr (Indirect && UseLogicalScales) {
            src_sf = activation_scales + static_cast<int64_t>(src_rows[lr]) * 64 + g;
          } else {
            int64_t const sr = Indirect ? static_cast<int64_t>(src_rows[lr])
                                        : (expert_scale_base + row_base + lr);
            src_sf = activation_scales + sf_index64(sr, g, kHidden);
          }
        }
        copy4(sm + kStageA + kStageB + kBM * 8 + lr * 8 + slab * 4, src_sf, valid);
      }
      asm volatile("cp.async.commit_group;");
    };

    prefetch(global_stage, 0);

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
      int const cur = global_stage;
      uint32_t const phase = bar_phase;
      if (it + 1 < kIters) {
        prefetch(cur ^ 1, (it + 1) * kBK);
        asm volatile("cp.async.wait_group 1;");
      } else {
        asm volatile("cp.async.wait_group 0;");
      }
      mbarrier_wait(&barriers[cur], phase);
      __syncthreads();

      uint8_t const* sm = storage + cur * kStageBytes;
      uint8_t const* sm_half = sm + half_off;
      uint32_t const sfa0 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + sf_a_r * 8);
      uint32_t const sfa1 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + sf_a_r * 8 + 4);
      uint32_t const sfb0_0 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + kBM * 8 + sf_b_r * 8);
      uint32_t const sfb1_0 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + kBM * 8 + sf_b_r * 8 + 4);
      uint32_t sfb0_1 = 0, sfb1_1 = 0;
      if (is_nb2) {
        sfb0_1 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + kBM * 8 + (sf_b_r + 8) * 8);
        sfb1_1 = *reinterpret_cast<uint32_t const*>(sm + kStageA + kStageB + kBM * 8 + (sf_b_r + 8) * 8 + 4);
      }

      auto step = [&]<uint16_t Bid>(int kk, uint32_t sfa, uint32_t sfb0, uint32_t sfb1) {
        uint32_t a0, a1, a2, a3, b0, b1;
        auto const* pa = reinterpret_cast<cute::uint128_t const*>(
            sm_half + sm_index<kBK, kPairs>(local_wm + (lane & 15), kk + ((lane >> 4) << 4)));
        cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*pa, a0, a1, a2, a3);
        auto const* pb0 = reinterpret_cast<cute::uint128_t const*>(
            sm + kStageA + sm_index<kBK, MaxBN>(lane & 7, kk + (((lane >> 3) & 1) << 4)));
        cute::SM75_U32x2_LDSM_N::copy(*pb0, b0, b1);
        mma_e3m2_e4m3<Bid>(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        if (is_nb2) {
          auto const* pb1 = reinterpret_cast<cute::uint128_t const*>(
              sm + kStageA + sm_index<kBK, MaxBN>(8 + (lane & 7), kk + (((lane >> 3) & 1) << 4)));
          cute::SM75_U32x2_LDSM_N::copy(*pb1, b0, b1);
          mma_e3m2_e4m3<Bid>(acc1_0, acc1_1, acc1_2, acc1_3, a0, a1, a2, a3, b0, b1, sfa, sfb1);
        }
      };

      step.template operator()<0>(0, sfa0, sfb0_0, sfb0_1);
      step.template operator()<1>(32, sfa0, sfb0_0, sfb0_1);
      step.template operator()<2>(64, sfa0, sfb0_0, sfb0_1);
      step.template operator()<3>(96, sfa0, sfb0_0, sfb0_1);
      step.template operator()<0>(128, sfa1, sfb1_0, sfb1_1);
      step.template operator()<1>(160, sfa1, sfb1_0, sfb1_1);
      step.template operator()<2>(192, sfa1, sfb1_0, sfb1_1);
      step.template operator()<3>(224, sfa1, sfb1_0, sfb1_1);

      if (++global_stage == kStages) {
        global_stage = 0;
        bar_phase ^= 1;
      }
      __syncthreads();
    }

    {
      int const m0 = wm + row_in_atom;
      int const m1 = m0 + 8;
      int const n0 = (lane & 3) * 2;
      epi_smem[n0][m0] = acc0_0;
      epi_smem[n0 + 1][m0] = acc0_1;
      epi_smem[n0][m1] = acc0_2;
      epi_smem[n0 + 1][m1] = acc0_3;
      if (is_nb2) {
        epi_smem[8 + n0][m0] = acc1_0;
        epi_smem[8 + n0 + 1][m0] = acc1_1;
        epi_smem[8 + n0][m1] = acc1_2;
        epi_smem[8 + n0 + 1][m1] = acc1_3;
      }
    }
    __syncthreads();

    bool const is_last_tile = (work + grid_x >= total_work);
    if constexpr (UsePdl) {
      if (is_last_tile && tid == 0) {
        cutlass::arch::launch_dependent_grids();
      }
    }

    int const passes = is_nb2 ? 4 : 2;
    for (int pass = 0; pass < passes; ++pass) {
      int const lr = warp + pass * 4;
      int const out_r = row_base + lr;
      if (out_r < rows) {
        float g = round_bf16(epi_smem[lr][lane]);
        float u = round_bf16(epi_smem[lr][kPairs + lane]);
        g = round_bf16(g / (1.0f + expf(-g)));
        float val = round_bf16(g * u);

        float absmax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          absmax = fmaxf(absmax, __shfl_xor_sync(0xffffffffu, absmax, off));
        }
        float inv_scale = 1.0f;
        if (lane == 0) {
          float const raw_scale = fmaxf(absmax / 448.0f, 1.0e-30f);
          uint32_t const scale_bits = (__float_as_uint(raw_scale) + 0x007fffffu) & 0x7f800000u;
          inv_scale = 1.0f / __uint_as_float(scale_bits);
          output_scales[sf_index64(expert_scale_base + out_r, pair_group, Inter)] =
              static_cast<uint8_t>(scale_bits >> 23);
        }
        inv_scale = __shfl_sync(0xffffffffu, inv_scale, 0);
        float const q_val = val * inv_scale;
        float const q_odd = __shfl_down_sync(0xffffffffu, q_val, 1);
        if ((lane & 1) == 0) {
          uint16_t const pair = quantize_e4m3_pair(q_val, q_odd);
          *reinterpret_cast<uint16_t*>(
              output + (row_start + out_r) * Inter + pair_block + lane) = pair;
        }
      }
    }
    if (!is_last_tile) {
      __syncthreads();
    }
  }
#else
  asm volatile("trap;");
#endif
}

}  // namespace mxfp6_w6a8_qwen35_fast
