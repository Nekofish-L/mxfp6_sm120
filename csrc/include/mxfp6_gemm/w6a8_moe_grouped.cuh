#pragma once
// Unified SM120 Grouped W6A8 MoE GEMM family (`w6a8_moe_grouped`).
// Computes D[r, n] = A8[r, k] @ W6[e, n, k]^T for each expert e and
// r in [expert_offsets[e], expert_offsets[e + 1]).
//
// Key design principles for SM120 deployment L2 (cold weights, warm activations):
//   - Single static 3D TMA map for ALL experts' W6 weights ([E*N, K], 16U6_ALIGN16B,
//     SWIZZLE_128B) and single static 3D TMA map for A8 activations ([M_total, K],
//     UINT8, SWIZZLE_128B): ZERO per-expert tensormap updates, ZERO metadata allocs.
//   - 1-CTA compact tile-map builder (`prepare_moe_tiles`) skips empty experts and
//     splits hot experts into independent row-tiles for balanced persistent execution.
//   - Per-expert adaptive L2 cache hints:
//       * W6 uses EVICT_FIRST when an expert has <= 1 row-tile (cold weights read once,
//         zero L2 pollution), EVICT_NORMAL when reused across multiple row-tiles.
//       * Output epilogue uses streaming stores (st.global.cs) when output > 48 MiB
//         so large prefill outputs (e.g. W2 gemm2) never evict weights/activations from L2.
//   - Two orthogonal orientations:
//       1) Swapped (`moe_sb`): BM_w weight rows x BN_a activation rows (BN_a = 8, 16, 32),
//          multi-stage TMA + cp.async scale prefetch, WarpK support, 2-3 CTAs/SM.
//       2) Normal (`moe_pt`): BM_a activation rows x BN_w weight cols (32x128, 64x128,
//          64x256, 128x128, 128x256), multi-stage TMA + double-buffered __ldg scales,
//          0 register spills, 1-2 CTAs/SM.
//   - Supports both BF16 and FP16 outputs, PDL, CUDA Graphs, and arbitrary SM120 counts.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/copy_sm75.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/cuda_host_adapter.hpp"
#include "mxfp_common/launch_utils.cuh"
#include "mxfp_common/pdl.cuh"

namespace mxfp6_w6a8_moe_grouped {

// Compact tile entry: {expert, row_start, expert_rows, row_base}.
struct alignas(16) MoeTileEntry {
  int32_t expert;
  int32_t row_start;
  int32_t rows;
  int32_t row_base;
};

struct MoeTileWorkspace {
  at::Tensor tile_count;
  at::Tensor tile_map;
};

inline std::pair<int32_t*, MoeTileEntry*> get_tile_workspace(
    int device_index, cudaStream_t stream, int64_t max_tiles) {
  static std::mutex mu;
  static std::unordered_map<mxfp_common::StreamKey, MoeTileWorkspace, mxfp_common::StreamKeyHash> pool;
  mxfp_common::StreamKey key{device_index, reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lock(mu);
  auto& ws = pool[key];
  auto opts = at::TensorOptions().device(at::kCUDA, device_index);
  if (!ws.tile_count.defined()) {
    ws.tile_count = at::empty({1}, opts.dtype(at::kInt));
  }
  int64_t needed_bytes = max_tiles * static_cast<int64_t>(sizeof(MoeTileEntry));
  if (!ws.tile_map.defined() || ws.tile_map.numel() < needed_bytes) {
    int64_t alloc_bytes = std::max<int64_t>(needed_bytes, 16384 * sizeof(MoeTileEntry));
    ws.tile_map = at::empty({alloc_bytes}, opts.dtype(at::kByte));
  }
  return {
      ws.tile_count.data_ptr<int32_t>(),
      reinterpret_cast<MoeTileEntry*>(ws.tile_map.data_ptr<uint8_t>())};
}

// 1-CTA LPT two-bucket prefix-scan builder producing compact non-empty row-tiles.
// Hot experts (rows > 8) are emitted first, then cold experts (1 <= rows <= 8).
// Upstream-written pointers omit `__restrict__` so nvcc/ptxas does not emit .nc
// (LDG.E.CONSTANT) loads and hoist them above `griddepcontrol.wait`.
template <int TileRow>
__global__ __launch_bounds__(256, 1) void prepare_moe_tiles_lpt_kernel(
    int64_t const* expert_offsets,
    int num_experts,
    int32_t* __restrict__ tile_count_out,
    MoeTileEntry* __restrict__ tile_map,
    bool pdl) {
  mxfp_common::dependent_prologue(pdl);
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  __shared__ int32_t warp_hot[kWarps];
  __shared__ int32_t warp_cold[kWarps];
  __shared__ int32_t running_hot;
  __shared__ int32_t total_hot;
  __shared__ int32_t running_cold;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  if (tid == 0) {
    running_hot = 0;
    running_cold = 0;
  }
  __syncthreads();

  // Pass 1: count hot tiles across all experts so we know total_hot before writing cold tiles.
  for (int base_e = 0; base_e < num_experts; base_e += kThreads) {
    int const e = base_e + tid;
    int32_t hot_cnt = 0;
    if (e < num_experts) {
      int32_t const rows = static_cast<int32_t>(expert_offsets[e + 1] - expert_offsets[e]);
      if (rows > 8) {
        hot_cnt = (rows + TileRow - 1) / TileRow;
      }
    }
    int32_t p_hot = hot_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      int32_t prior = __shfl_up_sync(0xffffffffu, p_hot, offset);
      if (lane >= offset) p_hot += prior;
    }
    if (lane == 31) warp_hot[warp] = p_hot;
    __syncthreads();
    if (warp == 0) {
      int32_t wh = lane < kWarps ? warp_hot[lane] : 0;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t prior = __shfl_up_sync(0xffffffffu, wh, offset);
        if (lane >= offset) wh += prior;
      }
      if (lane < kWarps) warp_hot[lane] = wh;
    }
    __syncthreads();
    if (tid == 0) {
      running_hot += warp_hot[kWarps - 1];
    }
    __syncthreads();
  }
  if (tid == 0) {
    total_hot = running_hot;
    running_hot = 0;
  }
  __syncthreads();

  // Pass 2: emit hot tiles into [0, total_hot) and cold tiles into [total_hot, total).
  for (int base_e = 0; base_e < num_experts; base_e += kThreads) {
    int const e = base_e + tid;
    int32_t row_start = 0;
    int32_t rows = 0;
    int32_t hot_cnt = 0;
    int32_t cold_cnt = 0;
    if (e < num_experts) {
      int64_t const rs = expert_offsets[e];
      int64_t const re = expert_offsets[e + 1];
      row_start = static_cast<int32_t>(rs);
      rows = static_cast<int32_t>(re - rs);
      if (rows > 8) {
        hot_cnt = (rows + TileRow - 1) / TileRow;
      } else if (rows > 0) {
        cold_cnt = 1;
      }
    }

    int32_t p_hot = hot_cnt;
    int32_t p_cold = cold_cnt;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      int32_t ph = __shfl_up_sync(0xffffffffu, p_hot, offset);
      int32_t pc = __shfl_up_sync(0xffffffffu, p_cold, offset);
      if (lane >= offset) {
        p_hot += ph;
        p_cold += pc;
      }
    }
    if (lane == 31) {
      warp_hot[warp] = p_hot;
      warp_cold[warp] = p_cold;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t wh = lane < kWarps ? warp_hot[lane] : 0;
      int32_t wc = lane < kWarps ? warp_cold[lane] : 0;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t ph = __shfl_up_sync(0xffffffffu, wh, offset);
        int32_t pc = __shfl_up_sync(0xffffffffu, wc, offset);
        if (lane >= offset) {
          wh += ph;
          wc += pc;
        }
      }
      if (lane < kWarps) {
        warp_hot[lane] = wh;
        warp_cold[lane] = wc;
      }
    }
    __syncthreads();

    if (hot_cnt > 0) {
      int32_t const hot_start = running_hot + (p_hot - hot_cnt) +
                                (warp == 0 ? 0 : warp_hot[warp - 1]);
      for (int32_t rt = 0; rt < hot_cnt; ++rt) {
        tile_map[hot_start + rt] = MoeTileEntry{e, row_start, rows, rt * TileRow};
      }
    }
    if (cold_cnt > 0) {
      int32_t const cold_start = total_hot + running_cold + (p_cold - cold_cnt) +
                                 (warp == 0 ? 0 : warp_cold[warp - 1]);
      tile_map[cold_start] = MoeTileEntry{e, row_start, rows, 0};
    }
    __syncthreads();
    if (tid == 0) {
      running_hot += warp_hot[kWarps - 1];
      running_cold += warp_cold[kWarps - 1];
    }
    __syncthreads();
  }

  if (tid == 0) {
    *tile_count_out = total_hot + running_cold;
  }
}

// 1-CTA prefix-scan builder producing compact non-empty row-tiles for arbitrary num_experts.
// Upstream-written pointers omit `__restrict__` so nvcc/ptxas does not emit .nc
// (LDG.E.CONSTANT) loads and hoist them above `griddepcontrol.wait`.
template <int TileRow>
__global__ __launch_bounds__(256, 1) void prepare_moe_tiles_kernel(
    int64_t const* expert_offsets,
    int num_experts,
    int32_t* __restrict__ tile_count_out,
    MoeTileEntry* __restrict__ tile_map,
    bool pdl) {
  mxfp_common::dependent_prologue(pdl);
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  __shared__ int32_t warp_totals[kWarps];
  __shared__ int32_t running_base;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  if (tid == 0) {
    running_base = 0;
  }
  __syncthreads();

  for (int base_e = 0; base_e < num_experts; base_e += kThreads) {
    int const e = base_e + tid;
    int32_t row_start = 0;
    int32_t rows = 0;
    int32_t count = 0;
    if (e < num_experts) {
      int64_t const rs = expert_offsets[e];
      int64_t const re = expert_offsets[e + 1];
      row_start = static_cast<int32_t>(rs);
      rows = static_cast<int32_t>(re - rs);
      if (rows > 0) {
        count = (rows + TileRow - 1) / TileRow;
      }
    }

    int32_t prefix = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      int32_t prior = __shfl_up_sync(0xffffffffu, prefix, offset);
      if (lane >= offset) prefix += prior;
    }
    if (lane == 31) warp_totals[warp] = prefix;
    __syncthreads();

    if (warp == 0) {
      int32_t wt = lane < kWarps ? warp_totals[lane] : 0;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t prior = __shfl_up_sync(0xffffffffu, wt, offset);
        if (lane >= offset) wt += prior;
      }
      if (lane < kWarps) warp_totals[lane] = wt;
    }
    __syncthreads();

    int32_t const chunk_start = running_base + (prefix - count) +
                                (warp == 0 ? 0 : warp_totals[warp - 1]);
    for (int32_t rt = 0; rt < count; ++rt) {
      tile_map[chunk_start + rt] = MoeTileEntry{e, row_start, rows, rt * TileRow};
    }
    __syncthreads();
    if (tid == 0) {
      running_base += warp_totals[kWarps - 1];
    }
    __syncthreads();
  }

  if (tid == 0) {
    *tile_count_out = running_base;
  }
}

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

template <uint16_t Bid>
__device__ __forceinline__ void mma_e4m3_e3m2(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr uint16_t tid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e3m2.f32.ue8m0 "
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

template <class ElementOut>
__device__ __forceinline__ ElementOut cvt_f32_to_out(float v) {
  if constexpr (std::is_same_v<ElementOut, __nv_bfloat16>) {
    return __float2bfloat16_rn(v);
  } else {
    return __float2half_rn(v);
  }
}

template <class ElementOut>
__device__ __forceinline__ void store_pair(ElementOut* dst, float v0, float v1) {
  if constexpr (std::is_same_v<ElementOut, __nv_bfloat16>) {
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
  } else {
    *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(v0, v1);
  }
}

__device__ __forceinline__ void store_u4(void* dst, uint4 const& v, bool stream_out) {
  if (stream_out) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::
        "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  } else {
    *reinterpret_cast<uint4*>(dst) = v;
  }
}

__device__ __forceinline__ int64_t sf_index64(int64_t r, int g, int k) {
  return (r >> 7) * int64_t(k >> 7) * 512 + int64_t(g >> 2) * 512 +
         ((r & 31) << 4) + (((r & 127) >> 5) << 2) + (g & 3);
}

__device__ __forceinline__ int sf_slab_u32_idx32(int r, int k_slab, int num_k_slabs) {
  return (((r >> 7) * num_k_slabs + k_slab) << 7) + ((r & 31) << 2) + ((r & 127) >> 5);
}

template <int BK, int Rows>
__device__ __forceinline__ int sm_index(int r, int c) {
  return (c / 128) * Rows * 128 + r * 128 + ((c % 128) ^ ((r % 8) * 16));
}

__device__ __forceinline__ int sm_offset128(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 4));
}

__device__ __forceinline__ void copy4(uint8_t* dst, const uint8_t* src, bool valid) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
               "r"(addr), "l"(src), "r"(valid ? 4 : 0));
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

// ============================================================================
// Family A: Swapped Orientation (`moe_sb`) — BM_w (W6) x BN_a (A8) x BK
// ============================================================================

template <int BM, int BN, int BK, int Warps>
__device__ __forceinline__ void sb_prefetch_stage(
    uint8_t* sm,
    const uint8_t* expert_sw,
    const uint8_t* expert_sa,
    int pm_global_w, int pm_local_w,
    int pn_global_a, int pn_local_a,
    int start, int n_cols, int expert_rows, int k,
    uint64_t hint_w, uint64_t hint_a,
    CUtensorMap const* mw,
    CUtensorMap const* ma,
    uint64_t* barrier) {
  static_assert(BK % 128 == 0);
  constexpr uint32_t kTxBytes = static_cast<uint32_t>((BM * BK * 3) / 4 + BN * BK);
  if (start < k) {
    if (threadIdx.x == 0) {
      mbarrier_expect_tx(barrier, kTxBytes);
      cute::SM90_TMA_LOAD_3D::copy(mw, barrier, hint_w, sm, 0, pm_global_w, start / 128);
      cute::SM90_TMA_LOAD_3D::copy(ma, barrier, hint_a, sm + BM * BK, 0, pn_global_a, start / 128);
    }
#pragma unroll
    for (int i = threadIdx.x; i < (BM + BN) * (BK / 128); i += Warps * 32) {
      int row = i / (BK / 128);
      int g = (i % (BK / 128)) * 4;
      bool is_w = row < BM;
      int local_r = is_w ? (pm_local_w + row) : (pn_local_a + row - BM);
      bool valid = local_r < (is_w ? n_cols : expert_rows) && (start + g * 32 < k);
      const uint8_t* src = (is_w ? expert_sw : expert_sa) +
                           (valid ? sf_index64(local_r, start / 32 + g, k) : 0);
      copy4(sm + (BM + BN) * BK + row * (BK / 32) + g, src, valid);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template <class ElementOut, int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, bool AlongN = true>
__global__ __launch_bounds__(Warps * 32) void moe_sb_gemm(
    const uint8_t* __restrict__ sw_bytes,
    const uint8_t* sa_bytes,
    const int64_t* scale_offsets,
    const int32_t* tile_count_ptr,
    const MoeTileEntry* tile_map,
    ElementOut* __restrict__ out,
    int n_cols, int k, bool stream_out,
    const __grid_constant__ CUtensorMap mw,
    const __grid_constant__ CUtensorMap ma,
    bool pdl) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  extern __shared__ __align__(1024) uint8_t storage[];
  __shared__ uint64_t barriers[Stages];
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < Stages; ++i) mbarrier_init(&barriers[i], 1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  mxfp_common::dependent_prologue(pdl);

  const int num_row_tiles = *tile_count_ptr;
  const int tiles_w = (n_cols + BM - 1) / BM;
  const int total_tiles = num_row_tiles * tiles_w;

  constexpr int StageBytes = ((BM + BN) * (BK + BK / 32) + 1023) / 1024 * 1024;
  constexpr int OutputWarps = Warps / WarpK;
  constexpr int KPerWarp = BK / WarpK;
  static_assert(KPerWarp % 128 == 0);
  constexpr int KSlabsPerWarp = KPerWarp / 128;
  constexpr int TM = BM / (16 * WarpM);
  constexpr int TN = BN / (8 * (OutputWarps / WarpM));
  static_assert(TM >= 1 && TN >= 1);

  const int lane = threadIdx.x & 31;
  const int warp = (threadIdx.x >> 5) % OutputWarps;
  const int wk = (threadIdx.x >> 5) / OutputWarps;
  const int wm = (warp % WarpM) * 16;
  const int wn = (warp / WarpM) * 8;
  const int row = lane >> 2;
  const int64_t expert_sw_stride = int64_t(n_cols) * (k >> 5);
  const int k_iters = k / BK;

  uint32_t bar_phase = 0;
  int global_stage = 0;
  constexpr uint64_t hint_a = uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
    int row_tile_idx, w_tile_idx;
    if constexpr (AlongN) {
      row_tile_idx = tile_idx / tiles_w;
      w_tile_idx = tile_idx - row_tile_idx * tiles_w;
    } else {
      w_tile_idx = tile_idx / num_row_tiles;
      row_tile_idx = tile_idx - w_tile_idx * num_row_tiles;
    }

    const MoeTileEntry entry = tile_map[row_tile_idx];
    const int expert = entry.expert;
    const int row_start = entry.row_start;
    const int expert_rows = entry.rows;
    const int row_base = entry.row_base;

    const int pm_local_w = w_tile_idx * BM;
    const int pm_global_w = expert * n_cols + pm_local_w;
    const int pn_local_a = row_base;
    const int pn_global_a = row_start + row_base;

    const uint8_t* expert_sw = sw_bytes + int64_t(expert) * expert_sw_stride;
    const uint8_t* expert_sa = sa_bytes + scale_offsets[expert] * (k >> 5);

    const uint64_t hint_w = (expert_rows <= BN)
        ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
        : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    float accum[TM][TN][4] = {};

    if constexpr (Stages == 1) {
      for (int it = 0; it < k_iters; ++it) {
        sb_prefetch_stage<BM, BN, BK, Warps>(
            storage, expert_sw, expert_sa,
            pm_global_w, pm_local_w, pn_global_a, pn_local_a,
            it * BK, n_cols, expert_rows, k, hint_w, hint_a,
            &mw, &ma, &barriers[0]);
        asm volatile("cp.async.wait_group 0;");
        mbarrier_wait(&barriers[0], bar_phase);
        bar_phase ^= 1;
        __syncthreads();

        const uint8_t* sm = storage;
        uint32_t as_pack[TM][KSlabsPerWarp];
        uint32_t bs_pack[TN][KSlabsPerWarp];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = wm + i * (16 * WarpM) + row + (lane & 1) * 8;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            as_pack[i][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int r = BM + wn + j * (8 * (OutputWarps / WarpM)) + row;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            bs_pack[j][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }

        auto run_k32 = [&]<uint16_t Bid>(int g, int kk) {
          uint32_t av[TM][4];
          uint32_t bv[TN][2];
#pragma unroll
          for (int i = 0; i < TM; ++i) {
            int r = wm + i * (16 * WarpM);
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + sm_index<BK, BM>(r + (lane & 15), kk + ((lane >> 4) << 4)));
            cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*ptr, av[i][0], av[i][1], av[i][2], av[i][3]);
          }
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + BM * BK + sm_index<BK, BN>(
                    wn + j * (8 * (OutputWarps / WarpM)) + (lane & 7),
                    kk + (((lane >> 3) & 1) << 4)));
            cute::SM75_U32x2_LDSM_N::copy(*ptr, bv[j][0], bv[j][1]);
          }
#pragma unroll
          for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              auto& c = accum[i][j];
              mma_e3m2_e4m3<Bid>(
                  c[0], c[1], c[2], c[3],
                  av[i][0], av[i][1], av[i][2], av[i][3],
                  bv[j][0], bv[j][1],
                  as_pack[i][g], bs_pack[j][g]);
            }
          }
        };

#pragma unroll
        for (int g = 0; g < KSlabsPerWarp; ++g) {
          int k_base = wk * KPerWarp + g * 128;
          run_k32.template operator()<0>(g, k_base + 0);
          run_k32.template operator()<1>(g, k_base + 32);
          run_k32.template operator()<2>(g, k_base + 64);
          run_k32.template operator()<3>(g, k_base + 96);
        }
        __syncthreads();
      }
    } else {
      int ps = global_stage;
#pragma unroll
      for (int s = 0; s < Stages - 1; ++s) {
        sb_prefetch_stage<BM, BN, BK, Warps>(
            storage + ps * StageBytes, expert_sw, expert_sa,
            pm_global_w, pm_local_w, pn_global_a, pn_local_a,
            s * BK, n_cols, expert_rows, k, hint_w, hint_a, &mw, &ma, &barriers[ps]);
        if (++ps == Stages) ps = 0;
      }

      for (int it = 0; it < k_iters; ++it) {
        int cur_s = global_stage;
        uint32_t cur_phase = bar_phase;
        int pf_s = cur_s + Stages - 1;
        if (pf_s >= Stages) pf_s -= Stages;
        sb_prefetch_stage<BM, BN, BK, Warps>(
            storage + pf_s * StageBytes, expert_sw, expert_sa,
            pm_global_w, pm_local_w, pn_global_a, pn_local_a,
            (it + Stages - 1) * BK, n_cols, expert_rows, k, hint_w, hint_a,
            &mw, &ma, &barriers[pf_s]);

        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1));
        mbarrier_wait(&barriers[cur_s], cur_phase);
        __syncthreads();

        const uint8_t* sm = storage + cur_s * StageBytes;
        uint32_t as_pack[TM][KSlabsPerWarp];
        uint32_t bs_pack[TN][KSlabsPerWarp];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = wm + i * (16 * WarpM) + row + (lane & 1) * 8;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            as_pack[i][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int r = BM + wn + j * (8 * (OutputWarps / WarpM)) + row;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            bs_pack[j][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }

        auto run_k32 = [&]<uint16_t Bid>(int g, int kk) {
          uint32_t av[TM][4];
          uint32_t bv[TN][2];
#pragma unroll
          for (int i = 0; i < TM; ++i) {
            int r = wm + i * (16 * WarpM);
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + sm_index<BK, BM>(r + (lane & 15), kk + ((lane >> 4) << 4)));
            cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*ptr, av[i][0], av[i][1], av[i][2], av[i][3]);
          }
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + BM * BK + sm_index<BK, BN>(
                    wn + j * (8 * (OutputWarps / WarpM)) + (lane & 7),
                    kk + (((lane >> 3) & 1) << 4)));
            cute::SM75_U32x2_LDSM_N::copy(*ptr, bv[j][0], bv[j][1]);
          }
#pragma unroll
          for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              auto& c = accum[i][j];
              mma_e3m2_e4m3<Bid>(
                  c[0], c[1], c[2], c[3],
                  av[i][0], av[i][1], av[i][2], av[i][3],
                  bv[j][0], bv[j][1],
                  as_pack[i][g], bs_pack[j][g]);
            }
          }
        };

#pragma unroll
        for (int g = 0; g < KSlabsPerWarp; ++g) {
          int k_base = wk * KPerWarp + g * 128;
          run_k32.template operator()<0>(g, k_base + 0);
          run_k32.template operator()<1>(g, k_base + 32);
          run_k32.template operator()<2>(g, k_base + 64);
          run_k32.template operator()<3>(g, k_base + 96);
        }

        if (++global_stage == Stages) {
          global_stage = 0;
          bar_phase ^= 1;
        }
        __syncthreads();
      }

      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
    }

    constexpr int Rows = BN;
    constexpr int Cols = BM;
    constexpr int Stride = Cols + 8;

    if constexpr (WarpK == 1) {
      static_assert(Rows * Stride * 2 <= StageBytes * Stages);
      auto* tile = reinterpret_cast<ElementOut*>(storage);
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            int r = wm + i * (16 * WarpM) + row + (v / 2) * 8;
            int c = wn + j * (8 * (OutputWarps / WarpM)) + (lane & 3) * 2 + (v & 1);
            tile[c * Stride + r] = cvt_f32_to_out<ElementOut>(accum[i][j][v]);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = threadIdx.x; i < Rows * (Cols / 8); i += Warps * 32) {
        int r = i / (Cols / 8);
        int c = (i % (Cols / 8)) * 8;
        int local_r = pn_local_a + r;
        int gc = pm_local_w + c;
        if (local_r < expert_rows && gc + 7 < n_cols) {
          uint4 v = *reinterpret_cast<const uint4*>(tile + r * Stride + c);
          store_u4(out + int64_t(row_start + local_r) * n_cols + gc, v, stream_out);
        }
      }
    } else {
      static_assert(WarpK * Rows * Stride * 4 <= StageBytes * Stages);
      auto* partial = reinterpret_cast<float*>(storage);
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            int r = wm + i * (16 * WarpM) + row + (v / 2) * 8;
            int c = wn + j * (8 * (OutputWarps / WarpM)) + (lane & 3) * 2 + (v & 1);
            partial[wk * Rows * Stride + c * Stride + r] = accum[i][j][v];
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = threadIdx.x; i < Rows * (Cols / 8); i += Warps * 32) {
        int r = i / (Cols / 8);
        int c = (i % (Cols / 8)) * 8;
        int local_r = pn_local_a + r;
        int gc = pm_local_w + c;
        if (local_r < expert_rows && gc + 7 < n_cols) {
          alignas(16) ElementOut values[8];
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
#pragma unroll
            for (int split = 0; split < WarpK; ++split) {
              sum += partial[split * Rows * Stride + r * Stride + c + v];
            }
            values[v] = cvt_f32_to_out<ElementOut>(sum);
          }
          uint4 v = *reinterpret_cast<const uint4*>(values);
          store_u4(out + int64_t(row_start + local_r) * n_cols + gc, v, stream_out);
        }
      }
    }
    __syncthreads();
  }
#else
  asm volatile("trap;");
#endif
}

// Direct-grid swapped kernel (`moe_sb_direct`): ZERO prepare_moe_tiles launch!
// Grid Y enumerates experts, or candidate route starts for sparse decode.
// When PrePdlWeightPrefetch == true, expert_offsets must already be populated
// before the upstream PDL producer (e.g. W1), allowing stage-0 cold W6 TMA +
// weight scales to overlap W1's tail epilogue before wait_on_dependent_grids().
template <int BM, int BN, int BK, int Warps>
__device__ __forceinline__ void sb_prefetch_w_only(
    uint8_t* sm,
    const uint8_t* expert_sw,
    int pm_global_w, int pm_local_w,
    int start, int n_cols, int k,
    uint64_t hint_w,
    CUtensorMap const* mw,
    uint64_t* barrier) {
  static_assert(BK % 128 == 0);
  constexpr uint32_t kTxW = static_cast<uint32_t>((BM * BK * 3) / 4);
  if (start < k) {
    if (threadIdx.x == 0) {
      mbarrier_expect_tx(barrier, kTxW);
      cute::SM90_TMA_LOAD_3D::copy(mw, barrier, hint_w, sm, 0, pm_global_w, start / 128);
    }
#pragma unroll
    for (int i = threadIdx.x; i < BM * (BK / 128); i += Warps * 32) {
      int row = i / (BK / 128);
      int g = (i % (BK / 128)) * 4;
      int local_r = pm_local_w + row;
      bool valid = local_r < n_cols && (start + g * 32 < k);
      const uint8_t* src = expert_sw + (valid ? sf_index64(local_r, start / 32 + g, k) : 0);
      copy4(sm + (BM + BN) * BK + row * (BK / 32) + g, src, valid);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template <int BM, int BN, int BK, int Warps>
__device__ __forceinline__ void sb_prefetch_a_only(
    uint8_t* sm,
    const uint8_t* expert_sa,
    int pn_global_a, int pn_local_a,
    int start, int expert_rows, int k,
    uint64_t hint_a,
    CUtensorMap const* ma,
    uint64_t* barrier) {
  static_assert(BK % 128 == 0);
  constexpr uint32_t kTxA = static_cast<uint32_t>(BN * BK);
  if (start < k) {
    if (threadIdx.x == 0) {
      mbarrier_expect_tx(barrier, kTxA);
      cute::SM90_TMA_LOAD_3D::copy(ma, barrier, hint_a, sm + BM * BK, 0, pn_global_a, start / 128);
    }
#pragma unroll
    for (int i = threadIdx.x; i < BN * (BK / 128); i += Warps * 32) {
      int row = i / (BK / 128);
      int g = (i % (BK / 128)) * 4;
      int local_r = pn_local_a + row;
      bool valid = local_r < expert_rows && (start + g * 32 < k);
      const uint8_t* src = expert_sa + (valid ? sf_index64(local_r, start / 32 + g, k) : 0);
      copy4(sm + (BM + BN) * BK + (BM + row) * (BK / 32) + g, src, valid);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template <class ElementOut, int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, bool Sparse = false,
          bool PrePdlWeightPrefetch = false, bool ReuseWeights = false>
__global__ __launch_bounds__(Warps * 32) void moe_sb_direct_gemm(
    const uint8_t* __restrict__ sw_bytes,
    const uint8_t* sa_bytes,
    const int64_t* expert_offsets,
    const int64_t* scale_offsets,
    ElementOut* __restrict__ out,
    int num_experts, int n_cols, int k,
    const __grid_constant__ CUtensorMap mw,
    const __grid_constant__ CUtensorMap ma,
    bool pdl) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  if constexpr (!PrePdlWeightPrefetch) {
    mxfp_common::dependent_prologue(pdl);
  }

  int expert = blockIdx.y;
  int64_t row_start;
  int expert_rows;
  if constexpr (Sparse) {
    // One candidate per routed row. Locate the enclosing expert using two
    // warp ballots over the 256 sorted end offsets, skipping empty experts.
    int const lane = threadIdx.x & 31;
    int const route = blockIdx.y;
    int const group = __popc(__ballot_sync(0xffffffffu,
        expert_offsets[(lane + 1) * 8] <= route));
    if (group == 32) {
      if (num_experts <= 256) return;
      int64_t const sh_start = expert_offsets[256];
      int const sh_rows = static_cast<int>(expert_offsets[257] - sh_start);
      if (sh_rows <= 0 || route != sh_start) return;
      expert = 256;
      row_start = sh_start;
      expert_rows = sh_rows;
    } else {
      int const offset = static_cast<int>(expert_offsets[group * 8 + min(lane, 8)]);
      int const index = __popc(__ballot_sync(0xffffffffu,
          lane < 8 && offset <= route)) - 1;
      expert = group * 8 + index;
      row_start = __shfl_sync(0xffffffffu, offset, index);
      expert_rows = __shfl_sync(0xffffffffu, offset, index + 1) - row_start;
      // The first row owns the whole expert, including any further BN tiles.
      if (route != row_start) return;
    }
  } else {
    row_start = expert_offsets[expert];
    expert_rows = static_cast<int>(expert_offsets[expert + 1] - row_start);
    if (expert_rows <= 0) return;
  }

  extern __shared__ __align__(1024) uint8_t storage[];
  __shared__ uint64_t barriers[Stages];
  __shared__ uint64_t bar_a0[PrePdlWeightPrefetch ? Stages : 1];
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < Stages; ++i) mbarrier_init(&barriers[i], 1);
    if constexpr (PrePdlWeightPrefetch) {
#pragma unroll
      for (int i = 0; i < Stages; ++i) mbarrier_init(&bar_a0[i], 1);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  constexpr int StageBytes = ((BM + BN) * (BK + BK / 32) + 1023) / 1024 * 1024;
  constexpr int OutputWarps = Warps / WarpK;
  constexpr int KPerWarp = BK / WarpK;
  static_assert(KPerWarp % 128 == 0);
  constexpr int KSlabsPerWarp = KPerWarp / 128;
  constexpr int TM = BM / (16 * WarpM);
  constexpr int TN = BN / (8 * (OutputWarps / WarpM));
  static_assert(TM >= 1 && TN >= 1);

  const int lane = threadIdx.x & 31;
  const int warp = (threadIdx.x >> 5) % OutputWarps;
  const int wk = (threadIdx.x >> 5) / OutputWarps;
  const int wm = (warp % WarpM) * 16;
  const int wn = (warp / WarpM) * 8;
  const int row = lane >> 2;
  const int k_iters = k / BK;

  const int pm_local_w = blockIdx.x * BM;
  const int pm_global_w = expert * n_cols + pm_local_w;
  const uint8_t* expert_sw = sw_bytes + int64_t(expert) * int64_t(n_cols) * (k >> 5);

  const uint64_t hint_w = (expert_rows <= BN)
      ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
      : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  constexpr uint64_t hint_a = uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  if constexpr (PrePdlWeightPrefetch) {
    // Prefetch first row-tile's initial stage(s) of W6 + weight scales BEFORE PDL wait.
    if constexpr (Stages == 1) {
      sb_prefetch_w_only<BM, BN, BK, Warps>(
          storage, expert_sw, pm_global_w, pm_local_w, 0, n_cols, k, hint_w, &mw, &barriers[0]);
    } else {
#pragma unroll
      for (int s = 0; s < Stages - 1; ++s) {
        sb_prefetch_w_only<BM, BN, BK, Warps>(
            storage + s * StageBytes, expert_sw, pm_global_w, pm_local_w,
            s * BK, n_cols, k, hint_w, &mw, &barriers[s]);
      }
    }
    mxfp_common::dependent_prologue(pdl);
  }

  const uint8_t* expert_sa = sa_bytes + scale_offsets[expert] * (k >> 5);
  uint32_t bar_phase = 0;
  int global_stage = 0;
  [[maybe_unused]] bool pre_w_active = PrePdlWeightPrefetch;

  for (int row_base = 0; row_base < expert_rows; row_base += BN) {
    const int pn_local_a = row_base;
    const int pn_global_a = static_cast<int>(row_start) + row_base;

    float accum[TM][TN][4] = {};

    if constexpr (Stages == 1) {
      for (int it = 0; it < k_iters; ++it) {
        if constexpr (PrePdlWeightPrefetch) {
          if (pre_w_active && it == 0) {
            sb_prefetch_a_only<BM, BN, BK, Warps>(
                storage, expert_sa, pn_global_a, pn_local_a, 0, expert_rows, k, hint_a, &ma, &bar_a0[0]);
            asm volatile("cp.async.wait_group 0;");
            mbarrier_wait(&barriers[0], bar_phase);
            mbarrier_wait(&bar_a0[0], 0);
            bar_phase ^= 1;
            pre_w_active = false;
          } else {
            sb_prefetch_stage<BM, BN, BK, Warps>(
                storage, expert_sw, expert_sa,
                pm_global_w, pm_local_w, pn_global_a, pn_local_a,
                it * BK, n_cols, expert_rows, k, hint_w, hint_a,
                &mw, &ma, &barriers[0]);
            asm volatile("cp.async.wait_group 0;");
            mbarrier_wait(&barriers[0], bar_phase);
            bar_phase ^= 1;
          }
        } else if (ReuseWeights && row_base != 0) {
          // The first row tile already loaded this expert's W and scales.
          sb_prefetch_a_only<BM, BN, BK, Warps>(
              storage, expert_sa, pn_global_a, pn_local_a, 0, expert_rows, k, hint_a, &ma, &barriers[0]);
          asm volatile("cp.async.wait_group 0;");
          mbarrier_wait(&barriers[0], bar_phase);
          bar_phase ^= 1;
        } else {
          sb_prefetch_stage<BM, BN, BK, Warps>(
              storage, expert_sw, expert_sa,
              pm_global_w, pm_local_w, pn_global_a, pn_local_a,
              it * BK, n_cols, expert_rows, k, hint_w, hint_a,
              &mw, &ma, &barriers[0]);
          asm volatile("cp.async.wait_group 0;");
          mbarrier_wait(&barriers[0], bar_phase);
          bar_phase ^= 1;
        }
        __syncthreads();

        const uint8_t* sm = storage;
        uint32_t as_pack[TM][KSlabsPerWarp];
        uint32_t bs_pack[TN][KSlabsPerWarp];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = wm + i * (16 * WarpM) + row + (lane & 1) * 8;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            as_pack[i][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int r = BM + wn + j * (8 * (OutputWarps / WarpM)) + row;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            bs_pack[j][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }

        auto run_k32 = [&]<uint16_t Bid>(int g, int kk) {
          uint32_t av[TM][4];
          uint32_t bv[TN][2];
#pragma unroll
          for (int i = 0; i < TM; ++i) {
            int r = wm + i * (16 * WarpM);
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + sm_index<BK, BM>(r + (lane & 15), kk + ((lane >> 4) << 4)));
            cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*ptr, av[i][0], av[i][1], av[i][2], av[i][3]);
          }
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + BM * BK + sm_index<BK, BN>(
                    wn + j * (8 * (OutputWarps / WarpM)) + (lane & 7),
                    kk + (((lane >> 3) & 1) << 4)));
            cute::SM75_U32x2_LDSM_N::copy(*ptr, bv[j][0], bv[j][1]);
          }
#pragma unroll
          for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              auto& c = accum[i][j];
              mma_e3m2_e4m3<Bid>(
                  c[0], c[1], c[2], c[3],
                  av[i][0], av[i][1], av[i][2], av[i][3],
                  bv[j][0], bv[j][1],
                  as_pack[i][g], bs_pack[j][g]);
            }
          }
        };

#pragma unroll
        for (int g = 0; g < KSlabsPerWarp; ++g) {
          int k_base = wk * KPerWarp + g * 128;
          run_k32.template operator()<0>(g, k_base + 0);
          run_k32.template operator()<1>(g, k_base + 32);
          run_k32.template operator()<2>(g, k_base + 64);
          run_k32.template operator()<3>(g, k_base + 96);
        }
        __syncthreads();
      }
    } else {
      int ps = global_stage;
#pragma unroll
      for (int s = 0; s < Stages - 1; ++s) {
        if constexpr (PrePdlWeightPrefetch) {
          if (pre_w_active) {
            sb_prefetch_a_only<BM, BN, BK, Warps>(
                storage + ps * StageBytes, expert_sa,
                pn_global_a, pn_local_a, s * BK, expert_rows, k,
                hint_a, &ma, &bar_a0[ps]);
          } else {
            sb_prefetch_stage<BM, BN, BK, Warps>(
                storage + ps * StageBytes, expert_sw, expert_sa,
                pm_global_w, pm_local_w, pn_global_a, pn_local_a,
                s * BK, n_cols, expert_rows, k, hint_w, hint_a, &mw, &ma, &barriers[ps]);
          }
        } else {
          sb_prefetch_stage<BM, BN, BK, Warps>(
              storage + ps * StageBytes, expert_sw, expert_sa,
              pm_global_w, pm_local_w, pn_global_a, pn_local_a,
              s * BK, n_cols, expert_rows, k, hint_w, hint_a, &mw, &ma, &barriers[ps]);
        }
        if (++ps == Stages) ps = 0;
      }

      for (int it = 0; it < k_iters; ++it) {
        int cur_s = global_stage;
        uint32_t cur_phase = bar_phase;
        int pf_s = cur_s + Stages - 1;
        if (pf_s >= Stages) pf_s -= Stages;
        sb_prefetch_stage<BM, BN, BK, Warps>(
            storage + pf_s * StageBytes, expert_sw, expert_sa,
            pm_global_w, pm_local_w, pn_global_a, pn_local_a,
            (it + Stages - 1) * BK, n_cols, expert_rows, k, hint_w, hint_a,
            &mw, &ma, &barriers[pf_s]);

        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1));
        mbarrier_wait(&barriers[cur_s], cur_phase);
        if constexpr (PrePdlWeightPrefetch) {
          if (pre_w_active && it < Stages - 1) {
            mbarrier_wait(&bar_a0[cur_s], 0);
          }
        }
        __syncthreads();

        const uint8_t* sm = storage + cur_s * StageBytes;
        uint32_t as_pack[TM][KSlabsPerWarp];
        uint32_t bs_pack[TN][KSlabsPerWarp];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = wm + i * (16 * WarpM) + row + (lane & 1) * 8;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            as_pack[i][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int r = BM + wn + j * (8 * (OutputWarps / WarpM)) + row;
#pragma unroll
          for (int g = 0; g < KSlabsPerWarp; ++g) {
            bs_pack[j][g] = *reinterpret_cast<const uint32_t*>(
                sm + (BM + BN) * BK + r * (BK / 32) + (g + wk * KSlabsPerWarp) * 4);
          }
        }

        auto run_k32 = [&]<uint16_t Bid>(int g, int kk) {
          uint32_t av[TM][4];
          uint32_t bv[TN][2];
#pragma unroll
          for (int i = 0; i < TM; ++i) {
            int r = wm + i * (16 * WarpM);
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + sm_index<BK, BM>(r + (lane & 15), kk + ((lane >> 4) << 4)));
            cute::SM100_SU6_DU8x16_x4_LDSM_N::copy(*ptr, av[i][0], av[i][1], av[i][2], av[i][3]);
          }
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
                sm + BM * BK + sm_index<BK, BN>(
                    wn + j * (8 * (OutputWarps / WarpM)) + (lane & 7),
                    kk + (((lane >> 3) & 1) << 4)));
            cute::SM75_U32x2_LDSM_N::copy(*ptr, bv[j][0], bv[j][1]);
          }
#pragma unroll
          for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              auto& c = accum[i][j];
              mma_e3m2_e4m3<Bid>(
                  c[0], c[1], c[2], c[3],
                  av[i][0], av[i][1], av[i][2], av[i][3],
                  bv[j][0], bv[j][1],
                  as_pack[i][g], bs_pack[j][g]);
            }
          }
        };

#pragma unroll
        for (int g = 0; g < KSlabsPerWarp; ++g) {
          int k_base = wk * KPerWarp + g * 128;
          run_k32.template operator()<0>(g, k_base + 0);
          run_k32.template operator()<1>(g, k_base + 32);
          run_k32.template operator()<2>(g, k_base + 64);
          run_k32.template operator()<3>(g, k_base + 96);
        }

        if (++global_stage == Stages) {
          global_stage = 0;
          bar_phase ^= 1;
        }
        __syncthreads();
      }

      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
      if constexpr (PrePdlWeightPrefetch) {
        pre_w_active = false;
      }
    }

    constexpr int Rows = BN;
    constexpr int Cols = BM;
    constexpr int Stride = Cols + 8;

    if constexpr (WarpK == 1) {
      static_assert(Rows * Stride * 2 <= StageBytes * Stages);
      auto* tile = reinterpret_cast<ElementOut*>(storage);
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            int r = wm + i * (16 * WarpM) + row + (v / 2) * 8;
            int c = wn + j * (8 * (OutputWarps / WarpM)) + (lane & 3) * 2 + (v & 1);
            tile[c * Stride + r] = cvt_f32_to_out<ElementOut>(accum[i][j][v]);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = threadIdx.x; i < Rows * (Cols / 8); i += Warps * 32) {
        int r = i / (Cols / 8);
        int c = (i % (Cols / 8)) * 8;
        int local_r = pn_local_a + r;
        int gc = pm_local_w + c;
        if (local_r < expert_rows && gc + 7 < n_cols) {
          *reinterpret_cast<uint4*>(out + (row_start + local_r) * n_cols + gc) =
              *reinterpret_cast<const uint4*>(tile + r * Stride + c);
        }
      }
    } else {
      static_assert(WarpK * Rows * Stride * 4 <= StageBytes * Stages);
      // The usual epilogue aliases W. Preserve it when more A tiles can follow.
      auto* partial = reinterpret_cast<float*>(storage + (ReuseWeights ? StageBytes : 0));
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            int r = wm + i * (16 * WarpM) + row + (v / 2) * 8;
            int c = wn + j * (8 * (OutputWarps / WarpM)) + (lane & 3) * 2 + (v & 1);
            partial[wk * Rows * Stride + c * Stride + r] = accum[i][j][v];
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = threadIdx.x; i < Rows * (Cols / 8); i += Warps * 32) {
        int r = i / (Cols / 8);
        int c = (i % (Cols / 8)) * 8;
        int local_r = pn_local_a + r;
        int gc = pm_local_w + c;
        if (local_r < expert_rows && gc + 7 < n_cols) {
          alignas(16) ElementOut values[8];
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
#pragma unroll
            for (int split = 0; split < WarpK; ++split) {
              sum += partial[split * Rows * Stride + r * Stride + c + v];
            }
            values[v] = cvt_f32_to_out<ElementOut>(sum);
          }
          *reinterpret_cast<uint4*>(out + (row_start + local_r) * n_cols + gc) =
              *reinterpret_cast<const uint4*>(values);
        }
      }
    }
    if (row_base + BN < expert_rows) {
      __syncthreads();
    }
  }
#else
  asm volatile("trap;");
#endif
}

// ============================================================================
// Family B: Normal Orientation (`moe_pt`) — BM_a (A8) x BN_w (W6) x 128
// ============================================================================

template <int GroupSize, bool AlongM>
__device__ __forceinline__ void pt_decode_tile(
    int tile_idx, int tiles_m, int tiles_n, int& bm_idx, int& bn_idx) {
  if constexpr (GroupSize <= 1) {
    if constexpr (AlongM) {
      bn_idx = tile_idx / tiles_m;
      bm_idx = tile_idx - bn_idx * tiles_m;
    } else {
      bm_idx = tile_idx / tiles_n;
      bn_idx = tile_idx - bm_idx * tiles_n;
    }
  } else if constexpr (AlongM) {
    int tiles_per_group = GroupSize * tiles_m;
    int group_id = tile_idx / tiles_per_group;
    int first_n = group_id * GroupSize;
    int group_n = min(GroupSize, tiles_n - first_n);
    int in_group = tile_idx - group_id * tiles_per_group;
    bm_idx = in_group / group_n;
    bn_idx = first_n + (in_group - bm_idx * group_n);
  } else {
    int tiles_per_group = GroupSize * tiles_n;
    int group_id = tile_idx / tiles_per_group;
    int first_m = group_id * GroupSize;
    int group_m = min(GroupSize, tiles_m - first_m);
    int in_group = tile_idx - group_id * tiles_per_group;
    bn_idx = in_group / group_m;
    bm_idx = first_m + (in_group - bn_idx * group_m);
  }
}

template <class ElementOut, int BM, int BN, int Stages, int WarpM, int WarpN,
          int GroupSize, bool AlongM, int MinBlocks = 1>
__global__ __launch_bounds__(WarpM * WarpN * 32, MinBlocks)
void moe_pt_gemm(
    const uint8_t* sa_bytes,
    const uint8_t* __restrict__ sw_bytes,
    const int64_t* scale_offsets,
    const int32_t* tile_count_ptr,
    const MoeTileEntry* tile_map,
    ElementOut* __restrict__ out,
    int n_cols, int k, bool stream_a, bool stream_out,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_w,
    bool pdl) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr int BK = 128;
  constexpr int Warps = WarpM * WarpN;
  constexpr int Threads = Warps * 32;
  constexpr int StageA = BM * BK;
  constexpr int StageB = BN * BK;
  constexpr uint32_t TxA = static_cast<uint32_t>(BM * BK);
  constexpr uint32_t TxB = static_cast<uint32_t>((BN * BK * 3) / 4);
  constexpr int StageBytes = ((StageA + StageB) + 1023) / 1024 * 1024;
  constexpr int WarpTileM = BM / WarpM;
  constexpr int WarpTileN = BN / WarpN;
  constexpr int TM = WarpTileM / 16;
  constexpr int TN = WarpTileN / 8;
  static_assert(WarpTileM % 16 == 0 && WarpTileN % 8 == 0);

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t bar[Stages];
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < Stages; ++s) mbarrier_init(&bar[s], 1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  mxfp_common::dependent_prologue(pdl);

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wm_id = warp_id % WarpM;
  const int wn_id = warp_id / WarpM;
  const int wm = wm_id * WarpTileM;
  const int wn = wn_id * WarpTileN;
  const int row_in_atom = lane >> 2;
  const int col_in_atom = (lane & 3) * 2;
  const int a_sf_row_off = row_in_atom + (lane & 1) * 8;
  const int b_sf_row_off = row_in_atom;

  const int num_row_tiles = *tile_count_ptr;
  const int tiles_n = (n_cols + BN - 1) / BN;
  const int total_tiles = num_row_tiles * tiles_n;
  const int num_k_slabs = k >> 7;

  const uint32_t* sa_u32 = reinterpret_cast<const uint32_t*>(sa_bytes);
  const uint32_t* sw_u32 = reinterpret_cast<const uint32_t*>(sw_bytes);
  const int64_t expert_sw_u32_stride = int64_t(n_cols >> 7) * num_k_slabs * 128;

  const uint64_t hint_a = stream_a
      ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
      : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  uint32_t bar_phase = 0;
  int global_stage = 0;

  auto issue_tma_at = [&](int s, int kt, int pm_g, int pn_g, uint64_t hw) {
    uint8_t* dst = smem + s * StageBytes;
    mbarrier_expect_tx(&bar[s], TxA + TxB);
    cute::SM90_TMA_LOAD_3D::copy(&map_a, &bar[s], hint_a, dst, 0, pm_g, kt);
    cute::SM90_TMA_LOAD_3D::copy(&map_w, &bar[s], hw, dst + StageA, 0, pn_g, kt);
  };

  // Cross-tile TMA prefetch hides multi-stage cold-start DRAM latency on deep-K
  // GEMMs (e.g., W1 K=2048) without thrashing L2 or adding per-tile overhead on
  // short-K 2-stage kernels (e.g., W2 K=256 with 2 CTAs/SM).
  bool const cross_tile_prefetch = (Stages >= 3) && (num_k_slabs >= Stages);
  if constexpr (Stages >= 3) {
    if (cross_tile_prefetch && blockIdx.x < total_tiles && threadIdx.x == 0) {
      int first_row_tile, first_bn;
      pt_decode_tile<GroupSize, AlongM>(blockIdx.x, num_row_tiles, tiles_n, first_row_tile, first_bn);
      const MoeTileEntry first_entry = tile_map[first_row_tile];
      const int first_pm = first_entry.row_start + first_entry.row_base;
      const int first_pn = first_entry.expert * n_cols + first_bn * BN;
      const uint64_t first_hw = (first_entry.rows <= BM)
          ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
          : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);
#pragma unroll
      for (int p = 0; p < Stages - 1; ++p) {
        issue_tma_at(p, p, first_pm, first_pn, first_hw);
      }
    }
  }

  for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
    int row_tile_idx, bn_idx;
    pt_decode_tile<GroupSize, AlongM>(tile_idx, num_row_tiles, tiles_n, row_tile_idx, bn_idx);

    const MoeTileEntry entry = tile_map[row_tile_idx];
    const int expert = entry.expert;
    const int row_start = entry.row_start;
    const int expert_rows = entry.rows;
    const int row_base = entry.row_base;
    const int pm_global = row_start + row_base;
    const int pn_local = bn_idx * BN;
    const int pn_global = expert * n_cols + pn_local;

    const uint64_t hint_w = (expert_rows <= BM)
        ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
        : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

    int next_pm_global = 0;
    int next_pn_global = 0;
    uint64_t next_hint_w = 0;
    bool has_next_tile = false;
    if constexpr (Stages >= 3) {
      const int next_tile_idx = tile_idx + gridDim.x;
      has_next_tile = cross_tile_prefetch && (next_tile_idx < total_tiles);
      if (has_next_tile && threadIdx.x == 0) {
        int next_row_tile, next_bn;
        pt_decode_tile<GroupSize, AlongM>(next_tile_idx, num_row_tiles, tiles_n, next_row_tile, next_bn);
        const MoeTileEntry next_entry = tile_map[next_row_tile];
        next_pm_global = next_entry.row_start + next_entry.row_base;
        next_pn_global = next_entry.expert * n_cols + next_bn * BN;
        next_hint_w = (next_entry.rows <= BM)
            ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
            : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);
      }
    }

    if (!cross_tile_prefetch && threadIdx.x == 0) {
      int ps = global_stage;
#pragma unroll
      for (int p = 0; p < Stages - 1; ++p) {
        if (p < num_k_slabs) {
          issue_tma_at(ps, p, pm_global, pn_global, hint_w);
          if (++ps == Stages) ps = 0;
        }
      }
    }

    float accum[TM][TN][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j)
        accum[i][j][0] = accum[i][j][1] = accum[i][j][2] = accum[i][j][3] = 0.0f;

    // Store 32-bit offsets relative to per-expert base pointers to keep register
    // pressure low (0 spills even at BM=128, BN=256 and <=128 regs at 64x128!).
    const uint32_t* expert_sa_u32 = sa_u32 + (scale_offsets[expert] >> 7) * num_k_slabs * 128;
    const uint32_t* expert_sw_u32 = sw_u32 + int64_t(expert) * expert_sw_u32_stride;
    int sa_off[TM];
    int sb_off[TN];
    uint32_t as_pack[TM], bs_pack[TN];
    uint32_t as_next[TM], bs_next[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      int local_r = min(row_base + wm + i * 16 + a_sf_row_off, expert_rows - 1);
      sa_off[i] = sf_slab_u32_idx32(local_r, 0, num_k_slabs);
      as_next[i] = __ldg(expert_sa_u32 + sa_off[i]);
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int local_n = min(pn_local + wn + j * 8 + b_sf_row_off, n_cols - 1);
      sb_off[j] = sf_slab_u32_idx32(local_n, 0, num_k_slabs);
      bs_next[j] = __ldg(expert_sw_u32 + sb_off[j]);
    }

    for (int kt = 0; kt < num_k_slabs; ++kt) {
      int cur_s = global_stage;
      uint32_t cur_phase = bar_phase;
      int pf_kt = kt + Stages - 1;
      if (threadIdx.x == 0) {
        int pf_s = cur_s + Stages - 1;
        if (pf_s >= Stages) pf_s -= Stages;
        if (pf_kt < num_k_slabs) {
          issue_tma_at(pf_s, pf_kt, pm_global, pn_global, hint_w);
        } else if (has_next_tile) {
          issue_tma_at(pf_s, pf_kt - num_k_slabs, next_pm_global, next_pn_global, next_hint_w);
        }
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) as_pack[i] = as_next[i];
#pragma unroll
      for (int j = 0; j < TN; ++j) bs_pack[j] = bs_next[j];
      int next_slab = kt + 1;
      if (next_slab < num_k_slabs) {
        int slab_shift = next_slab << 7;
#pragma unroll
        for (int i = 0; i < TM; ++i) as_next[i] = __ldg(expert_sa_u32 + sa_off[i] + slab_shift);
#pragma unroll
        for (int j = 0; j < TN; ++j) bs_next[j] = __ldg(expert_sw_u32 + sb_off[j] + slab_shift);
      }

      mbarrier_wait(&bar[cur_s], cur_phase);
      const uint8_t* sA = smem + cur_s * StageBytes;
      const uint8_t* sB = sA + StageA;

      uint32_t av[2][TM][4];
      uint32_t bv[2][2];

      auto ld_a = [&](int buf, int ki) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
              sA + sm_offset128(wm + i * 16 + (lane & 15), ki + ((lane >> 4) << 4)));
          cute::SM75_U32x4_LDSM_N::copy(*ptr, av[buf][i][0], av[buf][i][1], av[buf][i][2], av[buf][i][3]);
        }
      };
      auto ld_b = [&](int buf, int j, int ki) {
        const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
            sB + sm_offset128(wn + j * 8 + (lane & 7), ki + (((lane >> 3) & 1) << 4)));
        cute::SM100_SU6_DU8x16_x2_LDSM_N::copy(*ptr, bv[buf][0], bv[buf][1]);
      };

      ld_a(0, 0);
      ld_b(0, 0, 0);

      auto step_k32 = [&]<int KStep, uint16_t Bid, bool HasNext>() {
        constexpr int buf = KStep & 1;
        constexpr int next_buf = (KStep + 1) & 1;
        constexpr int ki = KStep * 32;
        constexpr int next_ki = (KStep + 1) * 32;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          if (j + 1 < TN) {
            ld_b((j + 1) & 1, j + 1, ki);
          } else if constexpr (HasNext) {
            ld_a(next_buf, next_ki);
            ld_b(0, 0, next_ki);
          }
          uint32_t b0 = bv[j & 1][0], b1 = bv[j & 1][1];
          uint32_t sfb = bs_pack[j];
#pragma unroll
          for (int i = 0; i < TM; ++i) {
            auto& c = accum[i][j];
            mma_e4m3_e3m2<Bid>(
                c[0], c[1], c[2], c[3],
                av[buf][i][0], av[buf][i][1], av[buf][i][2], av[buf][i][3],
                b0, b1, as_pack[i], sfb);
          }
        }
      };

      step_k32.template operator()<0, 0, true>();
      step_k32.template operator()<1, 1, true>();
      step_k32.template operator()<2, 2, true>();
      step_k32.template operator()<3, 3, false>();

      if (++global_stage == Stages) {
        global_stage = 0;
        bar_phase ^= 1;
      }
      __syncthreads();
    }

    constexpr int EpiRows = BM <= 64 ? BM : 64;
    constexpr int Stride = BN + 8;
    static_assert(EpiRows * Stride * 2 <= StageBytes);
    int const epi_stage = (global_stage == 0) ? (Stages - 1) : (global_stage - 1);
    ElementOut* epi = reinterpret_cast<ElementOut*>(smem + epi_stage * StageBytes);
    constexpr int RowChunks = BM / EpiRows;
#pragma unroll
    for (int rc = 0; rc < RowChunks; ++rc) {
      int r_lo = rc * EpiRows;
      int r_hi = r_lo + EpiRows;
      if (wm >= r_lo && wm < r_hi) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r0 = (wm - r_lo) + i * 16 + row_in_atom;
          int r1 = r0 + 8;
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            int c = wn + j * 8 + col_in_atom;
            store_pair(epi + r0 * Stride + c, accum[i][j][0], accum[i][j][1]);
            store_pair(epi + r1 * Stride + c, accum[i][j][2], accum[i][j][3]);
          }
        }
      }
      __syncthreads();
      constexpr int VecCols = BN / 8;
#pragma unroll
      for (int idx = threadIdx.x; idx < EpiRows * VecCols; idx += Threads) {
        int r = idx / VecCols;
        int c = (idx - r * VecCols) * 8;
        int local_r = row_base + r_lo + r;
        int gc = pn_local + c;
        if (local_r < expert_rows && gc + 7 < n_cols) {
          uint4 v = *reinterpret_cast<const uint4*>(epi + r * Stride + c);
          store_u4(out + int64_t(row_start + local_r) * n_cols + gc, v, stream_out);
        }
      }
      __syncthreads();
    }
  }
#else
  asm volatile("trap;");
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================

inline CUtensorMap make_moe_tma_map_fp6(
    void* ptr, int64_t total_w_rows, int k, int tile_rows, int bk) {
  return mxfp_common::make_tma_map_3d_fp6(
      ptr, total_w_rows, k, tile_rows, bk,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, "MoE W6A8 FP6 TMA");
}

inline CUtensorMap make_moe_tma_map_fp8(
    void* ptr, int64_t total_a_rows, int k, int tile_rows, int bk) {
  return mxfp_common::make_tma_map_3d_fp8(
      ptr, total_a_rows, k, tile_rows, bk,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, "MoE W6A8 FP8 TMA");
}

template <class ElementOut, int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, bool AlongN = true>
void launch_moe_sb_typed(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl) {
  constexpr int StageBytes = ((BM + BN) * (BK + BK / 32) + 1023) / 1024 * 1024;
  constexpr int Bytes = StageBytes * Stages;
  static_assert(Bytes <= 99 * 1024, "moe_sb exceeds SM120 99 KiB smem limit");

  auto stream = at::cuda::getCurrentCUDAStream(device_index);
  int64_t max_row_tiles = std::min<int64_t>(
      total_rows, (total_rows + BN - 1) / BN + num_experts);
  auto [tile_count_ptr, tile_map_ptr] =
      get_tile_workspace(device_index, stream.stream(), max_row_tiles);

  auto err = mxfp_common::launch_dependent_kernel(
      use_pdl, prepare_moe_tiles_kernel<BN>, dim3(1), 256, 0, stream,
      expert_offsets.data_ptr<int64_t>(), num_experts,
      tile_count_ptr, tile_map_ptr, use_pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));

  auto fn = moe_sb_gemm<ElementOut, BM, BN, BK, Stages, WarpM, Warps, WarpK, AlongN>;
  struct SmemTag {};
  mxfp_common::configure_dynamic_smem<SmemTag, Bytes>(fn, device_index);

  auto mw = make_moe_tma_map_fp6(
      const_cast<void*>(weight.data_ptr()), int64_t(num_experts) * n_cols, k, BM, BK);
  auto ma = make_moe_tma_map_fp8(
      const_cast<void*>(activation.data_ptr()), total_rows, k, BN, BK);

  auto const* props = at::cuda::getDeviceProperties(device_index);
  int const sms = props->multiProcessorCount;
  int64_t const l2_bytes = static_cast<int64_t>(props->l2CacheSize);
  constexpr int kOcc = (Bytes <= 33 * 1024) ? 3 : ((Bytes <= 48 * 1024) ? 2 : 1);
  int const tiles_w = (n_cols + BM - 1) / BM;
  int const max_tiles = static_cast<int>(std::min<int64_t>(max_row_tiles * tiles_w, 1LL << 30));
  int const grid = std::max(1, std::min(max_tiles, sms * kOcc));
  // Only bypass L2 on output stores when output exceeds L2 capacity, since the
  // downstream MoE op (SiLU / reduce) immediately consumes output.
  bool const stream_out = int64_t(total_rows) * n_cols * 2 > l2_bytes;

  err = mxfp_common::launch_dependent_kernel(
      use_pdl, fn, dim3(grid), Warps * 32, Bytes, stream,
      weight_scales.data_ptr<uint8_t>(),
      activation_scales.data_ptr<uint8_t>(),
      scale_offsets.data_ptr<int64_t>(),
      tile_count_ptr, tile_map_ptr,
      reinterpret_cast<ElementOut*>(output.data_ptr()),
      n_cols, k, stream_out, mw, ma, use_pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

template <class ElementOut, int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, bool PrePdlWeightPrefetch = false, bool ReuseWeights = false>
void launch_moe_sb_direct_typed(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl) {
  constexpr int StageBytes = ((BM + BN) * (BK + BK / 32) + 1023) / 1024 * 1024;
  constexpr int PartialBytes = WarpK * BN * (BM + 8) * sizeof(float);
  constexpr int Bytes = StageBytes * Stages + (ReuseWeights ? PartialBytes : 0);
  if constexpr (ReuseWeights) {
    static_assert(Stages == 1 && WarpK > 1 && !PrePdlWeightPrefetch);
    TORCH_CHECK(k == BK, "Weight reuse requires a single K slab");
  }
  static_assert(Bytes <= 99 * 1024, "moe_sb_direct exceeds SM120 99 KiB smem limit");

  auto stream = at::cuda::getCurrentCUDAStream(device_index);
  // Below one routed row per four experts, skipping empty CTAs repays
  // the two offset lookups. Include k >= 256 (TP2 W2) and total_rows <= 64 (B=8).
  bool const sparse = (num_experts == 256 || num_experts == 257) && total_rows <= 72 && k >= 256;
  auto fn = sparse
      ? moe_sb_direct_gemm<ElementOut, BM, BN, BK, Stages, WarpM, Warps, WarpK, true, PrePdlWeightPrefetch, ReuseWeights>
      : moe_sb_direct_gemm<ElementOut, BM, BN, BK, Stages, WarpM, Warps, WarpK, false, PrePdlWeightPrefetch, ReuseWeights>;
  struct SmemTag {};
  mxfp_common::configure_dynamic_smem<SmemTag, Bytes>(fn, device_index);

  auto mw = make_moe_tma_map_fp6(
      const_cast<void*>(weight.data_ptr()), int64_t(num_experts) * n_cols, k, BM, BK);
  auto ma = make_moe_tma_map_fp8(
      const_cast<void*>(activation.data_ptr()), total_rows, k, BN, BK);

  int const tiles_w = (n_cols + BM - 1) / BM;
  dim3 const grid(tiles_w, sparse ? total_rows : num_experts, 1);

  auto err = mxfp_common::launch_dependent_kernel(
      use_pdl, fn, grid, Warps * 32, Bytes, stream,
      weight_scales.data_ptr<uint8_t>(),
      activation_scales.data_ptr<uint8_t>(),
      expert_offsets.data_ptr<int64_t>(),
      scale_offsets.data_ptr<int64_t>(),
      reinterpret_cast<ElementOut*>(output.data_ptr()),
      num_experts, n_cols, k, mw, ma, use_pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

template <class ElementOut, int BM, int BN, int Stages, int WarpM, int WarpN,
          int GroupSize, bool AlongM, int MinBlocks = 1>
void launch_moe_pt_typed(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl) {
  constexpr int StageBytes = ((BM + BN) * 128 + 1023) / 1024 * 1024;
  constexpr int Bytes = StageBytes * Stages;
  static_assert(Bytes <= 99 * 1024, "moe_pt exceeds SM120 99 KiB smem limit");

  auto stream = at::cuda::getCurrentCUDAStream(device_index);
  int64_t max_row_tiles = std::min<int64_t>(
      total_rows, (total_rows + BM - 1) / BM + num_experts);
  auto [tile_count_ptr, tile_map_ptr] =
      get_tile_workspace(device_index, stream.stream(), max_row_tiles);

  auto err = mxfp_common::launch_dependent_kernel(
      use_pdl, prepare_moe_tiles_kernel<BM>, dim3(1), 256, 0, stream,
      expert_offsets.data_ptr<int64_t>(), num_experts,
      tile_count_ptr, tile_map_ptr, use_pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));

  auto fn = moe_pt_gemm<ElementOut, BM, BN, Stages, WarpM, WarpN, GroupSize, AlongM, MinBlocks>;
  struct SmemTag {};
  mxfp_common::configure_dynamic_smem<SmemTag, Bytes>(fn, device_index);

  auto ma = make_moe_tma_map_fp8(
      const_cast<void*>(activation.data_ptr()), total_rows, k, BM, 128);
  auto mw = make_moe_tma_map_fp6(
      const_cast<void*>(weight.data_ptr()), int64_t(num_experts) * n_cols, k, BN, 128);

  auto const* props = at::cuda::getDeviceProperties(device_index);
  int const sms = props->multiProcessorCount;
  int64_t const l2_bytes = static_cast<int64_t>(props->l2CacheSize);
  int const tiles_n = (n_cols + BN - 1) / BN;
  int const max_tiles = static_cast<int>(std::min<int64_t>(max_row_tiles * tiles_n, 1LL << 30));
  int const grid = std::max(1, std::min(max_tiles, sms * MinBlocks));
  bool const stream_a = int64_t(total_rows) * k > l2_bytes;
  // Only bypass L2 on output stores when output exceeds L2 capacity, since the
  // downstream MoE op (SiLU / reduce) immediately consumes output.
  bool const stream_out = int64_t(total_rows) * n_cols * 2 > l2_bytes;

  err = mxfp_common::launch_dependent_kernel(
      use_pdl, fn, dim3(grid), WarpM * WarpN * 32, Bytes, stream,
      activation_scales.data_ptr<uint8_t>(),
      weight_scales.data_ptr<uint8_t>(),
      scale_offsets.data_ptr<int64_t>(),
      tile_count_ptr, tile_map_ptr,
      reinterpret_cast<ElementOut*>(output.data_ptr()),
      n_cols, k, stream_a, stream_out, ma, mw, use_pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

void launch_moe_grouped(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl, int config_id);

void launch_moe_sb_direct_pre_pdl(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl);

}  // namespace mxfp6_w6a8_moe_grouped
