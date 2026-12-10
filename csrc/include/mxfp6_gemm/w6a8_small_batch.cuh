#pragma once
// Unified SM120 decode & small-batch W6A8 GEMM family (`w6a8_small_batch`).
// Computes D[M, N] = alpha * A8[M, K] @ W6[N, K]^T using transposed operand order:
//   - BM indexes weight (W6 E3M2) rows, loaded via TMA 16U6_ALIGN16B with adaptive L2
//     cache hints: EVICT_FIRST when gridDim.x == 1 (1 M-tile: cold weights read once,
//     avoiding L2 pollution) and EVICT_NORMAL when gridDim.x > 1 (weight reuse across M-tiles).
//   - BN indexes activation (A8 E4M3) rows, loaded via TMA UINT8 with EVICT_NORMAL
//     so warm activations stay resident in L2 across all weight CTAs.
//   - Multi-stage cp.async prefetches cold weight scales (SFB) and warm activation scales (SFA)
//     Stages-1 iterations ahead in parallel with TMA, hiding HBM scale latency.
//   - SM100_SU6_DU8x16_x4_LDSM_N unpacks b6x16_p32 weight tiles directly into registers.
//   - PTX block-scaled m16n8k32.e3m2.e4m3 MMA uses byte-selector (bid) on packed E8M0 scales.
//   - Supports intra-CTA WarpK and single-kernel deterministic inter-CTA SplitK (1, 2, 4)
//     with self-resetting per-(device, stream) L2-resident barriers (CUDA Graph + multi-stream safe).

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
#include "mxfp_common/pdl.cuh"

namespace mxfp6_w6a8_small_batch {

template <uint16_t Bid>
__device__ __forceinline__ void mma_m16n8k32_e3m2_e4m3(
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

template <class ElementOut>
__device__ __forceinline__ ElementOut cvt_f32_to_out(float v) {
  if constexpr (std::is_same_v<ElementOut, __nv_bfloat16>) {
    return __float2bfloat16_rn(v);
  } else {
    return __float2half_rn(v);
  }
}

__device__ __forceinline__ int sf_index(int r, int g, int k) {
  return (r / 128) * (k / 128) * 512 + (g / 4) * 512 + (r % 32) * 16 +
         ((r % 128) / 32) * 4 + (g % 4);
}

template <int BK, int Rows>
__device__ __forceinline__ int sm_index(int r, int c) {
  return (c / 128) * Rows * 128 + r * 128 + ((c % 128) ^ ((r % 8) * 16));
}

__device__ __forceinline__ void copy4(uint8_t* dst, const uint8_t* src, bool valid) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
               "r"(addr), "l"(src), "r"(valid ? 4 : 0));
}

template <int BM, int BN, int BK, int Warps>
__device__ __forceinline__ void prefetch_stage(
    uint8_t* sm,
    const uint8_t* sa,
    const uint8_t* sb,
    int pm, int pn, int start, int k_end, int m, int n, int k,
    uint64_t hint_w,
    CUtensorMap const* ma,
    CUtensorMap const* mb,
    uint64_t* barrier) {
  static_assert(BK % 128 == 0);
  constexpr uint32_t kTxBytes = static_cast<uint32_t>((BM * BK * 3) / 4 + BN * BK);
  constexpr uint64_t kHintA = uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  if (start < k_end) {
    if (threadIdx.x == 0) {
      cute::set_barrier_transaction_bytes(*barrier, kTxBytes);
      cute::SM90_TMA_LOAD_3D::copy(ma, barrier, hint_w, sm, 0, pm, start / 128);
      cute::SM90_TMA_LOAD_3D::copy(mb, barrier, kHintA, sm + BM * BK, 0, pn, start / 128);
    }
#pragma unroll
    for (int i = threadIdx.x; i < (BM + BN) * (BK / 128); i += Warps * 32) {
      int row = i / (BK / 128);
      int g = (i % (BK / 128)) * 4;
      bool is_a = row < BM;
      int r = is_a ? pm + row : pn + row - BM;
      bool valid = r < (is_a ? m : n) && start + g * 32 < k_end;
      const uint8_t* src = (is_a ? sa : sb) + (valid ? sf_index(r, start / 32 + g, k) : 0);
      copy4(sm + (BM + BN) * BK + row * (BK / 32) + g, src, valid);
    }
  }
  asm volatile("cp.async.commit_group;");
}

template <class ElementOut, int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, int SplitK = 1>
__global__ __launch_bounds__(Warps * 32) void gemm(
    const uint8_t* __restrict__ sa,
    const uint8_t* __restrict__ sb,
    ElementOut* __restrict__ out,
    float* __restrict__ split_partials,
    int* __restrict__ split_barriers,
    int m, int n, int k, float alpha,
    const __grid_constant__ CUtensorMap ma,
    const __grid_constant__ CUtensorMap mb,
    bool pdl) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  extern __shared__ __align__(1024) uint8_t storage[];
  __shared__ uint64_t barriers[Stages];
  __shared__ int is_last_split;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < Stages; ++i) cute::initialize_barrier(barriers[i]);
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

  const int pm = blockIdx.y * BM;
  const int pn = blockIdx.x * BN;
  // Adaptive L2 hint: stream cold weights (EVICT_FIRST) when read once (1 M-tile),
  // keep weights in L2 (EVICT_NORMAL) when reused across multiple M-tiles.
  const uint64_t hint_w = (gridDim.x == 1)
      ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
      : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  int k_begin = 0;
  int k_end = k;
  int kz = 0;
  if constexpr (SplitK > 1) {
    kz = blockIdx.z;
    int total_iters = (k + BK - 1) / BK;
    int iters_per_split = (total_iters + SplitK - 1) / SplitK;
    k_begin = min(k, kz * iters_per_split * BK);
    k_end = min(k, (kz + 1) * iters_per_split * BK);
  }

  const int lane = threadIdx.x & 31;
  const int warp = (threadIdx.x >> 5) % OutputWarps;
  const int wk = (threadIdx.x >> 5) / OutputWarps;
  const int wm = (warp % WarpM) * 16;
  const int wn = (warp / WarpM) * 8;
  const int row = lane >> 2;

  float accum[TM][TN][4] = {};
  mxfp_common::dependent_prologue(pdl);

#pragma unroll
  for (int s = 0; s < Stages - 1; ++s) {
    prefetch_stage<BM, BN, BK, Warps>(
        storage + s * StageBytes, sa, sb, pm, pn,
        k_begin + s * BK, k_end, m, n, k, hint_w, &ma, &mb, barriers + s);
  }

  for (int start = k_begin, it = 0; start < k_end; start += BK, ++it) {
    int current = it % Stages;
    int pf_stage = (it + Stages - 1) % Stages;
    prefetch_stage<BM, BN, BK, Warps>(
        storage + pf_stage * StageBytes, sa, sb, pm, pn,
        start + (Stages - 1) * BK, k_end, m, n, k, hint_w, &ma, &mb, barriers + pf_stage);
    asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1));
    cute::wait_barrier(barriers[current], (it / Stages) & 1);
    __syncthreads();

    const uint8_t* sm = storage + current * StageBytes;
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
          mma_m16n8k32_e3m2_e4m3<Bid>(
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

  asm volatile("cp.async.wait_group 0;");
  __syncthreads();

  constexpr int Rows = BN;
  constexpr int Cols = BM;
  constexpr int Stride = Cols + 8;

  if constexpr (SplitK == 1) {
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
            tile[c * Stride + r] = cvt_f32_to_out<ElementOut>(accum[i][j][v] * alpha);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = threadIdx.x; i < Rows * (Cols / 8); i += Warps * 32) {
        int r = i / (Cols / 8);
        int c = (i % (Cols / 8)) * 8;
        int gr = pn + r;
        int gc = pm + c;
        if (gr < n && gc + 7 < m) {
          *reinterpret_cast<uint4*>(out + int64_t(gr) * m + gc) =
              *reinterpret_cast<const uint4*>(tile + r * Stride + c);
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
        int gr = pn + r;
        int gc = pm + c;
        if (gr < n && gc + 7 < m) {
          alignas(16) ElementOut values[8];
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
#pragma unroll
            for (int split = 0; split < WarpK; ++split) {
              sum += partial[split * Rows * Stride + r * Stride + c + v];
            }
            values[v] = cvt_f32_to_out<ElementOut>(sum * alpha);
          }
          *reinterpret_cast<uint4*>(out + int64_t(gr) * m + gc) =
              *reinterpret_cast<const uint4*>(values);
        }
      }
    }
  } else {
    static_assert(WarpK * Rows * Stride * 4 <= StageBytes * Stages);
    auto* sm_partial = reinterpret_cast<float*>(storage);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          int r = wm + i * (16 * WarpM) + row + (v / 2) * 8;
          int c = wn + j * (8 * (OutputWarps / WarpM)) + (lane & 3) * 2 + (v & 1);
          sm_partial[wk * Rows * Stride + c * Stride + r] = accum[i][j][v];
        }
      }
    }
    __syncthreads();

    const int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
    constexpr int TileElems = Rows * Cols;
    float* dst_partial = split_partials + int64_t(tile_id * SplitK + kz) * TileElems;

#pragma unroll
    for (int i = threadIdx.x; i < Rows * (Cols / 4); i += Warps * 32) {
      int r = i / (Cols / 4);
      int c = (i % (Cols / 4)) * 4;
      float vals[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WarpK; ++w) {
          s += sm_partial[w * Rows * Stride + r * Stride + c + u];
        }
        vals[u] = s;
      }
      float4 v4{vals[0], vals[1], vals[2], vals[3]};
      *reinterpret_cast<float4*>(dst_partial + r * Cols + c) = v4;
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      int arrived = atomicAdd(&split_barriers[tile_id], 1);
      is_last_split = (arrived == SplitK - 1) ? 1 : 0;
    }
    __syncthreads();

    if (is_last_split) {
      if (threadIdx.x == 0) {
        split_barriers[tile_id] = 0;
      }
      float* base_partial = split_partials + int64_t(tile_id * SplitK) * TileElems;
#pragma unroll
      for (int i = threadIdx.x; i < Rows * (Cols / 8); i += Warps * 32) {
        int r = i / (Cols / 8);
        int c = (i % (Cols / 8)) * 8;
        int gr = pn + r;
        int gc = pm + c;
        if (gr < n && gc + 7 < m) {
          alignas(16) ElementOut values[8];
          float acc8[8] = {};
#pragma unroll
          for (int sp = 0; sp < SplitK; ++sp) {
            const float* src = base_partial + sp * TileElems + r * Cols + c;
            float4 a0 = *reinterpret_cast<const float4*>(src);
            float4 a1 = *reinterpret_cast<const float4*>(src + 4);
            acc8[0] += a0.x; acc8[1] += a0.y; acc8[2] += a0.z; acc8[3] += a0.w;
            acc8[4] += a1.x; acc8[5] += a1.y; acc8[6] += a1.z; acc8[7] += a1.w;
          }
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            values[v] = cvt_f32_to_out<ElementOut>(acc8[v] * alpha);
          }
          *reinterpret_cast<uint4*>(out + int64_t(gr) * m + gc) =
              *reinterpret_cast<const uint4*>(values);
        }
      }
    }
  }
#else
  asm volatile("trap;");
#endif
}

struct SplitKWorkspace {
  at::Tensor partials;
  at::Tensor barriers;
};

struct StreamKey {
  int device;
  uintptr_t stream;
  bool operator==(StreamKey const& o) const {
    return device == o.device && stream == o.stream;
  }
};

struct StreamKeyHash {
  size_t operator()(StreamKey const& k) const {
    return std::hash<int>{}(k.device) ^ (std::hash<uintptr_t>{}(k.stream) << 1);
  }
};

inline std::pair<float*, int*> get_splitk_workspace(
    int device_index, cudaStream_t stream, int64_t partial_floats, int64_t num_tiles) {
  static std::mutex mu;
  static std::unordered_map<StreamKey, SplitKWorkspace, StreamKeyHash> pool;
  StreamKey key{device_index, reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lock(mu);
  auto& ws = pool[key];
  auto opts = at::TensorOptions().device(at::kCUDA, device_index);
  if (!ws.partials.defined() || ws.partials.numel() < partial_floats) {
    int64_t alloc_floats = std::max<int64_t>(partial_floats, 4 * 1024 * 1024);
    ws.partials = at::empty({alloc_floats}, opts.dtype(at::kFloat));
  }
  if (!ws.barriers.defined() || ws.barriers.numel() < num_tiles) {
    int64_t alloc_tiles = std::max<int64_t>(num_tiles, 16384);
    ws.barriers = at::zeros({alloc_tiles}, opts.dtype(at::kInt));
  }
  return {ws.partials.data_ptr<float>(), ws.barriers.data_ptr<int>()};
}

inline CUtensorMap make_tma_map_fp6(void* ptr, int rows, int k, int tile_rows, int bk) {
  CUtensorMap map{};
  uint64_t dims[3] = {128, uint64_t(rows), uint64_t(k / 128)};
  uint64_t strides[2] = {uint64_t(k) * 3 / 4, 96};
  uint32_t box[3] = {128, uint32_t(tile_rows), uint32_t(bk / 128)};
  uint32_t est[3] = {1, 1, 1};
  CUresult st = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      &map, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, 3, ptr, dims, strides, box, est,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(st == CUDA_SUCCESS, "W6A8 FP6 TMA descriptor failed: ", int(st));
  return map;
}

inline CUtensorMap make_tma_map_fp8(void* ptr, int rows, int k, int tile_rows, int bk) {
  CUtensorMap map{};
  uint64_t dims[3] = {128, uint64_t(rows), uint64_t(k / 128)};
  uint64_t strides[2] = {uint64_t(k), 128};
  uint32_t box[3] = {128, uint32_t(tile_rows), uint32_t(bk / 128)};
  uint32_t est[3] = {1, 1, 1};
  CUresult st = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, ptr, dims, strides, box, est,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(st == CUDA_SUCCESS, "W6A8 FP8 TMA descriptor failed: ", int(st));
  return map;
}

template <class ElementOut, int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, int SplitK = 1>
void launch_typed(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    at::Tensor const& out,
    int64_t logical_m, int64_t logical_n, int64_t k,
    float alpha, int device_index, bool use_pdl) {
  int const m = static_cast<int>(logical_n);  // weight rows
  int const n = static_cast<int>(logical_m);  // activation rows
  int const ki = static_cast<int>(k);
  constexpr int Bytes = (((BM + BN) * (BK + BK / 32) + 1023) / 1024 * 1024) * Stages;
  static_assert(Bytes <= 99 * 1024, "w6a8_small_batch exceeds SM120 99 KiB smem limit");

  auto fn = gemm<ElementOut, BM, BN, BK, Stages, WarpM, Warps, WarpK, SplitK>;
  if constexpr (Bytes >= 48 * 1024) {
    auto err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  }
  auto ma = make_tma_map_fp6(b.data_ptr(), m, ki, BM, BK);
  auto mb = make_tma_map_fp8(a.data_ptr(), n, ki, BN, BK);
  int const grid_x = (n + BN - 1) / BN;
  int const grid_y = (m + BM - 1) / BM;
  auto stream = at::cuda::getCurrentCUDAStream(device_index);
  float* partials_ptr = nullptr;
  int* barriers_ptr = nullptr;
  if constexpr (SplitK > 1) {
    int64_t num_tiles = int64_t(grid_x) * int64_t(grid_y);
    int64_t partial_floats = num_tiles * SplitK * BM * BN;
    auto ws = get_splitk_workspace(device_index, stream.stream(), partial_floats, num_tiles);
    partials_ptr = ws.first;
    barriers_ptr = ws.second;
  }
  auto err = mxfp_common::launch_dependent_kernel(
      use_pdl, fn,
      dim3(grid_x, grid_y, SplitK),
      Warps * 32, Bytes, stream,
      static_cast<const uint8_t*>(sfb.data_ptr()),
      static_cast<const uint8_t*>(sfa.data_ptr()),
      reinterpret_cast<ElementOut*>(out.data_ptr()),
      partials_ptr, barriers_ptr,
      m, n, ki, alpha, ma, mb, use_pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

template <int BM, int BN, int BK, int Stages,
          int WarpM, int Warps, int WarpK = 1, int SplitK = 1>
at::Tensor launch(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    int64_t m, int64_t n, int64_t k,
    double alpha, int device_index, at::ScalarType out_dtype, bool use_pdl) {
  auto out = at::empty({m, n}, a.options().dtype(out_dtype));
  if (out_dtype == at::kBFloat16) {
    launch_typed<__nv_bfloat16, BM, BN, BK, Stages, WarpM, Warps, WarpK, SplitK>(
        a, b, sfa, sfb, out, m, n, k, static_cast<float>(alpha), device_index, use_pdl);
  } else {
    launch_typed<__half, BM, BN, BK, Stages, WarpM, Warps, WarpK, SplitK>(
        a, b, sfa, sfb, out, m, n, k, static_cast<float>(alpha), device_index, use_pdl);
  }
  return out;
}

at::Tensor launch_small_batch(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    int64_t m, int64_t n, int64_t k,
    double alpha, int device_index, at::ScalarType out_dtype,
    bool use_pdl, int64_t sub_config);

}  // namespace mxfp6_w6a8_small_batch
