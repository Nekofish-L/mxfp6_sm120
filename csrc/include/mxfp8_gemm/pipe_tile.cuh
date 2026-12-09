#pragma once
#include "mxfp8_gemm/pdl.cuh"
// High-throughput 8-warp (and 4-warp) SM120 MXFP8 GEMM family (`pipe_tile`).
// Covers 256x128, 128x256, 128x128, 64x128, 128x64, 64x64, and 32x128 tiles
// with BK=128 TMA swizzled loads, zero register spills, software-pipelined
// ldmatrix + block-scaled m16n8k32 MMA using PTX byte-selector (bid) on
// packed 32-bit E8M0 scale words, and a 128B-coalesced uint4 BF16 epilogue.
// Supports PDL, arbitrary M >= 1, N/K multiples of 128, and in-place CUDA Graph
// input/scale mutation without workspace allocation.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cuda_bf16.h>
#include "cute/arch/copy_sm75.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/cuda_host_adapter.hpp"
#include "mxfp8_gemm/validation.hpp"

namespace mxfp8_pipe_tile {

template <uint16_t Bid>
__device__ __forceinline__ void mma_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr uint16_t tid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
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

__device__ __forceinline__ int sm_offset128(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 4));
}

__device__ __forceinline__ int sf_slab_u32_idx(int r, int k_slab, int num_k_slabs) {
  return (((r >> 7) * num_k_slabs + k_slab) << 7) + ((r & 31) << 2) + ((r & 127) >> 5);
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

__device__ __forceinline__ void tma_bulk_g2s(
    void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* bar) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(smem_addr), "l"(src_gmem), "r"(bytes), "r"(bar_addr)
      : "memory");
}

template <int GroupSize, bool AlongM>
__device__ __forceinline__ void decode_tile(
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

// CacheHintMode:
//   0 = A:EVICT_NORMAL, B:EVICT_NORMAL
//   1 = A:EVICT_NORMAL, B:EVICT_FIRST   (stream weights B without polluting L2)
//   2 = A:EVICT_FIRST,  B:EVICT_NORMAL  (stream activations A across tall M)
template <int BM, int BN, int Stages, int WarpM, int WarpN,
          int GroupSize, bool AlongM, bool Persistent, bool TmaScales,
          int CacheHintMode = 0>
__global__ __launch_bounds__(WarpM * WarpN * 32, 1)
void gemm(
    const uint8_t* __restrict__ sa_bytes,
    const uint8_t* __restrict__ sb_bytes,
    __nv_bfloat16* __restrict__ out,
    int m, int n, int k,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    bool pdl) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr int BK = 128;
  constexpr int Warps = WarpM * WarpN;
  constexpr int Threads = Warps * 32;
  constexpr int StageA = BM * BK;
  constexpr int StageB = BN * BK;
  constexpr int SfABlocks = (BM + 127) / 128;
  constexpr int SfBBlocks = (BN + 127) / 128;
  constexpr int StageSFA = TmaScales ? (SfABlocks * 512) : 0;
  constexpr int StageSFB = TmaScales ? (SfBBlocks * 512) : 0;
  constexpr int StageRaw = StageA + StageB + StageSFA + StageSFB;
  constexpr int StageBytes = (StageRaw + 1023) / 1024 * 1024;
  constexpr int WarpTileM = BM / WarpM;
  constexpr int WarpTileN = BN / WarpN;
  constexpr int TM = WarpTileM / 16;
  constexpr int TN = WarpTileN / 8;
  static_assert(WarpTileM % 16 == 0 && WarpTileN % 8 == 0);

  constexpr uint64_t HintA =
      (CacheHintMode == 2) ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
                           : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);
  constexpr uint64_t HintB =
      (CacheHintMode == 1) ? uint64_t(cute::TMA::CacheHintSm90::EVICT_FIRST)
                           : uint64_t(cute::TMA::CacheHintSm90::EVICT_NORMAL);

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t bar[Stages];

  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < Stages; ++s) mbarrier_init(&bar[s], 1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  mxfp8_runtime::dependent_prologue(pdl);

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

  const int tiles_m = (m + BM - 1) / BM;
  const int tiles_n = (n + BN - 1) / BN;
  const int total_tiles = tiles_m * tiles_n;
  const int num_k_slabs = k >> 7;
  const int m_sf_blocks = (m + 127) >> 7;
  const int n_sf_blocks = (n + 127) >> 7;

  const int start_tile = blockIdx.x;
  const int stride = Persistent ? gridDim.x : total_tiles;
  uint32_t bar_phase = 0;
  int global_stage = 0;

  auto issue_tma = [&](int s, int pm, int pn, int kt) {
    uint8_t* dst = smem + s * StageBytes;
    if constexpr (TmaScales) {
      mbarrier_expect_tx(&bar[s], StageA + StageB + StageSFA + StageSFB);
      cute::SM90_TMA_LOAD_3D::copy(&map_a, &bar[s], HintA, dst, 0, pm, kt);
      cute::SM90_TMA_LOAD_3D::copy(&map_b, &bar[s], HintB, dst + StageA, 0, pn, kt);
      int sfa_b0 = pm >> 7;
      int sfb_b0 = pn >> 7;
      uint8_t* dst_sfa = dst + StageA + StageB;
      uint8_t* dst_sfb = dst_sfa + StageSFA;
#pragma unroll
      for (int i = 0; i < SfABlocks; ++i) {
        int blk = min(sfa_b0 + i, m_sf_blocks - 1);
        tma_bulk_g2s(dst_sfa + i * 512, sa_bytes + (int64_t(blk) * num_k_slabs + kt) * 512, 512, &bar[s]);
      }
#pragma unroll
      for (int j = 0; j < SfBBlocks; ++j) {
        int blk = min(sfb_b0 + j, n_sf_blocks - 1);
        tma_bulk_g2s(dst_sfb + j * 512, sb_bytes + (int64_t(blk) * num_k_slabs + kt) * 512, 512, &bar[s]);
      }
    } else {
      mbarrier_expect_tx(&bar[s], StageA + StageB);
      cute::SM90_TMA_LOAD_3D::copy(&map_a, &bar[s], HintA, dst, 0, pm, kt);
      cute::SM90_TMA_LOAD_3D::copy(&map_b, &bar[s], HintB, dst + StageA, 0, pn, kt);
    }
  };

  for (int tile_idx = start_tile; tile_idx < total_tiles; tile_idx += stride) {
    int bm_idx, bn_idx;
    decode_tile<GroupSize, AlongM>(tile_idx, tiles_m, tiles_n, bm_idx, bn_idx);
    const int pm = bm_idx * BM;
    const int pn = bn_idx * BN;

    if (threadIdx.x == 0) {
      int ps = global_stage;
#pragma unroll
      for (int p = 0; p < Stages - 1; ++p) {
        if (p < num_k_slabs) {
          issue_tma(ps, pm, pn, p);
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

    uint32_t as_pack[TM], bs_pack[TN];
    uint32_t as_next[TM], bs_next[TN];
    const uint32_t* sa_u32 = reinterpret_cast<const uint32_t*>(sa_bytes);
    const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(sb_bytes);
    const uint32_t* sa_base[TM];
    const uint32_t* sb_base[TN];
    if constexpr (!TmaScales) {
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        int r = min(pm + wm + i * 16 + a_sf_row_off, m - 1);
        sa_base[i] = sa_u32 + sf_slab_u32_idx(r, 0, num_k_slabs);
        as_next[i] = __ldg(sa_base[i]);
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        int r = min(pn + wn + j * 8 + b_sf_row_off, n - 1);
        sb_base[j] = sb_u32 + sf_slab_u32_idx(r, 0, num_k_slabs);
        bs_next[j] = __ldg(sb_base[j]);
      }
    }

    const int pm_in_atom = pm & 127;
    const int pn_in_atom = pn & 127;

    for (int kt = 0; kt < num_k_slabs; ++kt) {
      int cur_s = global_stage;
      uint32_t cur_phase = bar_phase;
      int pf_kt = kt + Stages - 1;
      if (threadIdx.x == 0 && pf_kt < num_k_slabs) {
        int pf_s = cur_s + Stages - 1;
        if (pf_s >= Stages) pf_s -= Stages;
        issue_tma(pf_s, pm, pn, pf_kt);
      }

      // For 2-stage large tiles (TmaScales=false), keeping __ldg prefetch ahead
      // of mbarrier_wait matches our fastest steady-state schedule.
      if constexpr (!TmaScales) {
#pragma unroll
        for (int i = 0; i < TM; ++i) as_pack[i] = as_next[i];
#pragma unroll
        for (int j = 0; j < TN; ++j) bs_pack[j] = bs_next[j];
        int next_slab = kt + 1;
        if (next_slab < num_k_slabs) {
#pragma unroll
          for (int i = 0; i < TM; ++i) as_next[i] = __ldg(sa_base[i] + (next_slab << 7));
#pragma unroll
          for (int j = 0; j < TN; ++j) bs_next[j] = __ldg(sb_base[j] + (next_slab << 7));
        }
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
        cute::SM75_U32x2_LDSM_N::copy(*ptr, bv[buf][0], bv[buf][1]);
      };

      ld_a(0, 0);
      ld_b(0, 0, 0);

      if constexpr (TmaScales) {
        const uint32_t* sSFA = reinterpret_cast<const uint32_t*>(sB + StageB);
        const uint32_t* sSFB = reinterpret_cast<const uint32_t*>(sB + StageB + StageSFA);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          int r = pm_in_atom + wm + i * 16 + a_sf_row_off;
          as_pack[i] = sSFA[((r >> 7) << 7) + ((r & 31) << 2) + ((r & 127) >> 5)];
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          int r = pn_in_atom + wn + j * 8 + b_sf_row_off;
          bs_pack[j] = sSFB[((r >> 7) << 7) + ((r & 31) << 2) + ((r & 127) >> 5)];
        }
      }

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
            mma_m16n8k32<Bid>(c[0], c[1], c[2], c[3],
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

    constexpr int EpiRows = BM <= 128 ? BM : 128;
    constexpr int Stride = BN + 8;
    static_assert(EpiRows * Stride * 2 <= StageBytes * Stages);
    __nv_bfloat16* epi = reinterpret_cast<__nv_bfloat16*>(smem);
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
            *reinterpret_cast<__nv_bfloat162*>(epi + r0 * Stride + c) =
                __floats2bfloat162_rn(accum[i][j][0], accum[i][j][1]);
            *reinterpret_cast<__nv_bfloat162*>(epi + r1 * Stride + c) =
                __floats2bfloat162_rn(accum[i][j][2], accum[i][j][3]);
          }
        }
      }
      __syncthreads();
      constexpr int VecCols = BN / 8;
#pragma unroll
      for (int idx = threadIdx.x; idx < EpiRows * VecCols; idx += Threads) {
        int r = idx / VecCols;
        int c = (idx - r * VecCols) * 8;
        int gr = pm + r_lo + r;
        int gc = pn + c;
        if (gr < m && gc + 7 < n) {
          *reinterpret_cast<uint4*>(out + int64_t(gr) * n + gc) =
              *reinterpret_cast<const uint4*>(epi + r * Stride + c);
        }
      }
      if (Persistent || rc + 1 < RowChunks) {
        __syncthreads();
      }
    }
  }
#else
  asm volatile("trap;");
#endif
}

template <bool L256B>
CUtensorMap make_tma_map128(void* ptr, int rows, int k, int tile_rows) {
  CUtensorMap map{};
  uint64_t dims[3] = {128, uint64_t(rows), uint64_t(k / 128)};
  uint64_t strides[2] = {uint64_t(k), 128};
  uint32_t box[3] = {128, uint32_t(tile_rows), 1};
  uint32_t est[3] = {1, 1, 1};
  auto promo = L256B ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  CUresult st = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, ptr, dims, strides, box, est,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(st == CUDA_SUCCESS, "TMA descriptor failed: ", int(st));
  return map;
}

template <int BM, int BN, int Stages, int WarpM, int WarpN,
          int GroupSize, bool AlongM, bool Persistent, bool TmaScales,
          int CacheHintMode = 0>
void launch(at::Tensor const& a, at::Tensor const& b, at::Tensor const& sa,
            at::Tensor const& sb, at::Tensor const& out) {
  int m = a.size(0), n = b.size(0), k = a.size(1);
  constexpr int SfABlocks = (BM + 127) / 128;
  constexpr int SfBBlocks = (BN + 127) / 128;
  constexpr int StageRaw = (BM + BN) * 128 + (TmaScales ? (SfABlocks + SfBBlocks) * 512 : 0);
  constexpr int StageBytes = (StageRaw + 1023) / 1024 * 1024;
  constexpr int Bytes = StageBytes * Stages;
  static_assert(Bytes <= 99 * 1024, "pipe_tile exceeds SM120 99 KiB smem limit");
  auto fn = gemm<BM, BN, Stages, WarpM, WarpN, GroupSize, AlongM, Persistent, TmaScales, CacheHintMode>;
  if constexpr (Bytes >= 48 * 1024) {
    auto err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  }
  auto ma = make_tma_map128<TmaScales>(a.data_ptr(), m, k, BM);
  auto mb = make_tma_map128<TmaScales>(b.data_ptr(), n, k, BN);
  int total_tiles = ((m + BM - 1) / BM) * ((n + BN - 1) / BN);
  int sms = at::cuda::getDeviceProperties(a.get_device())->multiProcessorCount;
  int grid = Persistent ? min(total_tiles, sms) : total_tiles;
  auto stream = at::cuda::getCurrentCUDAStream(a.get_device());
  bool pdl = mxfp8_runtime::pdl_enabled();
  auto err = mxfp8_runtime::launch_dependent_kernel(
      pdl, fn, dim3(grid), WarpM * WarpN * 32, Bytes, stream,
      reinterpret_cast<const uint8_t*>(sa.data_ptr()),
      reinterpret_cast<const uint8_t*>(sb.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      m, n, k, ma, mb, pdl);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

void mm_out(at::Tensor const& a, at::Tensor const& b, at::Tensor const& sa,
            at::Tensor const& sb, at::Tensor const& out, int64_t config) {
  mxfp8_common::validate(a, b, sa, sb, out);
  c10::cuda::CUDAGuard guard(a.device());
#define RUN(ID, BM, BN, S, WM, WN, G, AM, P, TS, H) \
  case ID: launch<BM, BN, S, WM, WN, G, AM, P, TS, H>(a, b, sa, sb, out); break
  switch (config) {
    // 256x128x128 s2 (TmaScales=false, 96 KiB, 0 spills)
    RUN(0,  256, 128, 2, 4, 2, 8, false, true,  false, 0);
    RUN(1,  256, 128, 2, 4, 2, 8, false, false, false, 0);
    // 32x64x128 s4/s3 (4 warps, TmaScales=true, 52/39 KiB) for small-M/narrow-N 160-CTA waves
    RUN(2,   32,  64, 4, 2, 2, 4, false, false, true,  1);
    RUN(3,   32,  64, 3, 2, 2, 4, false, false, true,  1);
    // 128x256x128 s2 (TmaScales=false, 96 KiB, 0 spills)
    RUN(4,  128, 256, 2, 2, 4, 8, true,  false, false, 0);
    // 64x128x128 s4 (TmaScales=false, 96 KiB)
    RUN(5,   64, 128, 4, 4, 2, 4, false, false, false, 1);
    // 128x128x128 s3 2x4 balanced warp tile (TmaScales=false, 96 KiB)
    RUN(6,  128, 128, 3, 2, 4, 8, true,  false, false, 0);
    RUN(7,  128, 256, 2, 2, 4, 8, true,  false, false, 1);
    // 128x128x128 s2 (TmaScales=true, 66 KiB) & s3 non-persistent (TmaScales=false, 96 KiB)
    RUN(8,  128, 128, 2, 4, 2, 8, true,  false, true,  0);
    RUN(9,  128, 128, 3, 4, 2, 8, false, false, false, 0);
    RUN(10, 128, 128, 3, 4, 2, 8, true,  false, false, 0);
    RUN(11, 128, 128, 2, 4, 2, 8, true,  false, true,  1);
    RUN(12, 128, 128, 3, 2, 4, 8, false, false, false, 2);
    // 64x128x128 s3 (TmaScales=true, 75 KiB)
    RUN(13,  64, 128, 3, 4, 2, 4, false, false, true,  1);
    RUN(14,  64, 128, 3, 4, 2, 8, true,  false, true,  1);
    // 128x64x128 s4 (TmaScales=false, 96 KiB) & s3 H=1 (TmaScales=true, 75 KiB)
    RUN(15, 128,  64, 4, 4, 2, 4, false, false, false, 1);
    RUN(16, 128,  64, 3, 4, 2, 4, false, false, true,  1);
    // 128x64x128 s3 (TmaScales=true, 75 KiB)
    RUN(17, 128,  64, 3, 4, 2, 4, true,  false, true,  2);
    RUN(18, 128,  64, 3, 4, 2, 4, true,  false, true,  0);
    // 64x64x128 s5/s4 (TmaScales=true, 85/68 KiB)
    RUN(19,  64,  64, 5, 4, 2, 4, false, false, true,  0);
    RUN(20,  64,  64, 5, 4, 2, 4, true,  false, true,  2);
    RUN(21,  64,  64, 4, 4, 2, 4, false, false, true,  1);
    // 32x128x128 s4/s3 (TmaScales=true, 84/63 KiB, 4 warps)
    RUN(22,  32, 128, 4, 2, 2, 4, false, false, true,  1);
    RUN(23,  32, 128, 3, 2, 2, 4, false, false, true,  0);
    default: TORCH_CHECK(false, "Unknown pipe_tile configuration");
  }
#undef RUN
}

}  // namespace mxfp8_pipe_tile
