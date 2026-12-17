#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "cute/arch/mma_sm120.hpp"
#include "cutlass/arch/grid_dependency_control.h"
#include "cutlass/util/packed_stride.hpp"
#include "mxfp6_gemm/kernel_normal.hpp"
#include "mxfp6_gemm/kernel_swapped.hpp"

namespace {
using BFloat = __nv_bfloat16;
using Mma = cute::SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<
    cutlass::float_e3m2_t, cutlass::float_e4m3_t, float, cutlass::float_ue8m0_t, 32>;

constexpr int Hidden = 2048;
constexpr int Streams = 4;
constexpr int Input = Hidden * Streams;  // 8192
constexpr int Rank = 256;
constexpr unsigned Mask = 0xffffffffu;
constexpr uint8_t kUe8m0One = 0x7fu;

struct Weight {
  const uint4* values;     // [N/16, K/128, 3, 32 lanes]
  const unsigned* scales;  // [N/16, K/128, 16, 4] as uint32
};

__device__ __forceinline__ unsigned expand4(unsigned bits) {
  return (bits & 0x3fu) | ((bits << 2) & 0x3f00u) | ((bits << 4) & 0x3f0000u) |
         ((bits << 6) & 0x3f000000u);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.f / (1.f + __expf(-x));
}

// CUTLASS SM100/SM120 block-scaled 128x4 tiled UE8M0 scale offset for [M, K] (group_size=32).
__device__ __forceinline__ int cutlass_sf_offset(int row, int group, int k) {
  return (row / 128) * (k / 128) * 512 + (group / 4) * 512 + (row % 32) * 16 +
         ((row % 128) / 32) * 4 + (group % 4);
}

// Exact UE8M0 ceil rule + E4M3 quantization for one 32-lane warp (1 element/lane).
__device__ __forceinline__ uint8_t quantize_warp32(float x, uint8_t& scale) {
  // Nonnegative FP32 magnitudes have the same ordering as their bits.
  // Ignore NaNs as in the fmaxf tree, including the all-NaN scale floor.
  float mag = fmaxf(fabsf(x), 0.f);
  mag = __uint_as_float(__reduce_max_sync(Mask, __float_as_uint(mag)));
  float raw = fmaxf(mag * (1.f / 448.f), 1.e-30f);
  unsigned bits = (__float_as_uint(raw) + 0x007fffffu) & 0x7f800000u;
  scale = static_cast<uint8_t>(bits >> 23);
  return __nv_cvt_float_to_fp8(x / __uint_as_float(bits), __NV_SATFINITE, __NV_E4M3);
}

struct SlabRaw {
  unsigned a[4], b[4], c[4];
  unsigned scales;
  __device__ __forceinline__ void load(Weight w, int tile, int lane) {
    const uint4* data = w.values + tile * 96 + lane;
    uint4 lo = __ldg(data);
    uint4 mid = __ldg(data + 32);
    uint4 hi = __ldg(data + 64);
    a[0] = lo.x;  b[0] = lo.y;  c[0] = lo.z;
    a[1] = lo.w;  b[1] = mid.x; c[1] = mid.y;
    a[2] = mid.z; b[2] = mid.w; c[2] = hi.x;
    a[3] = hi.y;  b[3] = hi.z;  c[3] = hi.w;
    scales = __ldg(w.scales + tile * 16 + lane / 4 + (lane % 2) * 8);
  }
};

__device__ __forceinline__ void mma_apply(float (&acc)[4], unsigned w0, unsigned w1, unsigned w2,
                                          unsigned w3, uint2 x, uint8_t ws, uint8_t xs) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  Mma::fma(acc[0], acc[1], acc[2], acc[3], w0, w1, w2, w3, x.x, x.y, acc[0], acc[1], acc[2],
           acc[3], ws, xs);
#else
  asm volatile("trap;");
#endif
}

template <class Kernel, class... Args>
void launch_pdl(bool pdl, Kernel kernel, dim3 grid, int threads, size_t smem, cudaStream_t stream,
                Args... args) {
  if (!pdl) {
    kernel<<<grid, threads, smem, stream>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// ============================================================================
// Stage A1 (Small/Mid-M): combine_norm + quant_xn (logical scales, NO W_inject)
// Grid: (M * 4), Block: 256 (8 channels/thread; 4 threads = 32 elems = 1 group).
// ============================================================================
template <bool HasCombine, bool HasPrevInj, bool Pdl, bool EarlyDown = false>
__global__ void combine_norm_quant_small_kernel(
    const BFloat* res,
    const BFloat* prev_y,
    const BFloat* prev_inj,
    const BFloat* __restrict__ norm_w,
    BFloat* res_out,
    BFloat* xn_out,
    uint8_t* __restrict__ xn_fp8,
    uint8_t* __restrict__ xn_scales,
    float eps) {
  int bid = blockIdx.x;
  int t = bid / Streams;
  int s = bid % Streams;
  int tid = threadIdx.x;
  int lane = tid % 32;
  int warp = tid / 32;
  int c = tid * 8;

  uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + s * Hidden + c));
  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  // For a single 8-row tile the down projection can prefetch its first
  // weight slab now. It still waits before reading normalized activations.
  if constexpr (Pdl && EarlyDown) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
  uint4 r_raw = *reinterpret_cast<const uint4*>(res + (t * Streams + s) * Hidden + c);
  const BFloat* r_ptr = reinterpret_cast<const BFloat*>(&r_raw);
  BFloat r_bf[8];
  float r_f[8];
  if constexpr (HasCombine) {
    uint4 y_raw = *reinterpret_cast<const uint4*>(prev_y + t * Hidden + c);
    const BFloat* y_ptr = reinterpret_cast<const BFloat*>(&y_raw);
    float scale = 1.0f;
    if constexpr (HasPrevInj) scale = 2.0f * fast_sigmoid(float(prev_inj[t * Streams + s]) * 0.25f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      r_bf[j] = __float2bfloat16_rn(fmaf(scale, float(y_ptr[j]), float(r_ptr[j])));
      r_f[j] = float(r_bf[j]);
    }
    *reinterpret_cast<uint4*>(res_out + (t * Streams + s) * Hidden + c) =
        *reinterpret_cast<const uint4*>(r_bf);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      r_bf[j] = r_ptr[j];
      r_f[j] = float(r_bf[j]);
    }
  }

  float sq = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) sq = fmaf(r_f[j], r_f[j], sq);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(Mask, sq, d);
  __shared__ float s_sq[8];
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  float total_sq = (lane < 8) ? s_sq[lane] : 0.f;
#pragma unroll
  for (int d = 4; d > 0; d >>= 1) total_sq += __shfl_xor_sync(Mask, total_sq, d);
  total_sq = __shfl_sync(Mask, total_sq, 0);
  float rrms = rsqrtf(total_sq * (1.0f / Hidden) + eps);

  if constexpr (Pdl && !EarlyDown) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }

  const BFloat* nw_ptr = reinterpret_cast<const BFloat*>(&nw_raw);
  BFloat xn_bf[8];
  float xn_f[8];
  float mag = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float yv = r_f[j] * rrms;
    yv = fmaf(yv, float(nw_ptr[j]), yv);
    xn_bf[j] = __float2bfloat16_rn(yv);
    xn_f[j] = float(xn_bf[j]);
    mag = fmaxf(mag, fabsf(xn_f[j]));
  }
  *reinterpret_cast<uint4*>(xn_out + (t * Streams + s) * Hidden + c) =
      *reinterpret_cast<const uint4*>(xn_bf);

  mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 1));
  mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 2));
  unsigned bits =
      (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
  float inv = 1.f / __uint_as_float(bits);
  uint2 packed;
  uint16_t* pairs = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pairs[j] = __nv_cvt_float2_to_fp8x2(
        make_float2(xn_f[2 * j] * inv, xn_f[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(xn_fp8 + (t * Streams + s) * Hidden + c) = packed;
  if ((lane & 3) == 0) {
    xn_scales[t * (Input / 32) + s * (Hidden / 32) + (tid / 4)] = static_cast<uint8_t>(bits >> 23);
  }
}

// Post-norm standalone MXFP8 quantizer for qwen4_gr_decode (logical scales, PDL-enabled).
template <bool Pdl>
__global__ void quant_xn_logical_kernel(const BFloat* xn,
                                        uint8_t* xn_fp8,
                                        uint8_t* xn_scales) {
  int bid = blockIdx.x;
  int t = bid / Streams;
  int s = bid % Streams;
  int tid = threadIdx.x;
  int lane = tid % 32;
  int c = tid * 8;

  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  uint4 raw = *reinterpret_cast<const uint4*>(xn + (t * Streams + s) * Hidden + c);
  const BFloat* xp = reinterpret_cast<const BFloat*>(&raw);
  float xf[8], mag = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    xf[j] = float(xp[j]);
    mag = fmaxf(mag, fabsf(xf[j]));
  }
  if constexpr (Pdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
  mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 1));
  mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 2));
  unsigned bits =
      (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
  float inv = 1.f / __uint_as_float(bits);
  uint2 packed;
  uint16_t* pairs = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pairs[j] = __nv_cvt_float2_to_fp8x2(
        make_float2(xf[2 * j] * inv, xf[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(xn_fp8 + (t * Streams + s) * Hidden + c) = packed;
  if ((lane & 3) == 0) {
    xn_scales[t * (Input / 32) + s * (Hidden / 32) + (tid / 4)] = static_cast<uint8_t>(bits >> 23);
  }
}

// ============================================================================
// Stage A2 (Large-M): 4 CTAs/token combine_norm + packed quant_xn + inject partials
// ZERO register spill (8 BF16/thread), ZERO __threadfence()!
// ============================================================================
template <bool HasCombine, bool HasPrevInj, bool HasInject, bool Pdl, bool PeerReduced>
__device__ __forceinline__ void combine_norm_quant_inject_row(
    int t, int s, uint4 reduced,
    const BFloat* res,
    const BFloat* prev_y,
    const BFloat* prev_inj,
    const BFloat* __restrict__ norm_w,
    const BFloat* __restrict__ inj_w,
    BFloat* res_out,
    BFloat* xn_out,
    uint8_t* __restrict__ xn_fp8,
    uint8_t* __restrict__ xn_sf_packed,
    float* __restrict__ inj_f32,  // [M, Streams, Streams] partials
    float eps,
    int m) {
  int tid = threadIdx.x;
  int lane = tid % 32;
  int warp = tid / 32;
  int c = tid * 8;

  if (t == 0 && (lane & 3) == 0) {
    int padded_m = ((m + 127) / 128) * 128;
    int grp = s * 64 + (tid / 4);
    for (int r = m; r < padded_m; ++r) {
      xn_sf_packed[cutlass_sf_offset(r, grp, Input)] = kUe8m0One;
    }
  }

  uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + s * Hidden + c));
  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  uint4 r_raw = *reinterpret_cast<const uint4*>(res + (t * Streams + s) * Hidden + c);
  const BFloat* r_ptr = reinterpret_cast<const BFloat*>(&r_raw);
  BFloat r_bf[8];
  float r_f[8];
  if constexpr (HasCombine) {
    uint4 y_raw;
    if constexpr (PeerReduced)
      y_raw = reduced;
    else
      y_raw = *reinterpret_cast<const uint4*>(prev_y + t * Hidden + c);
    const BFloat* y_ptr = reinterpret_cast<const BFloat*>(&y_raw);
    float scale = 1.0f;
    if constexpr (HasPrevInj) scale = 2.0f * fast_sigmoid(float(prev_inj[t * Streams + s]) * 0.25f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      r_bf[j] = __float2bfloat16_rn(fmaf(scale, float(y_ptr[j]), float(r_ptr[j])));
      r_f[j] = float(r_bf[j]);
    }
    *reinterpret_cast<uint4*>(res_out + (t * Streams + s) * Hidden + c) =
        *reinterpret_cast<const uint4*>(r_bf);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      r_bf[j] = r_ptr[j];
      r_f[j] = float(r_bf[j]);
    }
  }

  float sq = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) sq = fmaf(r_f[j], r_f[j], sq);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(Mask, sq, d);
  __shared__ float squares[PeerReduced ? Streams : 1][8];
  auto& s_sq = squares[threadIdx.y];
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  float total_sq = (lane < 8) ? s_sq[lane] : 0.f;
#pragma unroll
  for (int d = 4; d > 0; d >>= 1) total_sq += __shfl_xor_sync(Mask, total_sq, d);
  total_sq = __shfl_sync(Mask, total_sq, 0);
  float rrms = rsqrtf(total_sq * (1.0f / Hidden) + eps);

  if constexpr (Pdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }

  const BFloat* nw_ptr = reinterpret_cast<const BFloat*>(&nw_raw);
  BFloat xn_bf[8];
  float xn_f[8];
  float mag = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float yv = r_f[j] * rrms;
    yv = fmaf(yv, float(nw_ptr[j]), yv);
    xn_bf[j] = __float2bfloat16_rn(yv);
    xn_f[j] = float(xn_bf[j]);
    mag = fmaxf(mag, fabsf(xn_f[j]));
  }
  *reinterpret_cast<uint4*>(xn_out + (t * Streams + s) * Hidden + c) =
      *reinterpret_cast<const uint4*>(xn_bf);

  mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 1));
  mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 2));
  unsigned bits =
      (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
  float inv = 1.f / __uint_as_float(bits);
  uint2 packed;
  uint16_t* pairs = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pairs[j] = __nv_cvt_float2_to_fp8x2(
        make_float2(xn_f[2 * j] * inv, xn_f[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(xn_fp8 + (t * Streams + s) * Hidden + c) = packed;
  if ((lane & 3) == 0) {
    int grp = s * 64 + (tid / 4);
    xn_sf_packed[cutlass_sf_offset(t, grp, Input)] = static_cast<uint8_t>(bits >> 23);
  }

  if constexpr (HasInject) {
    float dot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint4 iw_raw = __ldg(reinterpret_cast<const uint4*>(inj_w + b * Input + s * Hidden + c));
      const BFloat* iw_ptr = reinterpret_cast<const BFloat*>(&iw_raw);
#pragma unroll
      for (int j = 0; j < 8; ++j) dot[b] = fmaf(xn_f[j], float(iw_ptr[j]), dot[b]);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) dot[b] += __shfl_xor_sync(Mask, dot[b], d);
    }
    __shared__ float dots[PeerReduced ? Streams : 1][8][4];
    auto& s_inj = dots[threadIdx.y];
    if (lane == 0) {
#pragma unroll
      for (int b = 0; b < 4; ++b) s_inj[warp][b] = dot[b];
    }
    __syncthreads();
    if (warp == 0 && lane < 4) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_inj[w][lane];
      inj_f32[(t * Streams + s) * Streams + lane] = sum;
    }
  }
}

template <bool HasCombine, bool HasPrevInj, bool HasInject, bool Pdl>
__global__ void combine_norm_quant_inject_4cta_kernel(
    const BFloat* res,
    const BFloat* prev_y,
    const BFloat* prev_inj,
    const BFloat* __restrict__ norm_w,
    const BFloat* __restrict__ inj_w,
    BFloat* res_out,
    BFloat* xn_out,
    uint8_t* __restrict__ xn_fp8,
    uint8_t* __restrict__ xn_sf_packed,
    float* __restrict__ inj_f32,  // [M, Streams, Streams] partials
    float eps,
    int m) {
  combine_norm_quant_inject_row<HasCombine, HasPrevInj, HasInject, Pdl, false>(
      blockIdx.x / Streams, blockIdx.x % Streams, uint4{},
      res, prev_y, prev_inj, norm_w, inj_w, res_out, xn_out, xn_fp8, xn_sf_packed,
      inj_f32, eps, m);
}

constexpr int kTp2Blocks = 96;
constexpr int kTp2Rows = 1024;

// Each BF16 lane encodes its own readiness. Publish -0 for +0, reserving +0
// for empty slots. Both peers must run identical calls on one ordered stream.
__device__ __forceinline__ unsigned encode_lane_pair(unsigned word) {
  if (!(word & 0xffffu)) word |= 0x8000u;
  if (!(word >> 16)) word |= 0x80000000u;
  return word;
}

__device__ __forceinline__ bool pair_ready(unsigned word) {
  return (word & 0xffffu) && (word >> 16);
}

__device__ __forceinline__ void publish(uint4* slot, uint4 value) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::
      "l"(slot), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}

__device__ __forceinline__ uint4 receive(const uint4* slot) {
  uint4 v;
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" :
        "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(slot) : "memory");
  } while (!(pair_ready(v.x) && pair_ready(v.y) && pair_ready(v.z) && pair_ready(v.w)));
  return v;
}

__device__ __forceinline__ unsigned add_pair(unsigned a, unsigned b) {
  unsigned c;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
  return c;
}

__global__ void tp2_combine_norm_quant_inject(
    uint4* local, uint4* peer, unsigned* epochs,
    const BFloat* res,
    const BFloat* prev_y,
    const BFloat* prev_inj,
    const BFloat* __restrict__ norm_w,
    const BFloat* __restrict__ inj_w,
    BFloat* res_out,
    BFloat* xn_out,
    uint8_t* __restrict__ xn_fp8,
    uint8_t* __restrict__ xn_sf_packed,
    float* __restrict__ inj_f32,  // [M, Streams, Streams] partials
    float eps,
    int m) {
  constexpr int lanes = Hidden / 8;
  __shared__ uint4 reduced[lanes];
  __shared__ unsigned bank;
  if (threadIdx.x == 0 && threadIdx.y == 0)
    bank = (epochs[blockIdx.x]++) & 1;
  __syncthreads();
  for (int t = blockIdx.x; t < m; t += gridDim.x) {
    if (threadIdx.y == 0) {
      int idx = t * lanes + threadIdx.x;
      int slot = bank * kTp2Rows * lanes + idx;
      uint4 a = reinterpret_cast<const uint4*>(prev_y)[idx];
      publish(peer + slot, make_uint4(encode_lane_pair(a.x), encode_lane_pair(a.y),
                                     encode_lane_pair(a.z), encode_lane_pair(a.w)));
      uint4 b = receive(local + slot);
      reduced[threadIdx.x] = make_uint4(add_pair(a.x, b.x), add_pair(a.y, b.y),
                                        add_pair(a.z, b.z), add_pair(a.w, b.w));
      publish(local + slot, uint4{});
    }
    __syncthreads();
    combine_norm_quant_inject_row<true, true, true, false, true>(
        t, threadIdx.y, reduced[threadIdx.x], res, prev_y, prev_inj, norm_w, inj_w,
        res_out, xn_out, xn_fp8, xn_sf_packed, inj_f32, eps, m);
    __syncthreads();
  }
}

// ============================================================================
// Stage B (Small/Mid-M): L1-Direct Split-K Down + Tensor-Core m16n8k16 BF16 Inject
// + Last-CTA Atomic Reduction + SiLU + MXFP8(h) Quantization!
// Supports PackedHSf=true so Hybrid Mid-M (M=128..256) feeds CUTLASS TMA Up directly!
// ============================================================================
template <int TileM, int Splits, int WarpsK, bool HasInject, bool PackedHSf, bool Pdl>
__global__ void down_smallm_mma_inj_kernel(
    const uint8_t* xn_fp8,
    const uint8_t* xn_scales,
    const BFloat* xn_bf16,
    Weight down,
    const BFloat* __restrict__ inj_w,
    float* __restrict__ partials,
    int* __restrict__ counters,
    float* __restrict__ inj_partials,
    int* __restrict__ inj_counters,
    uint8_t* h_fp8,
    uint8_t* h_scales,
    BFloat* inj_logits,
    int m) {
  static_assert(TileM == 8 || TileM == 16);
  constexpr int TokenGroups = TileM / 8;
  constexpr int WarpsN = 2;
  constexpr int NumWarps = WarpsN * WarpsK;
  constexpr int KChunk = Input / Splits;
  constexpr int SlabsPerWarpK = KChunk / (128 * WarpsK);
  constexpr int SlabsPerK = Input / 128;

  int tid = threadIdx.x;
  int lane = tid % 32;
  int warp = tid / 32;
  int bid = blockIdx.x;
  int m_tile = blockIdx.y;
  int m_base = m_tile * TileM;

  constexpr int DownBlocks = 8 * Splits;
  constexpr int InjBlocks = 8;

  if constexpr (HasInject) {
    if (bid >= DownBlocks) {
      constexpr int TotalInjSplits = InjBlocks * NumWarps;
      constexpr int InjK = Input / TotalInjSplits;
      int split_id = (bid - DownBlocks) * NumWarps + warp;
      int k_base = split_id * InjK;
      int row = m_base + (lane >> 2);
      int branch = lane >> 2;

      if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

      float acc[4] = {};
#pragma unroll
      for (int k = 0; k < InjK; k += 16) {
        int col = k_base + k + (lane & 3) * 2;
        unsigned a[4] = {}, b[2] = {};
        if (row < m) {
          const auto* ptr = xn_bf16 + row * Input + col;
          a[0] = *reinterpret_cast<const unsigned*>(ptr);
          a[2] = *reinterpret_cast<const unsigned*>(ptr + 8);
        }
        if constexpr (TileM == 16) {
          if (row + 8 < m) {
            const auto* ptr = xn_bf16 + (row + 8) * Input + col;
            a[1] = *reinterpret_cast<const unsigned*>(ptr);
            a[3] = *reinterpret_cast<const unsigned*>(ptr + 8);
          }
        }
        if (branch < Streams) {
          const auto* ptr = inj_w + branch * Input + col;
          b[0] = *reinterpret_cast<const unsigned*>(ptr);
          b[1] = *reinterpret_cast<const unsigned*>(ptr + 8);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      }

      __shared__ float s_inj[NumWarps][TileM][4];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        int r_local = (lane >> 2) + (v >> 1) * 8;
        int c_b = (lane & 3) * 2 + (v & 1);
        if (r_local < TileM && c_b < Streams) s_inj[warp][r_local][c_b] = acc[v];
      }
      __syncthreads();

      int inj_blk = bid - DownBlocks;
      if (tid < TileM * 4) {
        int r_local = tid / 4;
        int c_b = tid % 4;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < NumWarps; ++w) sum += s_inj[w][r_local][c_b];
        inj_partials[((m_tile * InjBlocks + inj_blk) * TileM + r_local) * 4 + c_b] = sum;
      }
      __syncthreads();
      __threadfence();

      __shared__ int is_last_inj;
      if (tid == 0) {
        int done = atomicAdd(&inj_counters[m_tile], 1) + 1;
        is_last_inj = (done == InjBlocks);
        if (is_last_inj) inj_counters[m_tile] = 0;
      }
      __syncthreads();

      if (is_last_inj && tid < TileM * 4) {
        int r_local = tid / 4;
        int c_b = tid % 4;
        int row_g = m_base + r_local;
        if (row_g < m) {
          float tot = 0.f;
#pragma unroll
          for (int b2 = 0; b2 < InjBlocks; ++b2)
            tot += __ldcg(&inj_partials[((m_tile * InjBlocks + b2) * TileM + r_local) * 4 + c_b]);
          inj_logits[row_g * 4 + c_b] = __float2bfloat16_rn(tot);
        }
      }
      return;
    }
  }

  int n_tile = bid % 8;
  int split = bid / 8;
  int wn = warp % WarpsN;
  int wk = warp / WarpsN;
  int out_n16 = n_tile * 2 + wn;
  int k_slab_base = split * (KChunk / 128);

  if constexpr (PackedHSf) {
    if (m_tile == 0 && split == 0) {
      int padded_m = ((m + 127) / 128) * 128;
      for (int r = m + tid; r < padded_m; r += NumWarps * 32) {
        h_scales[cutlass_sf_offset(r, n_tile, Rank)] = kUe8m0One;
      }
    }
  }

  SlabRaw cur_slab;
  cur_slab.load(down, out_n16 * SlabsPerK + k_slab_base + wk, lane);
  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  float acc[TokenGroups][4] = {};

#pragma unroll
  for (int it = 0; it < SlabsPerWarpK; ++it) {
    int slab_idx = k_slab_base + it * WarpsK + wk;
    SlabRaw next_slab;
    if (it + 1 < SlabsPerWarpK) {
      next_slab.load(down, out_n16 * SlabsPerK + k_slab_base + (it + 1) * WarpsK + wk, lane);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned w0 = expand4(cur_slab.a[j]);
      unsigned w1 = expand4(__funnelshift_r(cur_slab.a[j], cur_slab.b[j], 24));
      unsigned w2 = expand4(__funnelshift_r(cur_slab.b[j], cur_slab.c[j], 16));
      unsigned w3 = expand4(cur_slab.c[j] >> 8);
      uint8_t ws = static_cast<uint8_t>(cur_slab.scales >> (8 * j));
      int k_off = slab_idx * 128 + j * 32 + (lane & 3) * 8;
      int sc_off = slab_idx * 4 + j;
#pragma unroll
      for (int tg = 0; tg < TokenGroups; ++tg) {
        int r = m_base + tg * 8 + (lane >> 2);
        uint2 x = {};
        uint8_t xs = kUe8m0One;
        if (r < m) {
          x = *reinterpret_cast<const uint2*>(xn_fp8 + r * Input + k_off);
          xs = xn_scales[r * (Input / 32) + sc_off];
        }
        mma_apply(acc[tg], w0, w1, w2, w3, x, ws, xs);
      }
    }
    if (it + 1 < SlabsPerWarpK) cur_slab = next_slab;
  }

  __shared__ float s_red[WarpsK][TileM][32];
#pragma unroll
  for (int tg = 0; tg < TokenGroups; ++tg) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      int r = tg * 8 + (lane & 3) * 2 + (v & 1);
      int c = wn * 16 + (lane >> 2) + (v >> 1) * 8;
      s_red[wk][r][c] = acc[tg][v];
    }
  }
  __syncthreads();

  int tile_idx = m_tile * 8 + n_tile;
  float* dst = partials + ((size_t)tile_idx * Splits + split) * TileM * 32;
  for (int r = warp; r < TileM; r += NumWarps) {
    float sum = 0.f;
#pragma unroll
    for (int wki = 0; wki < WarpsK; ++wki) sum += s_red[wki][r][lane];
    dst[r * 32 + lane] = sum;
  }
  __syncthreads();
  __threadfence();

  __shared__ int is_last;
  if (tid == 0) {
    int done = atomicAdd(&counters[tile_idx], 1) + 1;
    is_last = (done == Splits);
    if (is_last) {
      counters[tile_idx] = 0;
      if constexpr (Pdl) cutlass::arch::launch_dependent_grids();
    }
  }
  __syncthreads();

  if (is_last) {
    const float* base_p = partials + (size_t)tile_idx * Splits * TileM * 32;
    for (int r = warp; r < TileM; r += NumWarps) {
      int row = m_base + r;
      if (row < m) {
        float sum = 0.f;
#pragma unroll
        for (int sp = 0; sp < Splits; ++sp) sum += __ldcg(&base_p[(size_t)sp * TileM * 32 + r * 32 + lane]);
        float z = float(__float2bfloat16_rn(sum)) * 0.25f;
        float h = float(__float2bfloat16_rn(z * fast_sigmoid(z)));
        uint8_t sc;
        uint8_t q = quantize_warp32(h, sc);
        h_fp8[row * Rank + n_tile * 32 + lane] = q;
        if (lane == 0) {
          if constexpr (PackedHSf) h_scales[cutlass_sf_offset(row, n_tile, Rank)] = sc;
          else                     h_scales[row * (Rank / 32) + n_tile] = sc;
        }
      }
    }
  }
}

// ============================================================================
// Stage C (Small/Mid-M): Stream-Interleaved W_up + Gate Mix + Downstream MXFP8 Quant
// + Optional Fused B7 shared_expert_gate [1, 2048]!
// ============================================================================
template <int TileM, bool EmitMxfp8, bool FuseSeGate, bool Pdl>
__global__ void up_smallm_l1_kernel(
    const uint8_t* h_fp8,
    const uint8_t* h_scales,
    const BFloat* __restrict__ xn,
    Weight up_interleaved,
    const BFloat* __restrict__ se_gate_w,
    BFloat* __restrict__ x_mix,
    uint8_t* x_mix_fp8,
    uint8_t* x_mix_sf,
    float* __restrict__ se_partials,  // [M, 64]
    int* __restrict__ se_counters,    // [M], self-resetting
    BFloat* __restrict__ se_out,      // [M, 1]
    int m) {
  static_assert(TileM == 8 || TileM == 16);
  constexpr int TokenGroups = TileM / 8;
  constexpr int TileD = 32;
  constexpr int Threads = 256;

  int tid = threadIdx.x;
  int lane = tid % 32;
  int warp = tid / 32;
  int d_tile = blockIdx.x;  // 0..63
  int m_tile = blockIdx.y;
  int m_base = m_tile * TileM;
  int c_base = d_tile * TileD;

  int up_tile_idx = (c_base / 4) + warp;
  SlabRaw slab0, slab1;
  slab0.load(up_interleaved, up_tile_idx * 2 + 0, lane);
  slab1.load(up_interleaved, up_tile_idx * 2 + 1, lane);

  if constexpr (EmitMxfp8) {
    if (m_tile == 0) {
      int padded_m = ((m + 127) / 128) * 128;
      for (int r = m + tid; r < padded_m; r += Threads) {
        x_mix_sf[cutlass_sf_offset(r, d_tile, Hidden)] = kUe8m0One;
      }
    }
  }

  __shared__ BFloat s_xn[Streams][TileM][TileD];
  constexpr int total_xn_u4 = Streams * TileM * 4;
  for (int i = tid; i < total_xn_u4; i += Threads) {
    int cu4 = i & 3;
    int tmp = i >> 2;
    int r = tmp % TileM;
    int s = tmp / TileM;
    uint4 v = {};
    if (m_base + r < m) {
      v = __ldg(reinterpret_cast<const uint4*>(xn + ((m_base + r) * Streams + s) * Hidden + c_base +
                                               cu4 * 8));
    }
    *reinterpret_cast<uint4*>(&s_xn[s][r][cu4 * 8]) = v;
  }

  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  float acc[TokenGroups][4] = {};

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned w0 = expand4(slab0.a[j]);
    unsigned w1 = expand4(__funnelshift_r(slab0.a[j], slab0.b[j], 24));
    unsigned w2 = expand4(__funnelshift_r(slab0.b[j], slab0.c[j], 16));
    unsigned w3 = expand4(slab0.c[j] >> 8);
    uint8_t ws = static_cast<uint8_t>(slab0.scales >> (8 * j));
#pragma unroll
    for (int tg = 0; tg < TokenGroups; ++tg) {
      int r = min(m_base + tg * 8 + (lane >> 2), m - 1);
      uint2 x = *reinterpret_cast<const uint2*>(h_fp8 + r * Rank + j * 32 + (lane & 3) * 8);
      uint8_t xs = h_scales[r * 8 + j];
      mma_apply(acc[tg], w0, w1, w2, w3, x, ws, xs);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned w0 = expand4(slab1.a[j]);
    unsigned w1 = expand4(__funnelshift_r(slab1.a[j], slab1.b[j], 24));
    unsigned w2 = expand4(__funnelshift_r(slab1.b[j], slab1.c[j], 16));
    unsigned w3 = expand4(slab1.c[j] >> 8);
    uint8_t ws = static_cast<uint8_t>(slab1.scales >> (8 * j));
#pragma unroll
    for (int tg = 0; tg < TokenGroups; ++tg) {
      int r = min(m_base + tg * 8 + (lane >> 2), m - 1);
      uint2 x = *reinterpret_cast<const uint2*>(h_fp8 + r * Rank + 128 + j * 32 + (lane & 3) * 8);
      uint8_t xs = h_scales[r * 8 + 4 + j];
      mma_apply(acc[tg], w0, w1, w2, w3, x, ws, xs);
    }
  }

  if constexpr (Pdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }

  __syncthreads();
  // For the two-group tile, bypass the shared transpose when no
  // downstream consumer needs a full 32-channel quantization group.
  constexpr bool Direct = TileM == 16 && !EmitMxfp8 && !FuseSeGate;
  __shared__ BFloat s_mix[TileM][TileD];
  int g = lane >> 2;
  int s = g & 3;
  int dc_lo = warp * 4 + (g >> 2);
  int dc_hi = dc_lo + 2;
  int tok_off = (lane & 3) * 2;

#pragma unroll
  for (int tg = 0; tg < TokenGroups; ++tg) {
    int r0 = tg * 8 + tok_off;
    int r1 = r0 + 1;
    float p0 = fast_sigmoid(float(__float2bfloat16_rn(acc[tg][0]))) * float(s_xn[s][r0][dc_lo]);
    float p1 = fast_sigmoid(float(__float2bfloat16_rn(acc[tg][1]))) * float(s_xn[s][r1][dc_lo]);
    float p2 = fast_sigmoid(float(__float2bfloat16_rn(acc[tg][2]))) * float(s_xn[s][r0][dc_hi]);
    float p3 = fast_sigmoid(float(__float2bfloat16_rn(acc[tg][3]))) * float(s_xn[s][r1][dc_hi]);
    p0 += __shfl_xor_sync(Mask, p0, 4); p0 += __shfl_xor_sync(Mask, p0, 8);
    p1 += __shfl_xor_sync(Mask, p1, 4); p1 += __shfl_xor_sync(Mask, p1, 8);
    p2 += __shfl_xor_sync(Mask, p2, 4); p2 += __shfl_xor_sync(Mask, p2, 8);
    p3 += __shfl_xor_sync(Mask, p3, 4); p3 += __shfl_xor_sync(Mask, p3, 8);
    if constexpr (Direct) {
      if (s == 0) {
        auto* dst = x_mix + m_base * Hidden + c_base;
        if (m_base + r0 < m) {
          dst[r0 * Hidden + dc_lo] = __float2bfloat16_rn(p0 * 0.25f);
          dst[r0 * Hidden + dc_hi] = __float2bfloat16_rn(p2 * 0.25f);
        }
        if (m_base + r1 < m) {
          dst[r1 * Hidden + dc_lo] = __float2bfloat16_rn(p1 * 0.25f);
          dst[r1 * Hidden + dc_hi] = __float2bfloat16_rn(p3 * 0.25f);
        }
      }
    } else if (s == 0) {
      s_mix[r0][dc_lo] = __float2bfloat16_rn(p0 * 0.25f);
      s_mix[r1][dc_lo] = __float2bfloat16_rn(p1 * 0.25f);
      s_mix[r0][dc_hi] = __float2bfloat16_rn(p2 * 0.25f);
      s_mix[r1][dc_hi] = __float2bfloat16_rn(p3 * 0.25f);
    }
  }
  if constexpr (Direct) return;
  __syncthreads();

  int r = tid / 4;
  int t_in_grp = tid & 3;
  if (r < TileM && m_base + r < m) {
    int row = m_base + r;
    uint4 mv = *reinterpret_cast<const uint4*>(&s_mix[r][t_in_grp * 8]);
    *reinterpret_cast<uint4*>(x_mix + row * Hidden + c_base + t_in_grp * 8) = mv;
    if constexpr (EmitMxfp8 || FuseSeGate) {
      const BFloat* mp = reinterpret_cast<const BFloat*>(&mv);
      float vf[8], mag = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        vf[j] = float(mp[j]);
        mag = fmaxf(mag, fabsf(vf[j]));
      }
      unsigned grp_mask = 0xfu << (lane & ~3);
      if constexpr (EmitMxfp8) {
        mag = fmaxf(mag, __shfl_xor_sync(grp_mask, mag, 1));
        mag = fmaxf(mag, __shfl_xor_sync(grp_mask, mag, 2));
        unsigned bits =
            (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
        float inv = 1.f / __uint_as_float(bits);
        uint2 q8;
        uint16_t* qp = reinterpret_cast<uint16_t*>(&q8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          qp[j] = __nv_cvt_float2_to_fp8x2(
              make_float2(vf[2 * j] * inv, vf[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(x_mix_fp8 + row * Hidden + c_base + t_in_grp * 8) = q8;
        if (t_in_grp == 0) {
          x_mix_sf[cutlass_sf_offset(row, d_tile, Hidden)] = static_cast<uint8_t>(bits >> 23);
        }
      }
      if constexpr (FuseSeGate) {
        uint4 sw = __ldg(reinterpret_cast<const uint4*>(se_gate_w + c_base + t_in_grp * 8));
        const BFloat* sp = reinterpret_cast<const BFloat*>(&sw);
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(vf[j], float(sp[j]), dot);
        dot += __shfl_xor_sync(grp_mask, dot, 1);
        dot += __shfl_xor_sync(grp_mask, dot, 2);
        if (t_in_grp == 0) {
          se_partials[row * 64 + d_tile] = dot;
        }
      }
    }
  }
  if constexpr (FuseSeGate) {
    __syncthreads();
    __threadfence();
    __shared__ int is_last_se;
    if (tid == 0) {
      int done = atomicAdd(&se_counters[m_tile], 1) + 1;
      is_last_se = (done == 64);
      if (is_last_se) se_counters[m_tile] = 0;
    }
    __syncthreads();
    if (is_last_se) {
      for (int rr = warp; rr < TileM; rr += 8) {
        int row = m_base + rr;
        if (row < m) {
          // 32 lanes sum 64 partials (2 per lane) in deterministic L2-coherent order
          float s0 = __ldcg(&se_partials[row * 64 + lane * 2]) +
                     __ldcg(&se_partials[row * 64 + lane * 2 + 1]);
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) s0 += __shfl_xor_sync(Mask, s0, d);
          if (lane == 0) se_out[row] = __float2bfloat16_rn(s0);
        }
      }
    }
  }
}

// ============================================================================
// Cooperative 1-Launch Mega-Fused GR (M = 1..8, exposed for schedule="1launch")
// ============================================================================
template <bool HasCombine, bool HasPrevInj, bool HasInject, bool EmitMxfp8>
__global__ void mega_1launch_gr_kernel(
    const BFloat* __restrict__ res,
    const BFloat* __restrict__ prev_y,
    const BFloat* __restrict__ prev_inj,
    const BFloat* __restrict__ norm_w,
    Weight down,
    Weight up_interleaved,
    const BFloat* __restrict__ inj_w,
    BFloat* __restrict__ res_out,
    BFloat* __restrict__ xn_buf,
    uint8_t* __restrict__ xn_fp8,
    uint8_t* __restrict__ xn_scales,
    float* __restrict__ partials,
    float* __restrict__ inj_partials,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ h_scales,
    BFloat* __restrict__ x_mix,
    uint8_t* __restrict__ x_mix_fp8,
    uint8_t* __restrict__ x_mix_sf,
    BFloat* __restrict__ inj_logits,
    float eps,
    int m) {
  auto grid = cooperative_groups::this_grid();
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  int lane = tid % 32;
  int warp = tid / 32;

  if (bid < m * Streams) {
    int t = bid / Streams;
    int s = bid % Streams;
    int c = tid * 16;
    BFloat r_bf[16];
    float r_f[16], sq = 0.f;
    float scale = 1.0f;
    if constexpr (HasCombine && HasPrevInj) scale = 2.0f * fast_sigmoid(float(prev_inj[t * Streams + s]) * 0.25f);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 r_raw = *reinterpret_cast<const uint4*>(res + (t * Streams + s) * Hidden + c + u * 8);
      const BFloat* rp = reinterpret_cast<const BFloat*>(&r_raw);
      if constexpr (HasCombine) {
        uint4 y_raw = __ldg(reinterpret_cast<const uint4*>(prev_y + t * Hidden + c + u * 8));
        const BFloat* yp = reinterpret_cast<const BFloat*>(&y_raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          r_bf[u * 8 + j] = __float2bfloat16_rn(fmaf(scale, float(yp[j]), float(rp[j])));
          r_f[u * 8 + j] = float(r_bf[u * 8 + j]);
          sq = fmaf(r_f[u * 8 + j], r_f[u * 8 + j], sq);
        }
        *reinterpret_cast<uint4*>(res_out + (t * Streams + s) * Hidden + c + u * 8) =
            *reinterpret_cast<const uint4*>(&r_bf[u * 8]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          r_bf[u * 8 + j] = rp[j];
          r_f[u * 8 + j] = float(rp[j]);
          sq = fmaf(r_f[u * 8 + j], r_f[u * 8 + j], sq);
        }
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(Mask, sq, d);
    __shared__ float s_sq[4];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    float tot = (lane < 4) ? s_sq[lane] : 0.f;
    tot += __shfl_xor_sync(Mask, tot, 2);
    tot += __shfl_xor_sync(Mask, tot, 1);
    tot = __shfl_sync(Mask, tot, 0);
    float rrms = rsqrtf(tot * (1.0f / Hidden) + eps);

    float xn_f[16], mag = 0.f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 nw = __ldg(reinterpret_cast<const uint4*>(norm_w + s * Hidden + c + u * 8));
      const BFloat* nwp = reinterpret_cast<const BFloat*>(&nw);
      BFloat ob[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float yv = r_f[u * 8 + j] * rrms;
        yv = fmaf(yv, float(nwp[j]), yv);
        ob[j] = __float2bfloat16_rn(yv);
        xn_f[u * 8 + j] = float(ob[j]);
        mag = fmaxf(mag, fabsf(xn_f[u * 8 + j]));
      }
      *reinterpret_cast<uint4*>(xn_buf + (t * Streams + s) * Hidden + c + u * 8) =
          *reinterpret_cast<const uint4*>(ob);
    }
    mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 1));
    unsigned bits = (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
    float inv = 1.f / __uint_as_float(bits);
    uint4 q16; uint16_t* qp = reinterpret_cast<uint16_t*>(&q16);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      qp[j] = __nv_cvt_float2_to_fp8x2(make_float2(xn_f[2 * j] * inv, xn_f[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint4*>(xn_fp8 + (t * Streams + s) * Hidden + c) = q16;
    if ((lane & 1) == 0) xn_scales[t * (Input / 32) + s * 64 + (tid / 2)] = static_cast<uint8_t>(bits >> 23);
  }

  SlabRaw cur_slab;
  if (bid < 256) {
    int n_tile = bid % 8, split = bid / 8, wn = warp % 2, wk = warp / 2;
    cur_slab.load(down, (n_tile * 2 + wn) * 64 + split * 2 + wk, lane);
  }
  grid.sync();

  if (bid < 256) {
    int n_tile = bid % 8, split = bid / 8, wn = warp % 2, wk = warp / 2;
    int slab_idx = split * 2 + wk;
    float acc[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned w0 = expand4(cur_slab.a[j]);
      unsigned w1 = expand4(__funnelshift_r(cur_slab.a[j], cur_slab.b[j], 24));
      unsigned w2 = expand4(__funnelshift_r(cur_slab.b[j], cur_slab.c[j], 16));
      unsigned w3 = expand4(cur_slab.c[j] >> 8);
      uint8_t ws = static_cast<uint8_t>(cur_slab.scales >> (8 * j));
      int r = lane >> 2;
      uint2 x = {}; uint8_t xs = kUe8m0One;
      if (r < m) {
        x = __ldg(reinterpret_cast<const uint2*>(xn_fp8 + r * Input + slab_idx * 128 + j * 32 + (lane & 3) * 8));
        xs = __ldg(xn_scales + r * 256 + slab_idx * 4 + j);
      }
      mma_apply(acc, w0, w1, w2, w3, x, ws, xs);
    }
    __shared__ float s_red[2][8][32];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      int r = (lane & 3) * 2 + (v & 1), c = wn * 16 + (lane >> 2) + (v >> 1) * 8;
      s_red[wk][r][c] = acc[v];
    }
    __syncthreads();
    float* dst = partials + ((size_t)n_tile * 32 + split) * 8 * 32;
    for (int r = warp; r < m; r += 4) dst[r * 32 + lane] = s_red[0][r][lane] + s_red[1][r][lane];
  } else if constexpr (HasInject) {
    if (bid < 264) {
      int split_id = (bid - 256) * 4 + warp;
      int k_base = split_id * 256;
      int row = lane >> 2, branch = lane >> 2;
      float acc[4] = {};
#pragma unroll
      for (int k = 0; k < 256; k += 16) {
        int col = k_base + k + (lane & 3) * 2;
        unsigned a[4] = {}, b[2] = {};
        if (row < m) {
          const auto* ptr = xn_buf + row * Input + col;
          a[0] = *reinterpret_cast<const unsigned*>(ptr);
          a[2] = *reinterpret_cast<const unsigned*>(ptr + 8);
        }
        if (branch < Streams) {
          const auto* ptr = inj_w + branch * Input + col;
          b[0] = *reinterpret_cast<const unsigned*>(ptr);
          b[1] = *reinterpret_cast<const unsigned*>(ptr + 8);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      }
      __shared__ float s_inj[4][8][4];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        int rl = (lane >> 2) + (v >> 1) * 8, cb = (lane & 3) * 2 + (v & 1);
        if (rl < 8 && cb < 4) s_inj[warp][rl][cb] = acc[v];
      }
      __syncthreads();
      if (tid < m * 4) {
        int rl = tid / 4, cb = tid % 4;
        inj_partials[((bid - 256) * 8 + rl) * 4 + cb] =
            s_inj[0][rl][cb] + s_inj[1][rl][cb] + s_inj[2][rl][cb] + s_inj[3][rl][cb];
      }
    }
  }
  grid.sync();

  if (bid < 8) {
    const float* base_p = partials + (size_t)bid * 32 * 8 * 32;
    for (int r = warp; r < m; r += 4) {
      float sum = 0.f;
#pragma unroll
      for (int sp = 0; sp < 32; ++sp) sum += __ldcg(&base_p[(size_t)sp * 8 * 32 + r * 32 + lane]);
      float z = float(__float2bfloat16_rn(sum)) * 0.25f;
      float h = float(__float2bfloat16_rn(z * fast_sigmoid(z)));
      uint8_t sc; uint8_t q = quantize_warp32(h, sc);
      h_fp8[r * Rank + bid * 32 + lane] = q;
      if (lane == 0) h_scales[r * 8 + bid] = sc;
    }
  } else if constexpr (HasInject) {
    if (bid == 8 && tid < m * 4) {
      int rl = tid / 4, cb = tid % 4;
      float tot = 0.f;
#pragma unroll
      for (int b2 = 0; b2 < 8; ++b2) tot += __ldcg(&inj_partials[(b2 * 8 + rl) * 4 + cb]);
      inj_logits[rl * 4 + cb] = __float2bfloat16_rn(tot);
    }
  }
  SlabRaw up0a, up1a, up0b, up1b;
  if (bid < 64) {
    int base_tile = bid * 8 + warp * 2;
    up0a.load(up_interleaved, (base_tile + 0) * 2 + 0, lane);
    up1a.load(up_interleaved, (base_tile + 0) * 2 + 1, lane);
    up0b.load(up_interleaved, (base_tile + 1) * 2 + 0, lane);
    up1b.load(up_interleaved, (base_tile + 1) * 2 + 1, lane);
  }
  grid.sync();

  if (bid < 64) {
    int c_base = bid * 32;
    if constexpr (EmitMxfp8) {
      for (int r = m + tid; r < 128; r += 128) x_mix_sf[cutlass_sf_offset(r, bid, Hidden)] = kUe8m0One;
    }
    __shared__ BFloat s_xn[Streams][8][32];
    for (int i = tid; i < Streams * m * 4; i += 128) {
      int cu4 = i & 3, tmp = i >> 2, r = tmp % m, s = tmp / m;
      *reinterpret_cast<uint4*>(&s_xn[s][r][cu4 * 8]) =
          __ldg(reinterpret_cast<const uint4*>(xn_buf + (r * Streams + s) * Hidden + c_base + cu4 * 8));
    }
    float acc_a[4] = {}, acc_b[4] = {};
    int r_in = min(lane >> 2, m - 1);
    auto run_slab = [&](const SlabRaw& sl, int k_off_base, int sc_base, float (&ac)[4]) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        unsigned w0 = expand4(sl.a[j]);
        unsigned w1 = expand4(__funnelshift_r(sl.a[j], sl.b[j], 24));
        unsigned w2 = expand4(__funnelshift_r(sl.b[j], sl.c[j], 16));
        unsigned w3 = expand4(sl.c[j] >> 8);
        uint8_t ws = static_cast<uint8_t>(sl.scales >> (8 * j));
        uint2 x = __ldg(reinterpret_cast<const uint2*>(h_fp8 + r_in * Rank + k_off_base + j * 32 + (lane & 3) * 8));
        uint8_t xs = __ldg(h_scales + r_in * 8 + sc_base + j);
        mma_apply(ac, w0, w1, w2, w3, x, ws, xs);
      }
    };
    run_slab(up0a, 0, 0, acc_a); run_slab(up1a, 128, 4, acc_a);
    run_slab(up0b, 0, 0, acc_b); run_slab(up1b, 128, 4, acc_b);

    __syncthreads();
    __shared__ BFloat s_mix[8][32];
    int g = lane >> 2, s = g & 3, r0 = (lane & 3) * 2, r1 = r0 + 1;
    auto reduce_4ch = [&](float (&ac)[4], int dc0) {
      int dc_lo = dc0 + (g >> 2), dc_hi = dc_lo + 2;
      float p0 = (r0 < m) ? fast_sigmoid(float(__float2bfloat16_rn(ac[0]))) * float(s_xn[s][r0][dc_lo]) : 0.f;
      float p1 = (r1 < m) ? fast_sigmoid(float(__float2bfloat16_rn(ac[1]))) * float(s_xn[s][r1][dc_lo]) : 0.f;
      float p2 = (r0 < m) ? fast_sigmoid(float(__float2bfloat16_rn(ac[2]))) * float(s_xn[s][r0][dc_hi]) : 0.f;
      float p3 = (r1 < m) ? fast_sigmoid(float(__float2bfloat16_rn(ac[3]))) * float(s_xn[s][r1][dc_hi]) : 0.f;
      p0 += __shfl_xor_sync(Mask, p0, 4); p0 += __shfl_xor_sync(Mask, p0, 8);
      p1 += __shfl_xor_sync(Mask, p1, 4); p1 += __shfl_xor_sync(Mask, p1, 8);
      p2 += __shfl_xor_sync(Mask, p2, 4); p2 += __shfl_xor_sync(Mask, p2, 8);
      p3 += __shfl_xor_sync(Mask, p3, 4); p3 += __shfl_xor_sync(Mask, p3, 8);
      if (s == 0) {
        if (r0 < m) { s_mix[r0][dc_lo] = __float2bfloat16_rn(p0 * 0.25f); s_mix[r0][dc_hi] = __float2bfloat16_rn(p2 * 0.25f); }
        if (r1 < m) { s_mix[r1][dc_lo] = __float2bfloat16_rn(p1 * 0.25f); s_mix[r1][dc_hi] = __float2bfloat16_rn(p3 * 0.25f); }
      }
    };
    reduce_4ch(acc_a, warp * 8); reduce_4ch(acc_b, warp * 8 + 4);
    __syncthreads();

    int r = tid / 4, t_in_grp = tid & 3;
    if (r < m) {
      uint4 mv = *reinterpret_cast<const uint4*>(&s_mix[r][t_in_grp * 8]);
      *reinterpret_cast<uint4*>(x_mix + r * Hidden + c_base + t_in_grp * 8) = mv;
      if constexpr (EmitMxfp8) {
        const BFloat* mp = reinterpret_cast<const BFloat*>(&mv);
        float vf[8], mag = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { vf[j] = float(mp[j]); mag = fmaxf(mag, fabsf(vf[j])); }
        unsigned grp_mask = 0xfu << (lane & ~3);
        mag = fmaxf(mag, __shfl_xor_sync(grp_mask, mag, 1));
        mag = fmaxf(mag, __shfl_xor_sync(grp_mask, mag, 2));
        unsigned bits = (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
        float inv = 1.f / __uint_as_float(bits);
        uint2 q8; uint16_t* qp = reinterpret_cast<uint16_t*>(&q8);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          qp[j] = __nv_cvt_float2_to_fp8x2(make_float2(vf[2 * j] * inv, vf[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint2*>(x_mix_fp8 + r * Hidden + c_base + t_in_grp * 8) = q8;
        if (t_in_grp == 0) x_mix_sf[cutlass_sf_offset(r, bid, Hidden)] = static_cast<uint8_t>(bits >> 23);
      }
    }
  }
}

// ============================================================================
// Large-M CUTLASS SM120 TMA Split-K/Cooperative W6A8 + Fused Glue Kernels
// ============================================================================
using DownSwappedSK128x32 = mxfp6_gemm::swapped::KernelConfig<
    cute::_128, cute::_32, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::epilogue::collective::EpilogueTileAuto,
    cutlass::gemm::StreamKScheduler, void,
    mxfp6_gemm::ElementPairW6, mxfp6_gemm::ElementPairA8, cutlass::bfloat16_t>;
using DownSwappedSK128x64 = mxfp6_gemm::swapped::KernelConfig<
    cute::_128, cute::_64, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::epilogue::collective::EpilogueTileAuto,
    cutlass::gemm::StreamKScheduler, void,
    mxfp6_gemm::ElementPairW6, mxfp6_gemm::ElementPairA8, cutlass::bfloat16_t>;
using UpSwappedCoop128x64 = mxfp6_gemm::swapped::KernelConfig<
    cute::_128, cute::_64, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::epilogue::collective::EpilogueTileAuto,
    cutlass::gemm::StaticPersistentScheduler, void,
    mxfp6_gemm::ElementPairW6, mxfp6_gemm::ElementPairA8, cutlass::bfloat16_t>;
using UpNormalCoop128x128 =
    mxfp6_gemm::normal::KernelW6A8_128x128x128StaticCooperative::RebindOutput<cutlass::bfloat16_t>;

template <class Config, bool Swapped>
void run_cutlass_w6a8(const uint8_t* a_ptr, const uint8_t* b_ptr, const uint8_t* sfa_ptr,
                      const uint8_t* sfb_ptr, BFloat* d_ptr, int m, int n, int k,
                      uint8_t* workspace, size_t ws_bytes, int sms, int splits, bool pdl,
                      cudaStream_t stream) {
  using Gemm = typename Config::Gemm;
  using ElementA = typename Config::ElementA;
  using ElementB = typename Config::ElementB;
  using ElementSF = typename Config::ElementSF;
  using ElementD = typename Config::ElementD;
  int pm = Swapped ? n : m;
  int pn = Swapped ? m : n;
  const uint8_t* pa = Swapped ? b_ptr : a_ptr;
  const uint8_t* pb = Swapped ? a_ptr : b_ptr;
  const uint8_t* psfa = Swapped ? sfb_ptr : sfa_ptr;
  const uint8_t* psfb = Swapped ? sfa_ptr : sfb_ptr;
  auto problem = cute::make_shape(pm, pn, k, 1);
  auto stride_a = cutlass::make_cute_packed_stride(typename Config::StrideA{}, cute::make_shape(pm, k, 1));
  auto stride_b = cutlass::make_cute_packed_stride(typename Config::StrideB{}, cute::make_shape(pn, k, 1));
  auto stride_d = cutlass::make_cute_packed_stride(typename Config::StrideD{}, cute::make_shape(pm, pn, 1));
  auto layout_sfa = Config::BlockScaledConfig::tile_atom_to_shape_SFA(problem);
  auto layout_sfb = Config::BlockScaledConfig::tile_atom_to_shape_SFB(problem);

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {reinterpret_cast<const ElementA*>(pa), stride_a,
       reinterpret_cast<const ElementB*>(pb), stride_b,
       reinterpret_cast<const ElementSF*>(psfa), layout_sfa,
       reinterpret_cast<const ElementSF*>(psfb), layout_sfb},
      {{1.0f, 0.0f}, nullptr, stride_d, reinterpret_cast<ElementD*>(d_ptr), stride_d}};
  args.hw_info.device_id = 0;
  args.hw_info.sm_count = sms;
  if constexpr (Config::IsStreamK) {
    using DecompositionMode = cutlass::gemm::kernel::detail::
        PersistentTileSchedulerSm90StreamKParams::DecompositionMode;
    args.scheduler.splits = splits;
    args.scheduler.decomposition_mode =
        splits > 1 ? DecompositionMode::SplitK : DecompositionMode::Heuristic;
  }
  Gemm gemm;
  size_t req = Gemm::get_workspace_size(args);
  TORCH_CHECK(req <= ws_bytes, "CUTLASS workspace too small");
  if constexpr (Gemm::GemmKernel::SharedStorageSize >= (48 << 10)) {
    static bool configured = false;
    if (!configured) {
      cudaFuncSetAttribute(cutlass::device_kernel<typename Gemm::GemmKernel>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           Gemm::GemmKernel::SharedStorageSize);
      configured = true;
    }
  }
  cutlass::Status st;
  if constexpr (Config::IsStreamK) st = gemm.initialize(args, workspace, stream);
  else                             st = gemm.update(args, workspace);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "CUTLASS init/update failed");
  st = gemm.run(stream, nullptr, pdl);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "CUTLASS run failed");
}

template <bool HasInject, bool Pdl>
__global__ void silu_quant_h_and_inj_kernel(const BFloat* d_in,
                                            float* __restrict__ inj_f32,
                                            uint8_t* __restrict__ h_fp8,
                                            uint8_t* __restrict__ h_sf,
                                            BFloat* inj_logits,
                                            int m) {
  int t = blockIdx.x;
  int tid = threadIdx.x;
  int grp = tid / 32;
  int lane = tid % 32;

  if (t == 0) {
    int padded_m = ((m + 127) / 128) * 128;
    for (int r = m + tid; r < padded_m; r += 256) {
#pragma unroll
      for (int g = 0; g < 8; ++g) h_sf[cutlass_sf_offset(r, g, Rank)] = kUe8m0One;
    }
  }
  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  if constexpr (HasInject) {
    if (tid < 4) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < Streams; ++s)
        v += inj_f32[(t * Streams + s) * Streams + tid];
      inj_logits[t * 4 + tid] = __float2bfloat16_rn(v);
    }
  }

  float z = float(d_in[t * Rank + tid]) * 0.25f;
  float h = float(__float2bfloat16_rn(z * fast_sigmoid(z)));
  uint8_t sc;
  uint8_t q = quantize_warp32(h, sc);
  h_fp8[t * Rank + tid] = q;
  if (lane == 0) h_sf[cutlass_sf_offset(t, grp, Rank)] = sc;

  if constexpr (Pdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
}

template <bool EmitMxfp8, bool FuseSeGate, bool Pdl>
__global__ void gate_mix_quant_fast_kernel(const BFloat* __restrict__ xn,
                                           const BFloat* g,
                                           const BFloat* __restrict__ se_gate_w,
                                           BFloat* x_mix,
                                           uint8_t* __restrict__ x_fp8,
                                           uint8_t* __restrict__ x_sf,
                                           float* __restrict__ se_partials,  // [M, 2]
                                           int* __restrict__ se_counters,    // [M]
                                           BFloat* __restrict__ se_out,      // [M, 1]
                                           int m) {
  int bid = blockIdx.x;
  int t = bid / 2;
  int half = bid % 2;
  int tid = threadIdx.x;  // 0..127
  int lane = tid % 32;
  int warp = tid / 32;
  int c = half * 1024 + tid * 8;

  if constexpr (EmitMxfp8) {
    if (t == 0 && (lane & 3) == 0) {
      int padded_m = ((m + 127) / 128) * 128;
      int grp = half * 32 + (tid / 4);
      for (int r = m; r < padded_m; ++r) x_sf[cutlass_sf_offset(r, grp, Hidden)] = kUe8m0One;
    }
  }
  if constexpr (Pdl) cutlass::arch::wait_on_dependent_grids();

  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < Streams; ++s) {
    int off = (t * Streams + s) * Hidden + c;
    uint4 g_raw = *reinterpret_cast<const uint4*>(g + off);
    uint4 x_raw = *reinterpret_cast<const uint4*>(xn + off);
    const BFloat* gp = reinterpret_cast<const BFloat*>(&g_raw);
    const BFloat* xp = reinterpret_cast<const BFloat*>(&x_raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fmaf(fast_sigmoid(float(gp[j])), float(xp[j]), acc[j]);
  }

  BFloat out_bf[8];
  float vf[8], mag = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out_bf[j] = __float2bfloat16_rn(acc[j] * 0.25f);
    vf[j] = float(out_bf[j]);
    mag = fmaxf(mag, fabsf(vf[j]));
  }
  *reinterpret_cast<uint4*>(x_mix + t * Hidden + c) = *reinterpret_cast<const uint4*>(out_bf);

  if constexpr (EmitMxfp8) {
    mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 1));
    mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 2));
    unsigned bits =
        (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
    float inv = 1.f / __uint_as_float(bits);
    uint2 q8; uint16_t* qp = reinterpret_cast<uint16_t*>(&q8);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qp[j] = __nv_cvt_float2_to_fp8x2(make_float2(vf[2 * j] * inv, vf[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint2*>(x_fp8 + t * Hidden + c) = q8;
    if ((lane & 3) == 0) {
      int grp = half * 32 + (tid / 4);
      x_sf[cutlass_sf_offset(t, grp, Hidden)] = static_cast<uint8_t>(bits >> 23);
    }
  }
  if constexpr (FuseSeGate) {
    uint4 sw = __ldg(reinterpret_cast<const uint4*>(se_gate_w + c));
    const BFloat* sp = reinterpret_cast<const BFloat*>(&sw);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot = fmaf(vf[j], float(sp[j]), dot);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(Mask, dot, d);
    __shared__ float s_dot[4];
    if (lane == 0) s_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
      se_partials[t * 2 + half] = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
      __threadfence();
      int done = atomicAdd(&se_counters[t], 1) + 1;
      if (done == 2) {
        se_counters[t] = 0;
        se_out[t] = __float2bfloat16_rn(__ldcg(&se_partials[t * 2]) + __ldcg(&se_partials[t * 2 + 1]));
      }
    }
  }
  if constexpr (Pdl) {
    if (tid == 0) cutlass::arch::launch_dependent_grids();
  }
}

// ============================================================================
// Persistent Scratch Arena (CUDA-Graph safe, self-resetting counters)
// ============================================================================
struct Scratch {
  at::Tensor partials;
  at::Tensor down_counters;
  at::Tensor inj_partials;
  at::Tensor inj_counters;
  at::Tensor inj_f32;
  at::Tensor se_partials;
  at::Tensor se_counters;
  at::Tensor xn_bf16;
  at::Tensor xn_fp8;
  at::Tensor xn_scales;
  at::Tensor xn_sf_packed;
  at::Tensor d_bf16;
  at::Tensor h_fp8;
  at::Tensor h_scales;
  at::Tensor h_sf_packed;
  at::Tensor g_bf16;
  at::Tensor cutlass_ws;
  int cap_m = 0;
  int device = -1;

  void ensure(int m, const at::TensorOptions& bf_opts) {
    int dev = bf_opts.device().index();
    if (cap_m >= m && device == dev) return;
    int new_cap = std::max(m, 2048);
    int padded_cap = ((new_cap + 127) / 128) * 128;
    auto f32 = bf_opts.dtype(at::kFloat);
    auto i32 = bf_opts.dtype(at::kInt);
    auto u8 = bf_opts.dtype(at::kByte);
    partials = at::empty({2 * 1024 * 1024}, f32);
    down_counters = at::zeros({8192}, i32);
    inj_partials = at::empty({std::max(new_cap, 256) * 8 * 4}, f32);
    inj_counters = at::zeros({std::max(new_cap, 256)}, i32);
    inj_f32 = at::empty({new_cap, Streams, Streams}, f32);
    se_partials = at::empty({new_cap, 64}, f32);
    se_counters = at::zeros({new_cap}, i32);
    xn_bf16 = at::empty({new_cap, Input}, bf_opts);
    xn_fp8 = at::empty({new_cap, Input}, u8);
    xn_scales = at::empty({new_cap, Input / 32}, u8);
    xn_sf_packed = at::empty({padded_cap * (Input / 32)}, u8);
    d_bf16 = at::empty({new_cap, Rank}, bf_opts);
    h_fp8 = at::empty({new_cap, Rank}, u8);
    h_scales = at::empty({new_cap, Rank / 32}, u8);
    h_sf_packed = at::empty({padded_cap * (Rank / 32)}, u8);
    g_bf16 = at::empty({new_cap, Input}, bf_opts);
    cutlass_ws = at::zeros({16 * 1024 * 1024}, u8);
    cap_m = new_cap;
    device = dev;
  }
};

Scratch& get_scratch() { static Scratch s; return s; }

void check_aligned(const at::Tensor& t, size_t bytes) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0,
              "Qwen4 GR requires ", bytes, "-byte aligned storage");
}

Weight check_packed_weight(const at::Tensor& w, const at::Tensor& s, const at::Tensor& ref,
                           int n, int k) {
  TORCH_CHECK(w.device() == ref.device() && s.device() == ref.device() &&
                  w.scalar_type() == at::kByte && s.scalar_type() == at::kByte &&
                  w.is_contiguous() && s.is_contiguous() &&
                  w.sizes() == at::IntArrayRef({n / 16, k / 128, 3, 32, 16}) &&
                  s.sizes() == at::IntArrayRef({n / 16, k / 128, 16, 4}),
              "invalid Qwen4 GR packed weight shape, device or dtype");
  check_aligned(w, 16);
  check_aligned(s, 4);
  return Weight{reinterpret_cast<const uint4*>(w.data_ptr()),
                reinterpret_cast<const unsigned*>(s.data_ptr())};
}

// ============================================================================
// Public Op 1: qwen4_gr_decode (Post-norm M=1..64, backward-compatible API!)
// ============================================================================
std::tuple<at::Tensor, std::optional<at::Tensor>> fused_gr(
    const at::Tensor& xn, const at::Tensor& down, const at::Tensor& ds, const at::Tensor& up,
    const at::Tensor& us, const std::optional<at::Tensor>& injection, c10::string_view schedule) {
  TORCH_CHECK(xn.is_cuda() && xn.scalar_type() == at::kBFloat16 && xn.is_contiguous() &&
                  xn.dim() == 2 && xn.size(0) >= 1 && xn.size(0) <= 64 && xn.size(1) == Input,
              "expected contiguous CUDA BF16 normalized input [1..64,8192]");
  c10::cuda::CUDAGuard guard(xn.device());
  auto props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 12 && props->minor == 0, "Qwen4 GR requires SM120");
  TORCH_CHECK(schedule == "auto" || schedule == "single" || schedule == "after_partials" ||
                  schedule == "after_quant" || schedule == "three",
              "unknown Qwen4 GR launch schedule");
  check_aligned(xn, 16);
  Weight dw = check_packed_weight(down, ds, xn, Rank, Input);
  Weight uw = check_packed_weight(up, us, xn, Input, Rank);
  if (injection) {
    TORCH_CHECK(injection->device() == xn.device() && injection->scalar_type() == at::kBFloat16 &&
                    injection->is_contiguous() && injection->sizes() == at::IntArrayRef({Streams, Input}),
                "invalid Qwen4 GR injection weight");
    check_aligned(*injection, 4);
  }

  int m = xn.size(0);
  auto& sc = get_scratch();
  sc.ensure(m, xn.options());
  auto stream = at::cuda::getCurrentCUDAStream();

  auto mixed = at::empty({m, Hidden}, xn.options());
  auto logits =
      injection ? std::make_optional(at::empty({m, Streams}, xn.options())) : std::nullopt;
  bool use_pdl = (schedule != "three");

  uint8_t* xn_fp8_ptr = sc.xn_fp8.data_ptr<uint8_t>();
  uint8_t* xn_sc_ptr = sc.xn_scales.data_ptr<uint8_t>();
  uint8_t* h_fp8_ptr = sc.h_fp8.data_ptr<uint8_t>();
  uint8_t* h_sc_ptr = sc.h_scales.data_ptr<uint8_t>();

  // Step 1: quantize xn -> xn_fp8 + logical scales (PDL overlap with Step 2!)
  if (use_pdl)
    launch_pdl(true, quant_xn_logical_kernel<true>, dim3(m * Streams), 256, 0, stream,
               static_cast<const BFloat*>(xn.data_ptr()), xn_fp8_ptr, xn_sc_ptr);
  else
    launch_pdl(false, quant_xn_logical_kernel<false>, dim3(m * Streams), 256, 0, stream,
               static_cast<const BFloat*>(xn.data_ptr()), xn_fp8_ptr, xn_sc_ptr);

  // Step 2: L1-direct Split-K Down + MMA Inject + Last-CTA SiLU + Quant_h
  // Use deterministic split count per M across all schedules for bitwise reproducibility!
  bool hi = injection.has_value();
  const BFloat* inj_ptr = hi ? static_cast<const BFloat*>(injection->data_ptr()) : nullptr;
  BFloat* logits_ptr = logits ? static_cast<BFloat*>(logits->data_ptr()) : nullptr;

  auto run_k2 = [&]<int TM, int SP, bool HI, bool P>() {
    int m_tiles = (m + TM - 1) / TM;
    int blocks_x = 8 * SP + (HI ? 8 : 0);
    launch_pdl(P, down_smallm_mma_inj_kernel<TM, SP, 2, HI, false, P>, dim3(blocks_x, m_tiles),
               128, 0, stream, xn_fp8_ptr, xn_sc_ptr, static_cast<const BFloat*>(xn.data_ptr()),
               dw, inj_ptr, sc.partials.data_ptr<float>(), sc.down_counters.data_ptr<int>(),
               sc.inj_partials.data_ptr<float>(), sc.inj_counters.data_ptr<int>(),
               h_fp8_ptr, h_sc_ptr, logits_ptr, m);
  };
  auto disp_k2 = [&]<bool HI, bool P>() {
    if (m <= 8)       run_k2.template operator()<8, 16, HI, P>();
    else if (m <= 16) run_k2.template operator()<16, 32, HI, P>();
    else if (m <= 32) run_k2.template operator()<16, 16, HI, P>();
    else              run_k2.template operator()<16, 8, HI, P>();
  };
  if (hi && use_pdl)       disp_k2.template operator()<true, true>();
  else if (hi && !use_pdl) disp_k2.template operator()<true, false>();
  else if (!hi && use_pdl) disp_k2.template operator()<false, true>();
  else                     disp_k2.template operator()<false, false>();

  // Step 3: Stream-Interleaved L1-direct Up + Gate Mix
  auto run_k3 = [&]<int TM, bool P>() {
    int m_tiles = (m + TM - 1) / TM;
    launch_pdl(P, up_smallm_l1_kernel<TM, false, false, P>, dim3(Hidden / 32, m_tiles), 256, 0,
               stream, h_fp8_ptr, h_sc_ptr, static_cast<const BFloat*>(xn.data_ptr()), uw, nullptr,
               static_cast<BFloat*>(mixed.data_ptr()), nullptr, nullptr, nullptr, nullptr, nullptr,
               m);
  };
  if (m <= 8) {
    if (use_pdl) run_k3.template operator()<8, true>();
    else         run_k3.template operator()<8, false>();
  } else {
    if (use_pdl) run_k3.template operator()<16, true>();
    else         run_k3.template operator()<16, false>();
  }
  return {mixed, logits};
}

// ============================================================================
// Public Op 2: qwen4_gr_forward (Full Upstream + Internal + Downstream Fused GR, ALL M!)
// Returns: (residual_out, x_mix, x_mix_fp8?, x_mix_sf?, inj_logits?, se_gate_logits?)
// ============================================================================
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>,
           std::optional<at::Tensor>, std::optional<at::Tensor>>
fused_gr_forward(
    const at::Tensor& res,
    const std::optional<at::Tensor>& prev_y,
    const std::optional<at::Tensor>& prev_inj,
    const at::Tensor& norm_w,
    const at::Tensor& down, const at::Tensor& ds,
    const at::Tensor& up, const at::Tensor& us,
    const std::optional<at::Tensor>& injection,
    const std::optional<at::Tensor>& dw_raw, const std::optional<at::Tensor>& ds_packed,
    const std::optional<at::Tensor>& uw_raw, const std::optional<at::Tensor>& us_packed,
    const std::optional<at::Tensor>& se_gate_w,
    double eps,
    bool emit_mxfp8,
    c10::string_view schedule, const std::optional<at::Tensor>& tp2_recv,
    const std::optional<at::Tensor>& tp2_send, const std::optional<at::Tensor>& tp2_epochs) {
  TORCH_CHECK(res.is_cuda() && res.scalar_type() == at::kBFloat16 && res.is_contiguous() &&
                  res.dim() == 2 && res.size(0) >= 1 && res.size(1) == Input,
              "expected contiguous CUDA BF16 residual [M,8192]");
  c10::cuda::CUDAGuard guard(res.device());
  auto props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 12 && props->minor == 0, "Qwen4 GR requires SM120");
  check_aligned(res, 16);
  check_aligned(norm_w, 16);
  TORCH_CHECK(norm_w.sizes() == at::IntArrayRef({Input}) && norm_w.scalar_type() == at::kBFloat16 &&
                  norm_w.is_contiguous(),
              "expected contiguous BF16 norm_w [8192]");

  int m = res.size(0);
  int sms = props->multiProcessorCount;
  bool has_cutlass_down = dw_raw.has_value() && ds_packed.has_value();
  bool has_cutlass_up = uw_raw.has_value() && us_packed.has_value();

  c10::string_view mode = schedule;
  if (mode == "auto") {
    if (m <= 128) mode = "3launch";
    else if (m <= 256 && has_cutlass_up) mode = "hybrid";
    else if (has_cutlass_down && has_cutlass_up) mode = "large";
    else mode = "3launch";
  }
  TORCH_CHECK(mode == "3launch" || mode == "3launch_nopdl" || mode == "1launch" ||
                  mode == "hybrid" || mode == "large",
              "unknown qwen4_gr_forward schedule: ", mode);

  TORCH_CHECK(tp2_recv.has_value() == tp2_send.has_value() &&
              tp2_recv.has_value() == tp2_epochs.has_value(), "incomplete TP2 GR workspace");
  if (tp2_recv) {
    TORCH_CHECK((m == kTp2Rows || m == 2 * kTp2Rows) &&
                mode == "large" && has_cutlass_down && has_cutlass_up &&
                prev_y && prev_inj && injection && props->cooperativeLaunch &&
                props->multiProcessorCount >= kTp2Blocks,
                "TP2 GR requires local partials, both injections and 1024 or 2048 large-mode rows");
    for (const auto& box : {*tp2_recv, *tp2_send}) {
      TORCH_CHECK(box.is_contiguous() && box.device() == res.device() &&
                  box.scalar_type() == at::kBFloat16 && box.numel() == 2 * kTp2Rows * Hidden,
                  "invalid TP2 GR mailbox");
      check_aligned(box, 16);
    }
    const auto& epoch = *tp2_epochs;
    TORCH_CHECK(epoch.device() == res.device() && epoch.scalar_type() == at::kInt &&
                epoch.is_contiguous() && epoch.numel() == kTp2Blocks &&
                tp2_recv->data_ptr() != tp2_send->data_ptr(),
                "invalid TP2 GR epoch or aliased peer mailbox");
    for (const auto& [tensor, width] :
         {std::pair{*prev_y, Hidden}, std::pair{*prev_inj, Streams}}) {
      TORCH_CHECK(tensor.device() == res.device() && tensor.scalar_type() == at::kBFloat16 &&
                  tensor.is_contiguous() && tensor.sizes() == at::IntArrayRef({m, width}),
                  "invalid TP2 GR block output or previous injection");
    }
    check_aligned(*prev_y, 16);
  }
  auto& sc = get_scratch();
  constexpr int kL2ChunkM = 1024;
  int scratch_m = (mode == "large" && m > kL2ChunkM) ? kL2ChunkM : m;
  sc.ensure(scratch_m, res.options());
  auto stream = at::cuda::getCurrentCUDAStream();

  auto res_out = prev_y ? at::empty_like(res) : res;
  auto x_mix = at::empty({m, Hidden}, res.options());
  auto logits =
      injection ? std::make_optional(at::empty({m, Streams}, res.options())) : std::nullopt;
  auto se_out =
      se_gate_w ? std::make_optional(at::empty({m, 1}, res.options())) : std::nullopt;
  std::optional<at::Tensor> x_fp8, x_sf;
  if (emit_mxfp8) {
    int padded_m = ((m + 127) / 128) * 128;
    x_fp8 = at::empty({m, Hidden}, res.options().dtype(at::kByte));
    x_sf = at::empty({padded_m * (Hidden / 32)}, res.options().dtype(at::kByte));
  }

  BFloat* xn_ptr = static_cast<BFloat*>(sc.xn_bf16.data_ptr());
  uint8_t* xn_fp8_ptr = sc.xn_fp8.data_ptr<uint8_t>();
  uint8_t* xn_sc_ptr = sc.xn_scales.data_ptr<uint8_t>();
  uint8_t* xn_sf_ptr = sc.xn_sf_packed.data_ptr<uint8_t>();
  BFloat* d_ptr = static_cast<BFloat*>(sc.d_bf16.data_ptr());
  uint8_t* h_fp8_ptr = sc.h_fp8.data_ptr<uint8_t>();
  uint8_t* h_sc_ptr = sc.h_scales.data_ptr<uint8_t>();
  uint8_t* h_sf_ptr = sc.h_sf_packed.data_ptr<uint8_t>();
  BFloat* g_ptr = static_cast<BFloat*>(sc.g_bf16.data_ptr());
  uint8_t* xfp8_p = x_fp8 ? x_fp8->data_ptr<uint8_t>() : nullptr;
  uint8_t* xsf_p = x_sf ? x_sf->data_ptr<uint8_t>() : nullptr;
  const BFloat* inj_ptr = injection ? static_cast<const BFloat*>(injection->data_ptr()) : nullptr;
  BFloat* logits_ptr = logits ? static_cast<BFloat*>(logits->data_ptr()) : nullptr;
  const BFloat* seg_w_ptr = se_gate_w ? static_cast<const BFloat*>(se_gate_w->data_ptr()) : nullptr;
  BFloat* seg_out_ptr = se_out ? static_cast<BFloat*>(se_out->data_ptr()) : nullptr;

  bool hc = prev_y.has_value(), hpi = prev_inj.has_value(), hi = injection.has_value(),
       hse = se_gate_w.has_value();

  // ---- Regime 0: 1-Launch Cooperative Mega-Fused (M=1..8 comparison mode) ----
  if (mode == "1launch") {
    TORCH_CHECK(m <= 8 && !hse, "1launch requires M<=8 and no se_gate_w");
    Weight dw = check_packed_weight(down, ds, res, Rank, Input);
    Weight uw = check_packed_weight(up, us, res, Input, Rank);
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(hi ? 264 : 256);
    cfg.blockDim = dim3(128);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto launch = [&]<bool HC, bool HPI, bool HI, bool E>() {
      C10_CUDA_CHECK(cudaLaunchKernelEx(
          &cfg, mega_1launch_gr_kernel<HC, HPI, HI, E>,
          static_cast<const BFloat*>(res.data_ptr()),
          prev_y ? static_cast<const BFloat*>(prev_y->data_ptr()) : nullptr,
          prev_inj ? static_cast<const BFloat*>(prev_inj->data_ptr()) : nullptr,
          static_cast<const BFloat*>(norm_w.data_ptr()), dw, uw, inj_ptr,
          static_cast<BFloat*>(res_out.data_ptr()), xn_ptr, xn_fp8_ptr, xn_sc_ptr,
          sc.partials.data_ptr<float>(), sc.inj_partials.data_ptr<float>(),
          h_fp8_ptr, h_sc_ptr, static_cast<BFloat*>(x_mix.data_ptr()), xfp8_p, xsf_p,
          logits_ptr, static_cast<float>(eps), m));
    };
    auto disp_e = [&]<bool E>() {
      if (hc && hpi && hi) launch.template operator()<true, true, true, E>();
      else if (hc && !hpi && hi) launch.template operator()<true, false, true, E>();
      else if (hc && hpi && !hi) launch.template operator()<true, true, false, E>();
      else if (hc && !hpi && !hi) launch.template operator()<true, false, false, E>();
      else if (!hc && hi) launch.template operator()<false, false, true, E>();
      else launch.template operator()<false, false, false, E>();
    };
    if (emit_mxfp8) disp_e.template operator()<true>();
    else            disp_e.template operator()<false>();
    return {res_out, x_mix, x_fp8, x_sf, logits, se_out};
  }

  // ---- Regime 1 (3launch / 3launch_nopdl) & Regime 2 (hybrid) ----
  if (mode == "3launch" || mode == "3launch_nopdl" || mode == "hybrid") {
    bool pdl = (mode != "3launch_nopdl");
    bool is_hybrid = (mode == "hybrid");
    Weight dw = check_packed_weight(down, ds, res, Rank, Input);

    // K1: combine_norm_quant_small
    auto launch_k1 = [&](auto k) {
      launch_pdl(pdl, k, dim3(m * Streams), 256, 0, stream,
                 static_cast<const BFloat*>(res.data_ptr()),
                 prev_y ? static_cast<const BFloat*>(prev_y->data_ptr()) : nullptr,
                 prev_inj ? static_cast<const BFloat*>(prev_inj->data_ptr()) : nullptr,
                 static_cast<const BFloat*>(norm_w.data_ptr()),
                 static_cast<BFloat*>(res_out.data_ptr()), xn_ptr, xn_fp8_ptr, xn_sc_ptr,
                 static_cast<float>(eps));
    };
    if (hc && hpi) {
      if (pdl && m <= 8) launch_k1(combine_norm_quant_small_kernel<true, true, true, true>);
      else if (pdl) launch_k1(combine_norm_quant_small_kernel<true, true, true>);
      else     launch_k1(combine_norm_quant_small_kernel<true, true, false>);
    } else if (hc) {
      if (pdl) launch_k1(combine_norm_quant_small_kernel<true, false, true>);
      else     launch_k1(combine_norm_quant_small_kernel<true, false, false>);
    } else {
      if (pdl) launch_k1(combine_norm_quant_small_kernel<false, false, true>);
      else     launch_k1(combine_norm_quant_small_kernel<false, false, false>);
    }

    // K2: down_smallm_mma_inj (emits logical h_scales for 3launch, or packed h_sf for hybrid!)
    auto run_k2 = [&]<int TM, int SP, bool HI, bool PHSF, bool P>() {
      int m_tiles = (m + TM - 1) / TM;
      int blocks_x = 8 * SP + (HI ? 8 : 0);
      uint8_t* hsc_out = PHSF ? h_sf_ptr : h_sc_ptr;
      launch_pdl(P, down_smallm_mma_inj_kernel<TM, SP, 2, HI, PHSF, P>, dim3(blocks_x, m_tiles),
                 128, 0, stream, xn_fp8_ptr, xn_sc_ptr, xn_ptr, dw, inj_ptr,
                 sc.partials.data_ptr<float>(), sc.down_counters.data_ptr<int>(),
                 sc.inj_partials.data_ptr<float>(), sc.inj_counters.data_ptr<int>(),
                 h_fp8_ptr, hsc_out, logits_ptr, m);
    };
    auto disp_k2 = [&]<bool HI, bool PHSF, bool P>() {
      if (m <= 8)        run_k2.template operator()<8, 16, HI, PHSF, P>();
      else if (m <= 16)  run_k2.template operator()<16, 32, HI, PHSF, P>();
      else if (m <= 32)  run_k2.template operator()<16, 16, HI, PHSF, P>();
      else if (m <= 128) run_k2.template operator()<16, 8, HI, PHSF, P>();
      else               run_k2.template operator()<16, 4, HI, PHSF, P>();
    };
    if (is_hybrid) {
      if (hi) disp_k2.template operator()<true, true, true>();
      else    disp_k2.template operator()<false, true, true>();

      // K4: CUTLASS TMA Cooperative Up
      TORCH_CHECK(has_cutlass_up, "hybrid mode requires up_cutlass weights");
      if (m <= 128)
        run_cutlass_w6a8<UpSwappedCoop128x64, true>(
            h_fp8_ptr, uw_raw->data_ptr<uint8_t>(), h_sf_ptr, us_packed->data_ptr<uint8_t>(),
            g_ptr, m, Input, Rank, sc.cutlass_ws.data_ptr<uint8_t>(), sc.cutlass_ws.numel(),
            sms, 1, true, stream);
      else
        run_cutlass_w6a8<UpNormalCoop128x128, false>(
            h_fp8_ptr, uw_raw->data_ptr<uint8_t>(), h_sf_ptr, us_packed->data_ptr<uint8_t>(),
            g_ptr, m, Input, Rank, sc.cutlass_ws.data_ptr<uint8_t>(), sc.cutlass_ws.numel(),
            sms, 1, true, stream);

      // K5: gate_mix_quant_fast (+ optional se_gate)
      auto launch_k5 = [&]<bool E, bool SE>() {
        launch_pdl(true, gate_mix_quant_fast_kernel<E, SE, true>, dim3(m * 2), 128, 0, stream,
                   xn_ptr, g_ptr, seg_w_ptr, static_cast<BFloat*>(x_mix.data_ptr()), xfp8_p, xsf_p,
                   sc.se_partials.data_ptr<float>(), sc.se_counters.data_ptr<int>(), seg_out_ptr, m);
      };
      if (emit_mxfp8 && hse)       launch_k5.template operator()<true, true>();
      else if (emit_mxfp8 && !hse) launch_k5.template operator()<true, false>();
      else if (!emit_mxfp8 && hse) launch_k5.template operator()<false, true>();
      else                         launch_k5.template operator()<false, false>();
      return {res_out, x_mix, x_fp8, x_sf, logits, se_out};
    }

    // 3launch / 3launch_nopdl
    if (hi && pdl)       disp_k2.template operator()<true, false, true>();
    else if (hi && !pdl) disp_k2.template operator()<true, false, false>();
    else if (!hi && pdl) disp_k2.template operator()<false, false, true>();
    else                 disp_k2.template operator()<false, false, false>();

    // K3: up_smallm_l1 (+ optional quant_xmix + optional se_gate)
    Weight uw = check_packed_weight(up, us, res, Input, Rank);
    auto run_k3 = [&]<int TM, bool E, bool SE, bool P>() {
      int m_tiles = (m + TM - 1) / TM;
      launch_pdl(P, up_smallm_l1_kernel<TM, E, SE, P>, dim3(Hidden / 32, m_tiles), 256, 0, stream,
                 h_fp8_ptr, h_sc_ptr, xn_ptr, uw, seg_w_ptr, static_cast<BFloat*>(x_mix.data_ptr()),
                 xfp8_p, xsf_p, sc.se_partials.data_ptr<float>(), sc.se_counters.data_ptr<int>(),
                 seg_out_ptr, m);
    };
    auto disp_k3 = [&]<bool E, bool SE, bool P>() {
      if (m <= 8) run_k3.template operator()<8, E, SE, P>();
      else        run_k3.template operator()<16, E, SE, P>();
    };
    if (emit_mxfp8) {
      if (hse && pdl)       disp_k3.template operator()<true, true, true>();
      else if (hse && !pdl) disp_k3.template operator()<true, true, false>();
      else if (!hse && pdl) disp_k3.template operator()<true, false, true>();
      else                  disp_k3.template operator()<true, false, false>();
    } else {
      if (hse && pdl)       disp_k3.template operator()<false, true, true>();
      else if (hse && !pdl) disp_k3.template operator()<false, true, false>();
      else if (!hse && pdl) disp_k3.template operator()<false, false, true>();
      else                  disp_k3.template operator()<false, false, false>();
    }
    return {res_out, x_mix, x_fp8, x_sf, logits, se_out};
  }

  // ---- Regime 3: Large-M CUTLASS TMA Split-K Down + Fused Glue + CUTLASS TMA Up ----
  // L2-resident M-chunking (kL2ChunkM = 1024): keeps active working set (res + xn + xn_fp8 +
  // g + x_mix = ~60 MiB) strictly inside SM120's 96 MiB L2 cache while advancing CUTLASS packed
  // scale factor offsets on exact 128-row tile boundaries (m0 * (Hidden / 32)).
  TORCH_CHECK(has_cutlass_down && has_cutlass_up, "large mode requires down_cutlass and up_cutlass");

  const BFloat* res_base = static_cast<const BFloat*>(res.data_ptr());
  const BFloat* py_base = prev_y ? static_cast<const BFloat*>(prev_y->data_ptr()) : nullptr;
  const BFloat* pinj_base = prev_inj ? static_cast<const BFloat*>(prev_inj->data_ptr()) : nullptr;
  BFloat* res_out_base = static_cast<BFloat*>(res_out.data_ptr());
  BFloat* xmix_base = static_cast<BFloat*>(x_mix.data_ptr());

  for (int m0 = 0; m0 < m; m0 += kL2ChunkM) {
    int cm = std::min(kL2ChunkM, m - m0);
    const BFloat* res_c = res_base + (size_t)m0 * Input;
    const BFloat* py_c = py_base ? py_base + (size_t)m0 * Hidden : nullptr;
    const BFloat* pinj_c = pinj_base ? pinj_base + (size_t)m0 * Streams : nullptr;
    BFloat* res_out_c = res_out_base + (size_t)m0 * Input;
    BFloat* xmix_c = xmix_base + (size_t)m0 * Hidden;
    uint8_t* xfp8_c = xfp8_p ? xfp8_p + (size_t)m0 * Hidden : nullptr;
    uint8_t* xsf_c = xsf_p ? xsf_p + (size_t)m0 * (Hidden / 32) : nullptr;
    BFloat* logits_c = logits_ptr ? logits_ptr + (size_t)m0 * Streams : nullptr;
    BFloat* seg_out_c = seg_out_ptr ? seg_out_ptr + (size_t)m0 : nullptr;

    // K1: combine_norm_quant_inject_4cta (ZERO __threadfence(), CUTLASS packed xn_sf!)
    auto launch_k1_lg = [&]<bool HC, bool HPI, bool HI>() {
      launch_pdl(true, combine_norm_quant_inject_4cta_kernel<HC, HPI, HI, true>, dim3(cm * Streams),
                 256, 0, stream, res_c, py_c, pinj_c,
                 static_cast<const BFloat*>(norm_w.data_ptr()), inj_ptr,
                 res_out_c, xn_ptr, xn_fp8_ptr, xn_sf_ptr,
                 sc.inj_f32.data_ptr<float>(), static_cast<float>(eps), cm);
    };
    if (tp2_recv.has_value()) {
      // Cooperative launch guarantees all polling blocks can reside together.
      // Alternate fixed-size banks per 1024-row chunk, including across graph replays.
      auto local = static_cast<uint4*>(tp2_recv->data_ptr());
      auto peer = static_cast<uint4*>(tp2_send->data_ptr());
      auto epochs = static_cast<unsigned*>(tp2_epochs->data_ptr());
      const auto* nw = static_cast<const BFloat*>(norm_w.data_ptr());
      auto inj_out = sc.inj_f32.data_ptr<float>();
      auto epsilon = static_cast<float>(eps);
      void* params[] = {&local, &peer, &epochs, &res_c, &py_c, &pinj_c, &nw, &inj_ptr,
                        &res_out_c, &xn_ptr, &xn_fp8_ptr, &xn_sf_ptr, &inj_out, &epsilon, &cm};
      C10_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(tp2_combine_norm_quant_inject),
                     dim3(kTp2Blocks), dim3(256, Streams), params, 0, stream));
    } else if (hc && hpi && hi)       launch_k1_lg.template operator()<true, true, true>();
    else if (hc && !hpi && hi) launch_k1_lg.template operator()<true, false, true>();
    else if (hc && hpi && !hi) launch_k1_lg.template operator()<true, true, false>();
    else if (hc && !hpi && !hi) launch_k1_lg.template operator()<true, false, false>();
    else if (!hc && hi)        launch_k1_lg.template operator()<false, false, true>();
    else                       launch_k1_lg.template operator()<false, false, false>();

    // K2: CUTLASS TMA Split-K W6A8 Down (tuned per chunk: Sw128x32 sp4 <=512, Sw128x64 sp4 >512)
    if (cm <= 512)
      run_cutlass_w6a8<DownSwappedSK128x32, true>(
          xn_fp8_ptr, dw_raw->data_ptr<uint8_t>(), xn_sf_ptr, ds_packed->data_ptr<uint8_t>(),
          d_ptr, cm, Rank, Input, sc.cutlass_ws.data_ptr<uint8_t>(), sc.cutlass_ws.numel(),
          sms, 4, true, stream);
    else
      run_cutlass_w6a8<DownSwappedSK128x64, true>(
          xn_fp8_ptr, dw_raw->data_ptr<uint8_t>(), xn_sf_ptr, ds_packed->data_ptr<uint8_t>(),
          d_ptr, cm, Rank, Input, sc.cutlass_ws.data_ptr<uint8_t>(), sc.cutlass_ws.numel(),
          sms, 4, true, stream);

    // K3: silu_quant_h_and_inj (reduces injection partials in stream order)
    if (hi)
      launch_pdl(true, silu_quant_h_and_inj_kernel<true, true>, dim3(cm), 256, 0, stream,
                 d_ptr, sc.inj_f32.data_ptr<float>(), h_fp8_ptr, h_sf_ptr, logits_c, cm);
    else
      launch_pdl(true, silu_quant_h_and_inj_kernel<false, true>, dim3(cm), 256, 0, stream,
                 d_ptr, sc.inj_f32.data_ptr<float>(), h_fp8_ptr, h_sf_ptr, nullptr, cm);

    // K4: CUTLASS TMA Cooperative W6A8 Up
    if (cm <= 128)
      run_cutlass_w6a8<UpSwappedCoop128x64, true>(
          h_fp8_ptr, uw_raw->data_ptr<uint8_t>(), h_sf_ptr, us_packed->data_ptr<uint8_t>(),
          g_ptr, cm, Input, Rank, sc.cutlass_ws.data_ptr<uint8_t>(), sc.cutlass_ws.numel(),
          sms, 1, true, stream);
    else
      run_cutlass_w6a8<UpNormalCoop128x128, false>(
          h_fp8_ptr, uw_raw->data_ptr<uint8_t>(), h_sf_ptr, us_packed->data_ptr<uint8_t>(),
          g_ptr, cm, Input, Rank, sc.cutlass_ws.data_ptr<uint8_t>(), sc.cutlass_ws.numel(),
          sms, 1, true, stream);

    // K5: gate_mix_quant_fast (+ optional se_gate)
    auto launch_k5_lg = [&]<bool E, bool SE>() {
      launch_pdl(true, gate_mix_quant_fast_kernel<E, SE, true>, dim3(cm * 2), 128, 0, stream,
                 xn_ptr, g_ptr, seg_w_ptr, xmix_c, xfp8_c, xsf_c,
                 sc.se_partials.data_ptr<float>(), sc.se_counters.data_ptr<int>(), seg_out_c, cm);
    };
    if (emit_mxfp8 && hse)       launch_k5_lg.template operator()<true, true>();
    else if (emit_mxfp8 && !hse) launch_k5_lg.template operator()<true, false>();
    else if (!emit_mxfp8 && hse) launch_k5_lg.template operator()<false, true>();
    else                         launch_k5_lg.template operator()<false, false>();
  }

  return {res_out, x_mix, x_fp8, x_sf, logits, se_out};
}

std::tuple<at::Tensor, std::optional<at::Tensor>> gr_meta(
    const at::Tensor& xn, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const std::optional<at::Tensor>& injection, c10::string_view) {
  auto m = xn.sym_size(0);
  return {xn.new_empty_symint({m, Hidden}),
          injection ? std::make_optional(xn.new_empty_symint({m, Streams})) : std::nullopt};
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>,
           std::optional<at::Tensor>, std::optional<at::Tensor>>
gr_forward_meta(
    const at::Tensor& res, const std::optional<at::Tensor>& prev_y,
    const std::optional<at::Tensor>&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>& injection,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>& se_gate_w, double, bool emit_mxfp8, c10::string_view, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&) {
  auto m = res.sym_size(0);
  auto res_out = prev_y ? res.new_empty_symint({m, Input}) : res;
  auto x_mix = res.new_empty_symint({m, Hidden});
  std::optional<at::Tensor> x_fp8, x_sf;
  if (emit_mxfp8) {
    auto padded_m = ((m + 127) / 128) * 128;
    x_fp8 = res.new_empty_symint({m, Hidden}, res.options().dtype(at::kByte));
    x_sf = res.new_empty_symint({padded_m * (Hidden / 32)}, res.options().dtype(at::kByte));
  }
  auto logits = injection ? std::make_optional(res.new_empty_symint({m, Streams})) : std::nullopt;
  auto se_out = se_gate_w ? std::make_optional(res.new_empty_symint({m, 1})) : std::nullopt;
  return {res_out, x_mix, x_fp8, x_sf, logits, se_out};
}

}  // namespace

TORCH_LIBRARY_IMPL(mxfp6, Meta, m) {
  m.impl("qwen4_gr_decode", &gr_meta);
  m.impl("qwen4_gr_forward", &gr_forward_meta);
}

TORCH_LIBRARY_FRAGMENT(mxfp6, m) {
  m.def(
      "qwen4_gr_decode(Tensor xn, Tensor down, Tensor ds, Tensor up, Tensor us, Tensor? "
      "injection=None, str schedule=\"auto\") -> (Tensor, Tensor?)");
  m.def(
      "qwen4_gr_forward(Tensor res, Tensor? prev_y, Tensor? prev_inj, Tensor norm_w, "
      "Tensor down, Tensor ds, Tensor up, Tensor us, Tensor? injection=None, "
      "Tensor? dw_raw=None, Tensor? ds_packed=None, Tensor? uw_raw=None, Tensor? us_packed=None, "
      "Tensor? se_gate_w=None, float eps=1e-6, bool emit_mxfp8=True, str schedule=\"auto\", Tensor(a!)? tp2_recv=None, Tensor(b!)? tp2_send=None, Tensor(c!)? tp2_epochs=None) -> "
      "(Tensor, Tensor, Tensor?, Tensor?, Tensor?, Tensor?)");
}

TORCH_LIBRARY_IMPL(mxfp6, CUDA, m) {
  m.impl("qwen4_gr_decode", &fused_gr);
  m.impl("qwen4_gr_forward", &fused_gr_forward);
}
