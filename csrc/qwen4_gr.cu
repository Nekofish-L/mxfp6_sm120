#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "cute/arch/mma_sm120.hpp"

namespace {
using BFloat = __nv_bfloat16;
using Mma =
    cute::SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<cutlass::float_e3m2_t, cutlass::float_e4m3_t,
                                                  float, cutlass::float_ue8m0_t, 32>;
constexpr int Hidden = 2048, Streams = 4, Input = Hidden * Streams, Rank = 256;
constexpr int Chunk = 256, Splits = Input / Chunk, Warps = 4;
constexpr unsigned Mask = 0xffffffffu;

struct Weight {
  const uint4* values;     // [N/16, K/128, 3, 32 lanes]
  const unsigned* scales;  // four consecutive scale bytes per row
};

__device__ unsigned expand4(unsigned bits) {
  return (bits & 0x3fu) | ((bits << 2) & 0x3f00u) | ((bits << 4) & 0x3f0000u) |
         ((bits << 6) & 0x3f000000u);
}

struct Fragment {
  unsigned a, b, c;
  __device__ void apply(float (&acc)[4], uint2 x, unsigned ws, unsigned xs) const {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    Mma::fma(acc[0], acc[1], acc[2], acc[3], expand4(a), expand4(__funnelshift_r(a, b, 24)),
             expand4(__funnelshift_r(b, c, 16)), expand4(c >> 8), x.x, x.y, acc[0], acc[1], acc[2],
             acc[3], uint8_t(ws), uint8_t(xs));
#else
    asm volatile("trap;");
#endif
  }
};

struct Slab {
  Fragment f[4];
  unsigned scales;
  __device__ Slab(Weight w, int tile) {
    int lane = threadIdx.x % 32;
    const uint4* data = w.values + tile * 96 + lane;
    uint4 lo = data[0], mid = data[32], hi = data[64];
    f[0] = {lo.x, lo.y, lo.z};
    f[1] = {lo.w, mid.x, mid.y};
    f[2] = {mid.z, mid.w, hi.x};
    f[3] = {hi.y, hi.z, hi.w};
    scales = w.scales[tile * 16 + lane / 4 + (lane % 2) * 8];
  }
};

// Each warp owns one contiguous group of 32. Keep vLLM's UE8M0 ceil rule.
__device__ uint8_t quantize(float x, uint8_t& scale) {
  float mag = fmaxf(0.f, fabsf(x));
#pragma unroll
  for (int d = 16; d; d /= 2) mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, d));
  float raw = fmaxf(mag * (1.f / 448.f), 1.e-30f);
  unsigned bits = (__float_as_uint(raw) + 0x007fffffu) & 0x7f800000u;
  scale = bits >> 23;
  return __nv_cvt_float_to_fp8(x / __uint_as_float(bits), __NV_SATFINITE, __NV_E4M3);
}

__device__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

struct Arguments {
  const BFloat* xn;
  Weight down, up;
  const BFloat* injection;
  float* partial;  // [Splits,M,Rank+Streams]
  uint8_t* low;
  uint8_t* low_scales;
  BFloat* mixed;
  BFloat* logits;
  int m;
};

// Independent BF16 injection work shares the first grid with MXFP6 down.
__device__ void injection_partial(Arguments p, int job) {
  int lane = threadIdx.x % 32;
  constexpr int stride = Rank + Streams;
  int split = job % Splits, first = job / Splits * 16;
  int row = first + lane / 4, branch = lane / 4;
  float acc[4] = {};
#pragma unroll
  for (int k = 0; k < Chunk; k += 16) {
    int col = split * Chunk + k + lane % 4 * 2;
    unsigned a[4] = {}, b[2] = {};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (row + h * 8 < p.m) {
        const auto ptr = p.xn + (row + h * 8) * Input + col;
        a[h] = *reinterpret_cast<const unsigned*>(ptr);
        a[h + 2] = *reinterpret_cast<const unsigned*>(ptr + 8);
      }
    }
    if (branch < Streams) {
      const auto ptr = p.injection + branch * Input + col;
      b[0] = *reinterpret_cast<const unsigned*>(ptr);
      b[1] = *reinterpret_cast<const unsigned*>(ptr + 8);
    }
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    int t = row + (v / 2) * 8, c = (lane % 4) * 2 + v % 2;
    if (t < p.m && c < Streams) p.partial[(split * p.m + t) * stride + Rank + c] = acc[v];
  }
}

template <int TokenGroups>
__device__ void down_partials(Arguments p) {
  __shared__ __align__(16) uint8_t q[8 * TokenGroups][Chunk];
  __shared__ uint8_t scales[8 * TokenGroups][Chunk / 32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  constexpr int token_step = 8 * TokenGroups;
  int token_tiles = (p.m + token_step - 1) / token_step;
  constexpr int channel_tiles = Rank / (16 * Warps);
  constexpr int stride = Rank + Streams;
  int injection_jobs = p.injection ? ((p.m + 15) / 16) * Splits : 0;
  int injection_blocks = (injection_jobs + Warps - 1) / Warps;
  for (int work = blockIdx.x; work < injection_blocks + token_tiles * Splits * channel_tiles;
       work += gridDim.x) {
    if (work < injection_blocks) {
      int job = work * Warps + warp;
      if (job < injection_jobs) injection_partial(p, job);
      continue;
    }
    int task = work - injection_blocks;
    int split = task % Splits;
    int tile = task / Splits % channel_tiles;
    int first_token = (task / (Splits * channel_tiles)) * token_step;
    // Four neighboring lanes quantize a group. Each reads eight BF16s in
    // one transaction and writes the two registers consumed by its MMA lane.
    for (int i = threadIdx.x; i < token_step * Chunk / 8; i += blockDim.x) {
      int token = i / (Chunk / 8), k = i % (Chunk / 8) * 8;
      uint4 raw = {};
      if (first_token + token < p.m)
        raw = *reinterpret_cast<const uint4*>(p.xn + (first_token + token) * Input + split * Chunk +
                                              k);
      const BFloat* values = reinterpret_cast<const BFloat*>(&raw);
      float mag = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) mag = fmaxf(mag, fabsf(float(values[j])));
      mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 1));
      mag = fmaxf(mag, __shfl_xor_sync(Mask, mag, 2));
      unsigned bits =
          (__float_as_uint(fmaxf(mag * (1.f / 448.f), 1.e-30f)) + 0x007fffffu) & 0x7f800000u;
      float inverse = 1.f / __uint_as_float(bits);
      uint2 packed;
      auto pairs = reinterpret_cast<uint16_t*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        pairs[j] = __nv_cvt_float2_to_fp8x2(
            make_float2(float(values[2 * j]) * inverse, float(values[2 * j + 1]) * inverse),
            __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint2*>(&q[token][k]) = packed;
      if (lane % 4 == 0) scales[token][k / 32] = bits >> 23;
    }
    __syncthreads();
    int out_tile = tile * Warps + warp;
    float acc[TokenGroups][4] = {};
#pragma unroll
    for (int g = 0; g < Chunk / 128; ++g) {
      Slab slab(p.down, out_tile * (Input / 128) + split * (Chunk / 128) + g);
#pragma unroll
      for (int t = 0; t < TokenGroups; ++t) {
        int r = t * 8 + lane / 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint2 x = *reinterpret_cast<const uint2*>(&q[r][g * 128 + j * 32 + lane % 4 * 8]);
          slab.f[j].apply(acc[t], x, slab.scales >> (8 * j), scales[r][g * 4 + j]);
        }
      }
    }
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        int t = first_token + group * 8 + (lane % 4) * 2 + v % 2;
        int c = out_tile * 16 + lane / 4 + (v / 2) * 8;
        if (t < p.m) p.partial[(split * p.m + t) * stride + c] = acc[group][v];
      }
    }
    __syncthreads();
  }
}

__device__ void reduce_silu_quant(Arguments p) {
  constexpr int stride = Rank + Streams;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int warp_id = blockIdx.x * Warps + warp, warp_count = gridDim.x * Warps;

  __shared__ float part[Warps][32];
  for (int job = blockIdx.x; job < p.m * (Rank / 32); job += gridDim.x) {
    int t = job / (Rank / 32), c = job % (Rank / 32) * 32 + lane;
    float sum = 0.f;
#pragma unroll
    for (int split = warp; split < Splits; split += Warps)
      sum += p.partial[(split * p.m + t) * stride + c];
    part[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += part[w][lane];
      float z = float(__float2bfloat16_rn(sum)) / Streams;
      uint8_t scale;
      p.low[t * Rank + c] = quantize(float(__float2bfloat16_rn(z * sigmoid(z))), scale);
      if (!lane) p.low_scales[job] = scale;
    }
    __syncthreads();
  }
  if (p.injection) {
    for (int job = warp_id; job < p.m * Streams; job += warp_count) {
      float sum = p.partial[(lane * p.m + job / Streams) * stride + Rank + job % Streams];
#pragma unroll
      for (int d = 16; d; d /= 2) sum += __shfl_down_sync(Mask, sum, d);
      if (!lane) p.logits[job] = __float2bfloat16_rn(sum);
    }
  }
}

template <int TokenGroups>
__device__ void up_gate_mix(Arguments p) {
  constexpr int token_step = 8 * TokenGroups;
  int token_tiles = (p.m + token_step - 1) / token_step;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

  // Each warp handles one residual branch. Shared memory transposes its
  // gate fragment so adjacent threads finish adjacent hidden channels.
  __shared__ float gates[Streams][token_step][16];
  for (int job = blockIdx.x; job < token_tiles * (Hidden / 16); job += gridDim.x) {
    int tile = job % (Hidden / 16), first = job / (Hidden / 16) * token_step;
    float acc[TokenGroups][4] = {};
#pragma unroll
    for (int g = 0; g < Rank / 128; ++g) {
      Slab slab(p.up, (warp * (Hidden / 16) + tile) * (Rank / 128) + g);
#pragma unroll
      for (int t = 0; t < TokenGroups; ++t) {
        int r = min(first + t * 8 + lane / 4, p.m - 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint2 x =
              *reinterpret_cast<const uint2*>(p.low + r * Rank + g * 128 + j * 32 + lane % 4 * 8);
          slab.f[j].apply(acc[t], x, slab.scales >> (8 * j),
                          p.low_scales[r * (Rank / 32) + g * 4 + j]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < TokenGroups; ++t) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        int r = t * 8 + (lane % 4) * 2 + v % 2, c = lane / 4 + (v / 2) * 8;
        gates[warp][r][c] = sigmoid(float(__float2bfloat16_rn(acc[t][v])));
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < token_step * 16; i += blockDim.x) {
      int t = first + i / 16, c = tile * 16 + i % 16;
      if (t < p.m) {
        float mix = 0.f;
#pragma unroll
        for (int branch = 0; branch < Streams; ++branch)
          mix = fmaf(gates[branch][i / 16][i % 16], float(p.xn[t * Input + branch * Hidden + c]),
                     mix);
        p.mixed[t * Hidden + c] = __float2bfloat16_rn(mix / Streams);
      }
    }
    __syncthreads();
  }
}

// Only the single- and two-launch schedules need a cooperative grid. Stream
// ordering supplies the producer/consumer boundary between ordinary kernels.
template <int Groups, bool IncludeDown, bool IncludeUp>
__global__ void cooperative_gr(Arguments p) {
  if constexpr (IncludeDown) {
    down_partials<Groups>(p);
    cooperative_groups::this_grid().sync();
  }
  reduce_silu_quant(p);
  if constexpr (IncludeUp) {
    cooperative_groups::this_grid().sync();
    up_gate_mix<Groups>(p);
  }
}

template <int Groups>
__global__ void split_down(Arguments p) {
  down_partials<Groups>(p);
}
__global__ void finish_down(Arguments p) { reduce_silu_quant(p); }
template <int Groups>
__global__ void project_up(Arguments p) {
  up_gate_mix<Groups>(p);
}

template <int Groups>
void launch(Arguments p, int sms, cudaStream_t stream, c10::string_view schedule) {
  constexpr int threads = 32 * Warps;
  int token_tiles = (p.m + 8 * Groups - 1) / (8 * Groups);
  int injection_blocks = p.injection ? ((p.m + 15) / 16) * Splits / Warps : 0;
  bool separate_down = schedule == "three" || schedule == "after_partials";
  if (separate_down) {
    split_down<Groups>
        <<<token_tiles * Splits*(Rank / (16 * Warps)) + injection_blocks, threads, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (schedule == "three") {
    finish_down<<<p.m*(Rank / 32), threads, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((p.m > 32 ? 3 : 2) * sms);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto kernel = separate_down          ? cooperative_gr<Groups, false, true>
                  : schedule == "single" ? cooperative_gr<Groups, true, true>
                                         : cooperative_gr<Groups, true, false>;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
    if (schedule != "after_quant") return;
  }
  project_up<Groups><<<token_tiles*(Hidden / 16), threads, 0, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, std::optional<at::Tensor>> fused_gr(
    const at::Tensor& xn, const at::Tensor& down, const at::Tensor& ds, const at::Tensor& up,
    const at::Tensor& us, const std::optional<at::Tensor>& injection, c10::string_view schedule) {
  TORCH_CHECK(xn.is_cuda() && xn.scalar_type() == at::kBFloat16 && xn.is_contiguous() &&
                  xn.dim() == 2 && xn.size(0) >= 1 && xn.size(0) <= 64 && xn.size(1) == Input,
              "expected contiguous CUDA BF16 normalized input [1..64,8192]");
  c10::cuda::CUDAGuard guard(xn.device());
  auto props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 12 && props->minor == 0, "Qwen4 GR requires SM120");
  TORCH_CHECK(schedule == "auto" || schedule == "single" || schedule == "after_quant" ||
                  schedule == "after_partials" || schedule == "three",
              "unknown Qwen4 GR launch schedule");
  if (schedule == "auto") {
    // SM120 decode measurements with the 81 Qwen4 GR weight pairs.
    schedule = "three";
    if (props->cooperativeLaunch && xn.size(0) <= 16)
      schedule = xn.size(0) == 1 ? "single" : "after_partials";
  }
  TORCH_CHECK(schedule == "three" || props->cooperativeLaunch,
              "selected GR schedule requires cooperative launch");
  auto aligned = [](const at::Tensor& tensor, size_t bytes) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % bytes == 0, "Qwen4 GR requires ",
                bytes, "-byte aligned storage");
  };
  aligned(xn, 16);
  auto check = [&](const at::Tensor& a, at::ScalarType type, at::IntArrayRef shape) {
    TORCH_CHECK(a.device() == xn.device() && a.scalar_type() == type && a.is_contiguous() &&
                    a.sizes() == shape,
                "invalid Qwen4 GR weight shape, device or dtype");
  };
  auto weight = [&](const at::Tensor& w, const at::Tensor& s, int n, int k) {
    check(w, at::kByte, {n / 16, k / 128, 3, 32, 16});
    check(s, at::kByte, {n / 16, k / 128, 16, 4});
    aligned(w, 16);
    aligned(s, 4);
    return Weight{reinterpret_cast<const uint4*>(w.data_ptr()),
                  reinterpret_cast<const unsigned*>(s.data_ptr())};
  };
  int m = xn.size(0);
  auto dw = weight(down, ds, Rank, Input), uw = weight(up, us, Input, Rank);
  if (injection) {
    check(*injection, at::kBFloat16, {Streams, Input});
    aligned(*injection, 4);
  }
  auto partial = at::empty({Splits, m, Rank + Streams}, xn.options().dtype(at::kFloat));
  auto low = at::empty({m, Rank}, xn.options().dtype(at::kByte));
  auto scales = at::empty({m, Rank / 32}, low.options());
  auto mixed = at::empty({m, Hidden}, xn.options());
  auto logits =
      injection ? std::make_optional(at::empty({m, Streams}, xn.options())) : std::nullopt;
  Arguments p{static_cast<const BFloat*>(xn.data_ptr()),
              dw,
              uw,
              injection ? static_cast<const BFloat*>(injection->data_ptr()) : nullptr,
              partial.data_ptr<float>(),
              low.data_ptr<uint8_t>(),
              scales.data_ptr<uint8_t>(),
              static_cast<BFloat*>(mixed.data_ptr()),
              logits ? static_cast<BFloat*>(logits->data_ptr()) : nullptr,
              m};
  auto stream = at::cuda::getCurrentCUDAStream();
  int small_cutoff = schedule == "three" ? 32 : 16;
  if (m <= small_cutoff)
    launch<1>(p, props->multiProcessorCount, stream, schedule);
  else
    launch<2>(p, props->multiProcessorCount, stream, schedule);
  return {mixed, logits};
}
std::tuple<at::Tensor, std::optional<at::Tensor>> gr_meta(
    const at::Tensor& xn, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const std::optional<at::Tensor>& injection, c10::string_view) {
  auto m = xn.sym_size(0);
  return {xn.new_empty_symint({m, Hidden}),
          injection ? std::make_optional(xn.new_empty_symint({m, Streams})) : std::nullopt};
}
}  // namespace

TORCH_LIBRARY_IMPL(mxfp6, Meta, m) { m.impl("qwen4_gr_decode", &gr_meta); }

TORCH_LIBRARY_FRAGMENT(mxfp6, m) {
  m.def(
      "qwen4_gr_decode(Tensor xn, Tensor down, Tensor ds, Tensor up, Tensor us, Tensor? "
      "injection=None, str schedule=\"auto\") -> (Tensor, Tensor?)");
}
TORCH_LIBRARY_IMPL(mxfp6, CUDA, m) { m.impl("qwen4_gr_decode", &fused_gr); }
