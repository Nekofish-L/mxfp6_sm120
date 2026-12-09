#ifndef NDEBUG
#define NDEBUG
#endif
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include "cutlass/util/packed_stride.hpp"
#include "mxfp6_gemm/kernel_swapped.hpp"
#include "mxfp6_gemm/kernel_normal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "mxfp8_gemm/launch.hpp"

namespace mxfp8_release_core {
using FP8 = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using Coop = cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120;
using Ping = cutlass::gemm::KernelTmaWarpSpecializedPingpongMxf8f6f4Sm120;
using Static = cutlass::gemm::StaticPersistentScheduler;
using StreamK = cutlass::gemm::StreamKScheduler;
template<int M,int N,int K,class Schedule=Coop,class Scheduler=Static,class Stages=void>
using Swapped = mxfp6_gemm::swapped::KernelConfig<cute::Int<M>,cute::Int<N>,cute::Int<K>,Schedule,
    cutlass::epilogue::collective::EpilogueTileAuto,Scheduler,Stages,FP8,FP8,cutlass::bfloat16_t>;
template<int M,int N,int K,class Schedule=Ping,class Scheduler=Static,class Stages=void>
using Normal = mxfp6_gemm::normal::KernelConfig<cute::Int<M>,cute::Int<N>,cute::Int<K>,Schedule,
    Scheduler,Stages,FP8,FP8,cutlass::bfloat16_t>;

template<class Base> struct ReleaseDevice : Base {};
template<class Base> struct ReleaseConfig : Base {
  using GemmKernel=ReleaseDevice<typename Base::GemmKernel>;
  using Gemm=cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};
using mxfp8_common::launch;

int64_t mm_out(at::Tensor const& a,at::Tensor const& b,at::Tensor const& sa,at::Tensor const& sb,
            at::Tensor const& out,int64_t tactic,int64_t splits,int64_t swizzle,
            std::optional<at::Tensor> persistent, bool query, int64_t sms) {
  // 800/900/1000 + base select heuristic/AlongM/AlongN raster.
  int raster = int(tactic / 100) - 8;
  TORCH_CHECK(raster >= 0 && raster <= 2, "Unknown release tactic");
  tactic %= 100;
  mxfp8_common::validate(a,b,sa,sb,out);
  mxfp8_common::validate_scheduler(splits,swizzle);
  c10::cuda::CUDAGuard guard(a.device());
#define RUN(ID,SWAP,...) case ID: return launch<ReleaseConfig<__VA_ARGS__>,SWAP>(a,b,sa,sb,out,splits,swizzle,persistent,query,sms,raster)
  switch(tactic) {
    RUN(9,false,Normal<128,128,128>);
    RUN(15,false,Normal<128,64,128,Coop,StreamK>);
    RUN(16,false,Normal<128,128,128,Coop,StreamK>);
    default: TORCH_CHECK(false,"Unknown MXFP8 tactic ",tactic);
  }
#undef RUN
}
} // namespace mxfp8_sm120
