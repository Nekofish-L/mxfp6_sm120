#pragma once

#include "cutlass/util/packed_stride.hpp"
#include "mxfp6_gemm/kernel_normal.hpp"
#include "mxfp6_gemm/kernel_swapped.hpp"

namespace mxfp8_release_detail {

using FP8 = mxfp6_gemm::ElementPairA8;
using Coop = cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120;
using Ping = cutlass::gemm::KernelTmaWarpSpecializedPingpongMxf8f6f4Sm120;
using Dynamic = cutlass::gemm::PersistentScheduler;
using Static = cutlass::gemm::StaticPersistentScheduler;
using StreamK = cutlass::gemm::StreamKScheduler;

// A distinct device type prevents symbol sharing with other kernel configs.
template <class Base>
struct ReleaseDevice : Base {};

template <class Base>
struct ReleaseConfig : Base {
  using GemmKernel = ReleaseDevice<typename Base::GemmKernel>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <int M, int N, int K = 128, class Schedule = Coop,
          class Scheduler = Dynamic, class Stages = void>
using Swapped = mxfp6_gemm::swapped::KernelConfig<
    cute::Int<M>, cute::Int<N>, cute::Int<K>, Schedule,
    cutlass::epilogue::collective::EpilogueTileAuto, Scheduler, Stages,
    FP8, FP8, cutlass::bfloat16_t>;

template <int M, int N, int K = 128, class Schedule = Coop,
          class Scheduler = Dynamic, class Stages = void>
using Normal = mxfp6_gemm::normal::KernelConfig<
    cute::Int<M>, cute::Int<N>, cute::Int<K>, Schedule,
    Scheduler, Stages, FP8, FP8, cutlass::bfloat16_t>;

}  // namespace mxfp8_release_detail
