#pragma once

#include "mxfp6_gemm/kernel.hpp"

namespace mxfp6_gemm::normal {

template <class TileM_, class TileN_, class TileK_, class MainloopSchedule_,
          class TileScheduler_ = void, class StageCount_ = void,
          class ElementPairA_ = mxfp6_gemm::ElementPairA8,
          class ElementPairB_ = mxfp6_gemm::ElementPairW6,
          class ElementD_ = cutlass::half_t>
using KernelConfig = mxfp6_gemm::detail::BlockScaledKernelConfig<
    TileM_, TileN_, TileK_, cutlass::layout::RowMajor, MainloopSchedule_,
    cutlass::epilogue::collective::EpilogueTileAuto,
    TileScheduler_, StageCount_, ElementPairA_, ElementPairB_, ElementD_>;

// Mixed W6A8 path: packed E3M2 persistent weights with E4M3 activations.
// Pruned to the 3 non-dominated normal-orientation kernels (+ StaticCooperative
// retained for qwen4_gr.cu).
using KernelW6A8_128x128x128Pingpong = KernelConfig<
    cute::_128, cute::_128, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedPingpongMxf8f6f4Sm120>;
using KernelW6A8_128x128x128StaticCooperative = KernelConfig<
    cute::_128, cute::_128, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::gemm::StaticPersistentScheduler>;
using KernelW6A8_128x64x128StreamK = KernelConfig<
    cute::_128, cute::_64, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::gemm::StreamKScheduler>;
using KernelW6A8_128x128x128StreamK = KernelConfig<
    cute::_128, cute::_128, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::gemm::StreamKScheduler>;
}  // namespace mxfp6_gemm::normal
