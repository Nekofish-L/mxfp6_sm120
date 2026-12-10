#pragma once

#include "mxfp6_gemm/kernel.hpp"

namespace mxfp6_gemm::swapped {

// Compute D.T = B @ A.T. This turns the small batch dimension into the MMA N
// dimension and stores column-major [N,M] directly into row-major [M,N].
template <class TileM_, class TileN_, class TileK_, class MainloopSchedule_,
          class EpilogueTile_ = cutlass::epilogue::collective::EpilogueTileAuto,
          class TileScheduler_ = void, class StageCount_ = void,
          class ElementPairA_ = mxfp6_gemm::ElementPairW6,
          class ElementPairB_ = mxfp6_gemm::ElementPairA8,
          class ElementD_ = cutlass::half_t>
using KernelConfig = mxfp6_gemm::detail::BlockScaledKernelConfig<
    TileM_, TileN_, TileK_, cutlass::layout::ColumnMajor, MainloopSchedule_,
    EpilogueTile_, TileScheduler_, StageCount_, ElementPairA_, ElementPairB_,
    ElementD_>;

// Mixed W6A8 swapped path for D.T = W6 @ A8.T.
// Pruned to the single non-dominated swapped CUTLASS kernel (64x128 logical
// cooperative tile for transition & half-tile M%128 in [1..64]); small-batch
// decode M<=64 is handled by custom w6a8_small_batch kernels.
using KernelW6A8_128x64Stage3Cooperative = KernelConfig<
    cute::_128, cute::_64, cute::_128,
    cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120,
    cutlass::epilogue::collective::EpilogueTileAuto,
    cutlass::gemm::PersistentScheduler,
    cutlass::gemm::collective::StageCount<3>>;
}  // namespace mxfp6_gemm::swapped
