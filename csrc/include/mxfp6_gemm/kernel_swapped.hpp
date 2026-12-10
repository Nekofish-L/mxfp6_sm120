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
struct KernelConfig {
  using ElementPairA = ElementPairA_;
  using ElementPairB = ElementPairB_;
  using ElementA = typename ElementPairA::DataType;
  using ElementB = typename ElementPairB::DataType;
  using ElementSF = typename ElementPairA::ScaleFactorType;
  using ElementC = void;
  using ElementD = ElementD_;
  using ElementAccumulator = float;
  using ElementCompute = float;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::ColumnMajor;

  static constexpr int AlignmentA = 128;
  static constexpr int AlignmentB = 128;
  static constexpr int AlignmentC = 0;
  static constexpr int AlignmentD =
      128 / cutlass::sizeof_bits<ElementD>::value;

  using ArchTag = cutlass::arch::Sm120;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using TileShape = cute::Shape<TileM_, TileN_, TileK_>;
  using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using MainloopSchedule = MainloopSchedule_;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      TileShape,
      ClusterShape,
      EpilogueTile_,
      ElementAccumulator,
      ElementCompute,
      ElementC,
      LayoutC,
      AlignmentC,
      ElementD,
      LayoutD,
      AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementPairA,
      LayoutA,
      AlignmentA,
      ElementPairB,
      LayoutB,
      AlignmentB,
      ElementAccumulator,
      TileShape,
      ClusterShape,
      cute::conditional_t<
          cute::is_void_v<StageCount_>,
          cutlass::gemm::collective::StageCountAutoCarveout<
              static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
          StageCount_>,
      MainloopSchedule>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      TileScheduler_>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;
  using BlockScaledConfig = typename CollectiveMainloop::Sm1xxBlkScaledConfig;
  static constexpr bool IsStreamK =
      cute::is_same_v<TileScheduler_, cutlass::gemm::StreamKScheduler>;

  template <class NewElementD>
  using RebindOutput = KernelConfig<
      TileM_, TileN_, TileK_, MainloopSchedule_, EpilogueTile_,
      TileScheduler_, StageCount_, ElementPairA_, ElementPairB_, NewElementD>;
};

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
