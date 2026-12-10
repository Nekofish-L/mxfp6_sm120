#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cute/tensor.hpp"

namespace mxfp6_gemm {

using ElementPairW6 = cutlass::mx_float6_t<cutlass::float_e3m2_t>;
using ElementPairA8 = cutlass::mx_float8_t<cutlass::float_e4m3_t>;

namespace detail {

template <class TileM_, class TileN_, class TileK_, class LayoutCD_,
          class MainloopSchedule_,
          class EpilogueTile_ = cutlass::epilogue::collective::EpilogueTileAuto,
          class TileScheduler_ = void, class StageCount_ = void,
          class ElementPairA_ = mxfp6_gemm::ElementPairA8,
          class ElementPairB_ = mxfp6_gemm::ElementPairW6,
          class ElementD_ = cutlass::half_t>
struct BlockScaledKernelConfig {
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
  using LayoutC = LayoutCD_;
  using LayoutD = LayoutCD_;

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
  using RebindOutput = BlockScaledKernelConfig<
      TileM_, TileN_, TileK_, LayoutCD_, MainloopSchedule_, EpilogueTile_,
      TileScheduler_, StageCount_, ElementPairA_, ElementPairB_, NewElementD>;
};

}  // namespace detail

}  // namespace mxfp6_gemm
