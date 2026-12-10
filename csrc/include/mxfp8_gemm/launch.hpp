#pragma once
#include <c10/cuda/CUDACachingAllocator.h>
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"
#include "mxfp8_gemm/validation.hpp"
#include "mxfp8_gemm/workspace.hpp"
#include "mxfp_common/launch_utils.cuh"
#include "mxfp_common/pdl.cuh"
namespace mxfp8_common {
template<class Kernel,bool Swap,int CtaMultiplier=1>
int64_t launch(at::Tensor const& a,at::Tensor const& b,at::Tensor const& sa,at::Tensor const& sb,
            at::Tensor const& out,int splits,int swizzle,
            std::optional<at::Tensor> const& persistent, bool query, int sms=0, int raster=0,
            bool use_pdl=false) {
  using Gemm=typename Kernel::Gemm;
  using Config=typename Kernel::BlockScaledConfig;
  int m=Swap?b.size(0):a.size(0), n=Swap?a.size(0):b.size(0), k=a.size(1);
  auto problem=cute::make_shape(m,n,k,1);
  auto da=cutlass::make_cute_packed_stride(typename Kernel::StrideA{},cute::make_shape(m,k,1));
  auto db=cutlass::make_cute_packed_stride(typename Kernel::StrideB{},cute::make_shape(n,k,1));
  auto dc=cutlass::make_cute_packed_stride(typename Kernel::StrideC{},cute::make_shape(m,n,1));
  auto dd=cutlass::make_cute_packed_stride(typename Kernel::StrideD{},cute::make_shape(m,n,1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,problem,
    {reinterpret_cast<typename Kernel::ElementA const*>((Swap?b:a).data_ptr()),da,
     reinterpret_cast<typename Kernel::ElementB const*>((Swap?a:b).data_ptr()),db,
     reinterpret_cast<typename Kernel::ElementSF const*>((Swap?sb:sa).data_ptr()),Config::tile_atom_to_shape_SFA(problem),
     reinterpret_cast<typename Kernel::ElementSF const*>((Swap?sa:sb).data_ptr()),Config::tile_atom_to_shape_SFB(problem)},
    {{1.f,0.f},nullptr,dc,reinterpret_cast<typename Kernel::ElementD*>(out.data_ptr()),dd}};
  args.hw_info.device_id=a.get_device();
  auto const* props = at::cuda::getDeviceProperties(a.get_device());
  int physical_sms = props->multiProcessorCount;
  TORCH_CHECK(sms>=0 && sms<=physical_sms,"Invalid SM count");
  static_assert(CtaMultiplier==1 || !Kernel::IsStreamK,
                "Extra CTA waves are only supported by the static scheduler");
  // Static scheduling uses sm_count as its grid cap. More independent CTAs
  // can fill spare occupancy when a short-K tile uses little shared memory.
  args.hw_info.sm_count=(sms>0?sms:physical_sms)*CtaMultiplier;
  args.scheduler.max_swizzle_size=swizzle;
  using Raster = decltype(args.scheduler.raster_order);
  TORCH_CHECK(raster >= 0 && raster <= 2, "Invalid raster order");
  args.scheduler.raster_order = raster == 1 ? Raster::AlongM :
                               raster == 2 ? Raster::AlongN : Raster::Heuristic;
  if constexpr(Kernel::IsStreamK) {
    using Mode=cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90StreamKParams::DecompositionMode;
    args.scheduler.splits=splits;
    args.scheduler.decomposition_mode=splits>1?Mode::SplitK:Mode::Heuristic;
  }
  Gemm gemm;
  auto status=gemm.can_implement(args);
  TORCH_CHECK(status==cutlass::Status::kSuccess,"MXFP8 can_implement: ",cutlassGetStatusString(status));
  TORCH_CHECK(Kernel::GemmKernel::SharedStorageSize <= props->sharedMemPerBlockOptin,
      "MXFP8 can_implement: tile exceeds shared memory capacity");
  int64_t bytes = Gemm::get_workspace_size(args);
  if(query) return bytes;
  auto stream=at::cuda::getCurrentCUDAStream(a.get_device());
  mxfp_common::WorkspaceSelection selected;
  if (!persistent.has_value()) {
    selected = mxfp8_runtime::workspace_pool().select_workspace(
        a.get_device(), stream.stream(), mxfp_common::get_workspace_layout<Kernel>(args));
  }
  at::Tensor workspace;
  bool record_temp_workspace = false;
  if(persistent.has_value() || selected.persistent) {
    workspace=persistent.has_value()?*persistent:selected.owner;
    TORCH_CHECK(workspace.device()==a.device() && workspace.scalar_type()==at::kByte &&
                workspace.is_contiguous() && workspace.numel()>=bytes,"Invalid MXFP8 workspace");
    using GK=typename Kernel::GemmKernel;
    mxfp_common::configure_dynamic_smem<GK, GK::SharedStorageSize>(
        cutlass::device_kernel<GK>, a.get_device());
    status=gemm.update(args,selected.persistent?selected.pointer:workspace.data_ptr());
  } else {
    workspace=at::empty({bytes},a.options().dtype(at::kByte));
    status=gemm.initialize(args,workspace.data_ptr(),stream);
    record_temp_workspace = bytes > 0;
  }
  TORCH_CHECK(status==cutlass::Status::kSuccess,"MXFP8 initialize: ",cutlassGetStatusString(status));
  status=gemm.run(stream, nullptr, use_pdl);
  TORCH_CHECK(status==cutlass::Status::kSuccess,"MXFP8 launch: ",cutlassGetStatusString(status));
  if(record_temp_workspace) {
    c10::cuda::CUDACachingAllocator::recordStream(workspace.storage().data_ptr(),stream);
  }
  return bytes;
}
}
