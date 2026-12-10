#include "mxfp6_gemm/w6a8_moe_qwen35_fast.cuh"

namespace mxfp6_w6a8_qwen35_fast {

void launch_router_quant_fast(
    at::Tensor& quantized,
    at::Tensor& logical_scales,
    at::Tensor& routed_logits,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    at::Tensor& shared_gate,
    at::Tensor const& hidden,
    at::Tensor const& gate_weight,
    at::Tensor const* shared_gate_weight,
    bool renormalize,
    int device_index,
    cudaStream_t stream) {
  int const tokens = static_cast<int>(hidden.size(0));
  bool const separate_shared = shared_gate_weight != nullptr;
  int32_t* counter = get_router_counter(device_index, stream);

  auto const* hidden_ptr = reinterpret_cast<__nv_bfloat16 const*>(hidden.data_ptr());
  auto const* gate_ptr = reinterpret_cast<__nv_bfloat16 const*>(gate_weight.data_ptr());
  auto const* shared_ptr = separate_shared
      ? reinterpret_cast<__nv_bfloat16 const*>(shared_gate_weight->data_ptr())
      : nullptr;
  auto* q_ptr = quantized.data_ptr<uint8_t>();
  auto* ls_ptr = logical_scales.data_ptr<uint8_t>();
  auto* log_ptr = reinterpret_cast<__nv_bfloat16*>(routed_logits.data_ptr());
  auto* tw_ptr = topk_weights.data_ptr<float>();
  auto* ti_ptr = topk_ids.data_ptr<int32_t>();
  auto* sg_ptr = reinterpret_cast<__nv_bfloat16*>(shared_gate.data_ptr());

  auto run = [&]<int T, bool Sep>() {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(129);
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, router_quant_fast_kernel<T, Sep>,
        hidden_ptr, gate_ptr, shared_ptr, q_ptr, ls_ptr,
        log_ptr, tw_ptr, ti_ptr, sg_ptr, counter, renormalize));
  };

  if (separate_shared) {
    if (tokens == 1) run.template operator()<1, true>();
    else if (tokens == 2) run.template operator()<2, true>();
    else if (tokens == 4) run.template operator()<4, true>();
    else if (tokens == 8) run.template operator()<8, true>();
    else run.template operator()<16, true>();
  } else {
    if (tokens == 1) run.template operator()<1, false>();
    else if (tokens == 2) run.template operator()<2, false>();
    else if (tokens == 4) run.template operator()<4, false>();
    else if (tokens == 8) run.template operator()<8, false>();
    else run.template operator()<16, false>();
  }
}

void launch_w1_splitk_silu_mxfp8_fast(
    at::Tensor& output,
    at::Tensor& output_scales,
    at::Tensor const& activation,
    at::Tensor const& logical_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const* shared_weight,
    at::Tensor const* shared_weight_scales,
    at::Tensor const& topk_ids,
    bool include_shared,
    int device_index,
    cudaStream_t stream) {
  int const tokens = static_cast<int>(activation.size(0));
  bool const separate_shared = shared_weight != nullptr;
  int const experts = static_cast<int>(weight.size(0));
  constexpr int kPairBlocks = kInter / 32;  // 8
  constexpr int kStageBytes = ((64 * 256 + 8 * 256 + 64 * 8) + 1023) / 1024 * 1024;  // 19456
  constexpr int kSmemBytes = kStageBytes * 2;  // 38912 <= 48 KiB -> 2 CTAs/SM!

  auto mw = make_fp6_tma_3d(const_cast<void*>(weight.data_ptr()), int64_t(experts) * kGateUp, kHidden, 32, 256);
  CUtensorMap mw_shared{};
  if (separate_shared) {
    mw_shared = make_fp6_tma_3d(const_cast<void*>(shared_weight->data_ptr()), kGateUp, kHidden, 32, 256);
  }

  auto const* act_ptr = static_cast<uint8_t const*>(activation.data_ptr());
  auto const* ls_ptr = logical_scales.data_ptr<uint8_t>();
  auto const* ws_ptr = weight_scales.data_ptr<uint8_t>();
  auto const* sws_ptr = separate_shared ? shared_weight_scales->data_ptr<uint8_t>() : nullptr;
  auto const* ids_ptr = topk_ids.data_ptr<int32_t>();
  auto* out_ptr = output.data_ptr<uint8_t>();
  auto* os_ptr = output_scales.data_ptr<uint8_t>();

  auto run = [&]<int T, int Splits, bool IncSh, bool SepSh>() {
    int const grid_blocks = T * (IncSh ? 9 : 8) * kPairBlocks * Splits;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid_blocks);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    if constexpr (Splits > 1) {
      attrs[1].id = cudaLaunchAttributeClusterDimension;
      attrs[1].val.clusterDim.x = Splits;
      attrs[1].val.clusterDim.y = 1;
      attrs[1].val.clusterDim.z = 1;
      cfg.numAttrs = 2;
    } else {
      cfg.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, w1_splitk_silu_tma_kernel<T, Splits, IncSh, SepSh>,
        act_ptr, ls_ptr, ws_ptr, sws_ptr, ids_ptr, out_ptr, os_ptr, mw, mw_shared));
  };

  if (separate_shared) {
    if (tokens == 1) run.template operator()<1, 4, true, true>();
    else if (tokens == 2) run.template operator()<2, 2, true, true>();
    else run.template operator()<4, 1, true, true>();
  } else if (include_shared) {
    if (tokens == 1) run.template operator()<1, 4, true, false>();
    else if (tokens == 2) run.template operator()<2, 2, true, false>();
    else if (tokens == 4) run.template operator()<4, 1, true, false>();
    else run.template operator()<8, 1, true, false>();
  } else {
    if (tokens == 1) run.template operator()<1, 4, false, false>();
    else if (tokens == 2) run.template operator()<2, 2, false, false>();
    else if (tokens == 4) run.template operator()<4, 1, false, false>();
    else run.template operator()<8, 1, false, false>();
  }
}

void launch_w2_splitk_reduce_b1_fast(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& logical_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const* shared_weight,
    at::Tensor const* shared_weight_scales,
    at::Tensor const& topk_ids,
    at::Tensor const& topk_weights,
    at::Tensor const& shared_gate,
    int device_index,
    cudaStream_t stream) {
  bool const separate_shared = shared_weight != nullptr;
  int const experts = static_cast<int>(weight.size(0));
  constexpr int kSmemBytes = 9 * 16 * 128 + 9 * 8 * 128;  // 27648 B

  auto mw = make_fp6_tma_3d(const_cast<void*>(weight.data_ptr()), int64_t(experts) * kHidden, kInter, 16, 128);
  CUtensorMap mw_shared{};
  if (separate_shared) {
    mw_shared = make_fp6_tma_3d(const_cast<void*>(shared_weight->data_ptr()), kHidden, kInter, 16, 128);
  }

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(256);  // 128 tiles x 2 splits
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = 2;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;

  auto const* act_ptr = static_cast<uint8_t const*>(activation.data_ptr());
  auto const* ls_ptr = logical_scales.data_ptr<uint8_t>();
  auto const* ws_ptr = weight_scales.data_ptr<uint8_t>();
  auto const* sws_ptr = separate_shared ? shared_weight_scales->data_ptr<uint8_t>() : nullptr;
  auto const* ids_ptr = topk_ids.data_ptr<int32_t>();
  auto const* tw_ptr = topk_weights.data_ptr<float>();
  auto const* sg_ptr = reinterpret_cast<__nv_bfloat16 const*>(shared_gate.data_ptr());
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());

  if (separate_shared) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, w2_splitk_reduce_b1_tma_kernel<true>,
        act_ptr, ls_ptr, ws_ptr, sws_ptr, ids_ptr, tw_ptr, sg_ptr, out_ptr, mw, mw_shared));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, w2_splitk_reduce_b1_tma_kernel<false>,
        act_ptr, ls_ptr, ws_ptr, sws_ptr, ids_ptr, tw_ptr, sg_ptr, out_ptr, mw, mw_shared));
  }
}

void launch_w2_reduce_tma_fast(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& logical_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const* shared_weight,
    at::Tensor const* shared_weight_scales,
    at::Tensor const& topk_ids,
    at::Tensor const& topk_weights,
    at::Tensor const& shared_gate,
    int gate_type,
    int gate_stride,
    int gate_column,
    bool use_pdl,
    int device_index,
    cudaStream_t stream) {
  bool const separate_shared = shared_weight != nullptr;
  int const tokens = static_cast<int>(topk_ids.size(0));
  int const experts = static_cast<int>(weight.size(0));
  int const n_cols = static_cast<int>(weight.size(1));
  constexpr int kSmemBytes = 2 * (9 * 16 * 128) + 9 * 8 * 128;  // 46080 B <= 48 KiB -> 2 CTAs/SM!

  auto mw = make_fp6_tma_3d(const_cast<void*>(weight.data_ptr()), int64_t(experts) * n_cols, kInter, 16, 128);
  CUtensorMap mw_shared{};
  if (separate_shared) {
    mw_shared = make_fp6_tma_3d(const_cast<void*>(shared_weight->data_ptr()), n_cols, kInter, 16, 128);
  }

  auto const* act_ptr = static_cast<uint8_t const*>(activation.data_ptr());
  auto const* ls_ptr = logical_scales.data_ptr<uint8_t>();
  auto const* ws_ptr = weight_scales.data_ptr<uint8_t>();
  auto const* sws_ptr = separate_shared ? shared_weight_scales->data_ptr<uint8_t>() : nullptr;
  auto const* tw_ptr = topk_weights.data_ptr<float>();
  auto const* sg_ptr = shared_gate.data_ptr();
  dim3 const grid(n_cols / 16, tokens, 1);

  auto run = [&]<class Id, class OutT, bool Pdl, bool Sep>() {
    auto fn = w2_reduce_2stage_tma_kernel<Id, OutT, Pdl, Sep>;
    auto err = mxfp_common::launch_dependent_kernel(
        Pdl, fn, grid, 288, kSmemBytes, stream,
        act_ptr, ls_ptr, ws_ptr, sws_ptr,
        topk_ids.data_ptr<Id>(), tw_ptr, sg_ptr,
        reinterpret_cast<OutT*>(output.data_ptr()),
        gate_type, gate_stride, gate_column, experts, n_cols, mw, mw_shared);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  };

  bool const is_bf16 = output.scalar_type() == at::kBFloat16;
  bool const is_i32 = topk_ids.scalar_type() == at::kInt;
  if (is_bf16 && is_i32) {
    if (use_pdl && separate_shared) run.template operator()<int32_t, __nv_bfloat16, true, true>();
    else if (use_pdl) run.template operator()<int32_t, __nv_bfloat16, true, false>();
    else if (separate_shared) run.template operator()<int32_t, __nv_bfloat16, false, true>();
    else run.template operator()<int32_t, __nv_bfloat16, false, false>();
  } else if (is_bf16) {
    if (separate_shared) run.template operator()<int64_t, __nv_bfloat16, false, true>();
    else run.template operator()<int64_t, __nv_bfloat16, false, false>();
  } else if (is_i32) {
    if (separate_shared) run.template operator()<int32_t, __half, false, true>();
    else run.template operator()<int32_t, __half, false, false>();
  } else {
    if (separate_shared) run.template operator()<int64_t, __half, false, true>();
    else run.template operator()<int64_t, __half, false, false>();
  }
}

void launch_grouped_w1_silu_mxfp8_fast(
    at::Tensor& output,
    at::Tensor& output_scales,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int32_t const* source_tokens,
    int2 const* compact_tiles,
    int compact_grid_y,
    bool use_pdl,
    int device_index,
    cudaStream_t stream) {
  int const num_experts = static_cast<int>(weight.size(0));
  constexpr int kStageBytes = ((64 * 256 + 8 * 256 + 72 * 8) + 1023) / 1024 * 1024;  // 19456
  constexpr int kSmemBytes = kStageBytes * 2;  // 38912 <= 48 KiB -> 2 CTAs/SM!

  auto mw = make_fp6_tma_3d(const_cast<void*>(weight.data_ptr()), int64_t(num_experts) * kGateUp, kHidden, 32, 256);
  bool const indirect = source_tokens != nullptr;
  bool const compact = compact_tiles != nullptr;
  int const grid_y = compact ? compact_grid_y : num_experts;
  dim3 const grid(8, grid_y, 1);

  auto const* act_ptr = static_cast<uint8_t const*>(activation.data_ptr());
  auto const* as_ptr = activation_scales.data_ptr<uint8_t>();
  auto const* ws_ptr = weight_scales.data_ptr<uint8_t>();
  auto const* eo_ptr = expert_offsets.data_ptr<int64_t>();
  auto const* so_ptr = scale_offsets.data_ptr<int64_t>();
  auto* out_ptr = output.data_ptr<uint8_t>();
  auto* os_ptr = output_scales.data_ptr<uint8_t>();

  auto run = [&]<bool Pdl, bool Ind, bool Cmp>() {
    auto err = mxfp_common::launch_dependent_kernel(
        Pdl, grouped_w1_silu_2stage_tma_kernel<Pdl, Ind, Cmp>,
        grid, 128, kSmemBytes, stream,
        act_ptr, as_ptr, ws_ptr, eo_ptr, so_ptr, source_tokens, compact_tiles,
        out_ptr, os_ptr, num_experts, mw);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  };

  if (compact) {
    run.template operator()<true, true, true>();
  } else if (indirect) {
    if (use_pdl) run.template operator()<true, true, false>();
    else run.template operator()<false, true, false>();
  } else {
    if (use_pdl) run.template operator()<true, false, false>();
    else run.template operator()<false, false, false>();
  }
}

}  // namespace mxfp6_w6a8_qwen35_fast
