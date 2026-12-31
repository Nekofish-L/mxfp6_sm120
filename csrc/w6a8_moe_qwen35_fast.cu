#include "mxfp6_gemm/qwen35_tp2.hpp"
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
    // Match the two contiguous K partitions of the TP2 four-token W1.
    else if (tokens == 4 && mxfp6_gemm::qwen35_tp2_compat(device_index)) {
      run.template operator()<4, 2, true, false>();
    } else if (tokens == 4) run.template operator()<4, 1, true, false>();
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

void launch_w1_splitk_silu_mxfp8_b1_inter_fast(
    uint8_t* output,
    uint8_t* output_scales,
    uint8_t const* activation,
    uint8_t const* logical_scales,
    uint8_t const* weight,
    uint8_t const* weight_scales,
    int32_t const* topk_ids,
    int num_experts,
    int inter_dim,
    int splits,
    bool include_shared,
    int device_index,
    cudaStream_t stream) {
  (void)device_index;
  constexpr int kStageBytes = ((64 * 256 + 8 * 256 + 64 * 8) + 1023) / 1024 * 1024;  // 19456
  constexpr int kSmemBytes = kStageBytes * 2;  // 38912
  int const gate_up = 2 * inter_dim;
  int const pair_blocks = inter_dim / 32;
  auto mw = make_fp6_tma_3d(
      const_cast<void*>(static_cast<void const*>(weight)),
      int64_t(num_experts) * gate_up, kHidden, 32, 256);
  CUtensorMap mw_shared{};

  auto run = [&]<int Splits, int Inter, bool IncSh>() {
    int const grid_blocks = (IncSh ? 9 : 8) * (Inter / 32) * Splits;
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
        &cfg, w1_splitk_silu_tma_kernel<1, Splits, IncSh, false, Inter>,
        activation, logical_scales, weight_scales, static_cast<uint8_t const*>(nullptr),
        topk_ids, output, output_scales, mw, mw_shared));
  };

  if (inter_dim == 256) {
    TORCH_CHECK(splits == 4 && pair_blocks == 8);
    if (include_shared) run.template operator()<4, 256, true>();
    else run.template operator()<4, 256, false>();
  } else {
    TORCH_CHECK(inter_dim == 512 && (splits == 2 || splits == 4));
    if (splits == 2) {
      if (include_shared) run.template operator()<2, 512, true>();
      else run.template operator()<2, 512, false>();
    } else {
      if (include_shared) run.template operator()<4, 512, true>();
      else run.template operator()<4, 512, false>();
    }
  }
}

void launch_w2_splitk_reduce_b1_inter_fast(
    __nv_bfloat16* output,
    uint8_t const* activation,
    uint8_t const* logical_scales,
    uint8_t const* weight,
    uint8_t const* weight_scales,
    int32_t const* topk_ids,
    float const* topk_weights,
    __nv_bfloat16 const* shared_gate,
    int num_experts,
    int inter_dim,
    int splits,
    bool include_shared,
    bool pre_pdl_weight_prefetch,
    int device_index,
    cudaStream_t stream) {
  (void)device_index;
  auto mw = make_fp6_tma_3d(
      const_cast<void*>(static_cast<void const*>(weight)),
      int64_t(num_experts) * kHidden, inter_dim, 16, 128);
  CUtensorMap mw_shared{};

  auto run = [&]<int Inter, int Splits, bool IncSh, bool PrePdl>() {
    constexpr int kRoutes = IncSh ? 9 : 8;
    constexpr int kSmemBytes = kRoutes * 16 * 128 + kRoutes * 8 * 128;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((kHidden / 16) * Splits);
    cfg.blockDim = dim3(kRoutes * 32);
    cfg.dynamicSmemBytes = kSmemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = Splits;
    attrs[1].val.clusterDim.y = 1;
    attrs[1].val.clusterDim.z = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cfg, w2_splitk_reduce_b1_tma_kernel<false, Inter, Splits, IncSh, PrePdl>,
        activation, logical_scales, weight_scales, static_cast<uint8_t const*>(nullptr),
        topk_ids, topk_weights, shared_gate, output, mw, mw_shared));
  };

  if (inter_dim == 256) {
    TORCH_CHECK(splits == 2);
    if (pre_pdl_weight_prefetch) {
      if (include_shared) run.template operator()<256, 2, true, true>();
      else run.template operator()<256, 2, false, true>();
    } else {
      if (include_shared) run.template operator()<256, 2, true, false>();
      else run.template operator()<256, 2, false, false>();
    }
  } else {
    TORCH_CHECK(inter_dim == 512 && (splits == 2 || splits == 4));
    if (splits == 2) {
      if (pre_pdl_weight_prefetch) {
        if (include_shared) run.template operator()<512, 2, true, true>();
        else run.template operator()<512, 2, false, true>();
      } else {
        if (include_shared) run.template operator()<512, 2, true, false>();
        else run.template operator()<512, 2, false, false>();
      }
    } else {
      if (pre_pdl_weight_prefetch) {
        if (include_shared) run.template operator()<512, 4, true, true>();
        else run.template operator()<512, 4, false, true>();
      } else {
        if (include_shared) run.template operator()<512, 4, true, false>();
        else run.template operator()<512, 4, false, false>();
      }
    }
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
    cudaStream_t stream,
    bool ordered_m64) {
  int const num_experts = static_cast<int>(weight.size(0));
  constexpr int kStageBytes = ((64 * 256 + 8 * 256 + 72 * 8) + 1023) / 1024 * 1024;  // 19456
  constexpr int kSmemBytes = kStageBytes * 2;  // 38912 <= 48 KiB -> 2 CTAs/SM!

  auto mw = make_fp6_tma_3d(const_cast<void*>(weight.data_ptr()), int64_t(num_experts) * kGateUp, kHidden, 32, 256);
  bool const indirect = source_tokens != nullptr;
  bool const compact = compact_tiles != nullptr;
  // Bound speculative CTAs to at most two per expert on average.
  // Below half a route per expert, lookup costs outweigh the tail savings.
  int64_t const routes = output.size(0);
  bool const split_rows = !compact && indirect && use_pdl && num_experts == 256 &&
                          routes >= num_experts / 2 && routes <= num_experts * 2;
  int const grid_y = compact ? compact_grid_y
                             : (split_rows ? static_cast<int>(routes) : num_experts);
  dim3 const grid(8, grid_y, 1);

  auto const* act_ptr = static_cast<uint8_t const*>(activation.data_ptr());
  auto const* as_ptr = activation_scales.data_ptr<uint8_t>();
  auto const* ws_ptr = weight_scales.data_ptr<uint8_t>();
  auto const* eo_ptr = expert_offsets.data_ptr<int64_t>();
  auto const* so_ptr = scale_offsets.data_ptr<int64_t>();
  auto* out_ptr = output.data_ptr<uint8_t>();
  auto* os_ptr = output_scales.data_ptr<uint8_t>();

  auto run = [&]<bool Pdl, bool Ind, bool Cmp, bool Split = false, bool Ordered = false>() {
    auto err = mxfp_common::launch_dependent_kernel(
        Pdl, grouped_w1_silu_2stage_tma_kernel<Pdl, Ind, Cmp, Split, Ordered>,
        grid, 128, kSmemBytes, stream,
        act_ptr, as_ptr, ws_ptr, eo_ptr, so_ptr, source_tokens, compact_tiles,
        out_ptr, os_ptr, num_experts, mw);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  };

  if (ordered_m64) {
    TORCH_INTERNAL_ASSERT(split_rows && routes == 512);
    run.template operator()<true, true, false, true, true>();
  } else if (split_rows) {
    run.template operator()<true, true, false, true>();
  } else if (compact) {
    run.template operator()<true, true, true>();
  } else if (indirect) {
    if (use_pdl) run.template operator()<true, true, false>();
    else run.template operator()<false, true, false>();
  } else {
    if (use_pdl) run.template operator()<true, false, false>();
    else run.template operator()<false, false, false>();
  }
}

void launch_quant_mxfp8_fast(
    at::Tensor& quantized,
    at::Tensor& logical_scales,
    uint8_t* dense_scales,
    at::Tensor const& hidden,
    bool use_pdl,
    int device_index,
    cudaStream_t stream) {
  int const tokens = static_cast<int>(hidden.size(0));
  auto const* hidden_ptr = reinterpret_cast<__nv_bfloat16 const*>(hidden.data_ptr());
  auto* q_ptr = static_cast<uint8_t*>(quantized.data_ptr());
  auto* ls_ptr = logical_scales.data_ptr<uint8_t>();
  cudaError_t err;
  if (use_pdl) {
    err = mxfp_common::launch_dependent_kernel(
        true, quant_mxfp8_fast_kernel<true>, dim3(tokens), 256, 0, stream,
        hidden_ptr, q_ptr, ls_ptr, dense_scales);
  } else {
    err = mxfp_common::launch_dependent_kernel(
        false, quant_mxfp8_fast_kernel<false>, dim3(tokens), 256, 0, stream,
        hidden_ptr, q_ptr, ls_ptr, dense_scales);
  }
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

void launch_quant_topk_noncoop_fast(
    __nv_bfloat16* shared_gate_out,
    __nv_bfloat16 const* shared_gate_weight,
    uint8_t* quantized,
    uint8_t* logical_scales,
    uint8_t* dense_scales,
    float* topk_weights,
    int32_t* topk_ids,
    __nv_bfloat16 const* hidden,
    __nv_bfloat16 const* routed_logits,
    int tokens,
    int logits_stride,
    bool renormalize,
    bool use_pdl,
    cudaStream_t stream) {
  cudaError_t err;
  if (use_pdl) {
    err = mxfp_common::launch_dependent_kernel(
        true, quant_topk_noncoop_kernel<true>, dim3(tokens), 256, 0, stream,
        hidden, routed_logits, quantized, logical_scales, dense_scales,
        topk_weights, topk_ids, shared_gate_out, shared_gate_weight, tokens, logits_stride, renormalize);
  } else {
    err = mxfp_common::launch_dependent_kernel(
        false, quant_topk_noncoop_kernel<false>, dim3(tokens), 256, 0, stream,
        hidden, routed_logits, quantized, logical_scales, dense_scales,
        topk_weights, topk_ids, shared_gate_out, shared_gate_weight, tokens, logits_stride, renormalize);
  }
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

void launch_quant_topk_route_noncoop_fast(
    at::Tensor& quantized,
    at::Tensor& logical_scales,
    at::Tensor& dense_scales,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    at::Tensor& expert_offsets,
    at::Tensor& scale_offsets,
    at::Tensor& inverse_permutation,
    at::Tensor& source_tokens,
    at::Tensor const& hidden,
    at::Tensor const& routed_logits,
    bool renormalize,
    int device_index,
    cudaStream_t stream) {
  (void)device_index;
  int const tokens = static_cast<int>(hidden.size(0));
  auto const* hidden_ptr = reinterpret_cast<__nv_bfloat16 const*>(hidden.data_ptr());
  auto const* logits_ptr = reinterpret_cast<__nv_bfloat16 const*>(routed_logits.data_ptr());
  auto* q_ptr = static_cast<uint8_t*>(quantized.data_ptr());
  auto* ls_ptr = logical_scales.data_ptr<uint8_t>();
  auto* ds_ptr = dense_scales.data_ptr<uint8_t>();
  auto* tw_ptr = topk_weights.data_ptr<float>();
  auto* ti_ptr = topk_ids.data_ptr<int32_t>();

  auto err = mxfp_common::launch_dependent_kernel(
      true, quant_topk_noncoop_kernel<true>, dim3(tokens), 256, 0, stream,
      hidden_ptr, logits_ptr, q_ptr, ls_ptr, ds_ptr, tw_ptr, ti_ptr,
      static_cast<__nv_bfloat16*>(nullptr), static_cast<__nv_bfloat16 const*>(nullptr),
      tokens, kRoutedExperts, renormalize);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));

  err = mxfp_common::launch_dependent_kernel(
      true, plan_lpt_routes_kernel<16, false, true, true, true, false>,
      dim3(1), 256, 0, stream,
      ti_ptr, tokens,
      expert_offsets.data_ptr<int64_t>(),
      scale_offsets.data_ptr<int64_t>(),
      inverse_permutation.data_ptr<int32_t>(),
      source_tokens.data_ptr<int32_t>(),
      static_cast<int32_t*>(nullptr),
      static_cast<CompactTileEntry*>(nullptr));
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

void launch_plan_lpt_routes_fast(
    int32_t const* topk_ids,
    int tokens,
    int64_t* expert_offsets,
    int64_t* scale_offsets,
    int32_t* inverse_permutation,
    int32_t* source_tokens,
    int32_t* tile_count_out,
    CompactTileEntry* tile_map,
    bool wait_pdl_before_hist,
    bool use_pdl,
    bool include_shared,
    cudaStream_t stream) {
  auto run = [&]<bool EmitT, bool WaitHist, bool EmitSrc, bool Pdl, bool IncSh>() {
    auto err = mxfp_common::launch_dependent_kernel(
        Pdl, plan_lpt_routes_kernel<16, EmitT, WaitHist, EmitSrc, Pdl, IncSh>,
        dim3(1), 256, 0, stream,
        topk_ids, tokens, expert_offsets, scale_offsets,
        inverse_permutation, source_tokens, tile_count_out, tile_map);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  };
  bool const emit_t = tile_map != nullptr && tile_count_out != nullptr;
  bool const emit_s = source_tokens != nullptr;
  if (use_pdl) {
    if (emit_t && !wait_pdl_before_hist && emit_s && !include_shared) {
      run.template operator()<true, false, true, true, false>();
    } else if (emit_t && wait_pdl_before_hist && emit_s && include_shared) {
      run.template operator()<true, true, true, true, true>();
    } else if (emit_t && !wait_pdl_before_hist && emit_s && include_shared) {
      run.template operator()<true, false, true, true, true>();
    } else if (emit_t && wait_pdl_before_hist && emit_s && !include_shared) {
      run.template operator()<true, true, true, true, false>();
    } else if (!emit_t && wait_pdl_before_hist && emit_s && !include_shared) {
      run.template operator()<false, true, true, true, false>();
    } else {
      TORCH_CHECK(false, "Unsupported plan_lpt_routes_fast combination");
    }
  } else {
    if (emit_t && emit_s && !include_shared) run.template operator()<true, false, true, false, false>();
    else if (emit_t && emit_s && include_shared) run.template operator()<true, false, true, false, true>();
    else if (!emit_t && emit_s && !include_shared) run.template operator()<false, false, true, false, false>();
    else TORCH_CHECK(false, "Unsupported plan_lpt_routes_fast combination");
  }
}

void launch_grouped_w1_silu_compact_fast(
    uint8_t* output,
    uint8_t* output_scales,
    uint8_t const* activation,
    uint8_t const* activation_scales,
    uint8_t const* weight,
    uint8_t const* weight_scales,
    int64_t const* expert_offsets,
    int64_t const* scale_offsets,
    int32_t const* source_tokens,
    int32_t const* tile_count,
    CompactTileEntry const* tile_map,
    int num_experts,
    int inter_dim,
    int max_tiles,
    bool indirect,
    bool use_logical_scales,
    bool use_pdl,
    int device_index,
    cudaStream_t stream) {
  (void)expert_offsets;
  constexpr int kStageBytes = ((64 * 256 + 16 * 256 + 80 * 8) + 1023) / 1024 * 1024;  // 21504
  constexpr int kSmemBytes = kStageBytes * 2 + 16 * 64 * sizeof(float);  // 47104 <= 48 KiB -> 2 CTAs/SM
  int const sms = at::cuda::getDeviceProperties(device_index)->multiProcessorCount;
  int const pair_blocks = inter_dim / 32;
  int64_t const max_work = static_cast<int64_t>(max_tiles) * pair_blocks;
  int const grid_x = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(max_work, int64_t(sms) * 2)));
  auto mw = make_fp6_tma_3d(
      const_cast<void*>(static_cast<void const*>(weight)),
      int64_t(num_experts) * (2 * inter_dim), kHidden, 32, 256);

  auto run = [&]<int Inter, bool Pdl, bool Ind, bool LogScales>() {
    auto fn = grouped_w1_silu_compact_tma_kernel<Inter, 16, Pdl, Ind, LogScales>;
    auto err = mxfp_common::launch_dependent_kernel(
        Pdl, fn, dim3(grid_x), 128, kSmemBytes, stream,
        activation, activation_scales, weight_scales, scale_offsets,
        source_tokens, tile_count, tile_map, output, output_scales, mw);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  };

  if (inter_dim == 256) {
    if (use_pdl) {
      if (indirect && use_logical_scales) run.template operator()<256, true, true, true>();
      else if (indirect && !use_logical_scales) run.template operator()<256, true, true, false>();
      else run.template operator()<256, true, false, false>();
    } else {
      if (indirect && use_logical_scales) run.template operator()<256, false, true, true>();
      else if (indirect && !use_logical_scales) run.template operator()<256, false, true, false>();
      else run.template operator()<256, false, false, false>();
    }
  } else {
    TORCH_CHECK(inter_dim == 512, "Unsupported inter_dim: ", inter_dim);
    if (use_pdl) {
      if (indirect && use_logical_scales) run.template operator()<512, true, true, true>();
      else if (indirect && !use_logical_scales) run.template operator()<512, true, true, false>();
      else run.template operator()<512, true, false, false>();
    } else {
      if (indirect && use_logical_scales) run.template operator()<512, false, true, true>();
      else if (indirect && !use_logical_scales) run.template operator()<512, false, true, false>();
      else run.template operator()<512, false, false, false>();
    }
  }
}

void launch_grouped_w1_silu_compact_from_offsets_fast(
    at::Tensor& output,
    at::Tensor& output_scales,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int32_t const* source_tokens,
    int total_rows,
    bool use_pdl,
    int device_index,
    cudaStream_t stream) {
  int const num_experts = static_cast<int>(weight.size(0));
  int64_t const max_tiles = std::min<int64_t>(
      total_rows, int64_t(num_experts) + (total_rows + 15) / 16);
  auto [tile_count_ptr, tile_map_ptr] =
      get_compact_tile_workspace(device_index, stream, max_tiles);

  if (use_pdl) {
    auto err = mxfp_common::launch_dependent_kernel(
        true, prepare_lpt_tiles_kernel<16, true>, dim3(1), 256, 0, stream,
        expert_offsets.data_ptr<int64_t>(), tile_count_ptr, tile_map_ptr);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  } else {
    auto err = mxfp_common::launch_dependent_kernel(
        false, prepare_lpt_tiles_kernel<16, false>, dim3(1), 256, 0, stream,
        expert_offsets.data_ptr<int64_t>(), tile_count_ptr, tile_map_ptr);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  }

  launch_grouped_w1_silu_compact_fast(
      output.data_ptr<uint8_t>(),
      output_scales.data_ptr<uint8_t>(),
      static_cast<uint8_t const*>(activation.data_ptr()),
      activation_scales.data_ptr<uint8_t>(),
      weight.data_ptr<uint8_t>(),
      weight_scales.data_ptr<uint8_t>(),
      expert_offsets.data_ptr<int64_t>(),
      scale_offsets.data_ptr<int64_t>(),
      source_tokens,
      tile_count_ptr,
      tile_map_ptr,
      num_experts,
      kInter,
      static_cast<int>(max_tiles),
      source_tokens != nullptr,
      false,
      use_pdl,
      device_index,
      stream);
}

}  // namespace mxfp6_w6a8_qwen35_fast
