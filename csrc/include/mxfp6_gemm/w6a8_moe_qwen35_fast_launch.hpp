#pragma once

#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <cstdint>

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

}  // namespace mxfp6_w6a8_qwen35_fast
