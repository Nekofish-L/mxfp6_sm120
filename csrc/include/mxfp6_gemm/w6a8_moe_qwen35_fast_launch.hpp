#pragma once

#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mxfp6_w6a8_qwen35_fast {

struct alignas(16) CompactTileEntry {
  int32_t expert;
  int32_t row_start;
  int32_t rows;
  int32_t row_base;
};

void launch_quant_mxfp8_fast(
    at::Tensor& quantized,
    at::Tensor& logical_scales,
    uint8_t* dense_scales,
    at::Tensor const& hidden,
    bool use_pdl,
    int device_index,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream,
    bool ordered_m64 = false);

}  // namespace mxfp6_w6a8_qwen35_fast
