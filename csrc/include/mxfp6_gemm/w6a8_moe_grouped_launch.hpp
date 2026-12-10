#pragma once

#include <ATen/ATen.h>

namespace mxfp6_w6a8_moe_grouped {

void launch_moe_grouped(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl, int config_id);

}  // namespace mxfp6_w6a8_moe_grouped
