#include "mxfp6_gemm/w6a8_moe_grouped.cuh"

namespace mxfp6_w6a8_moe_grouped {

template <class ElementOut>
static void dispatch_moe_grouped_typed(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl, int config_id) {
  switch (config_id) {
    // -----------------------------------------------------------------------
    // Pruned 8-config orthogonal SM120 zero-spill TMA MoE set:
    //   0: dir_sb_16x8_k512_wk4   (Direct-grid, K%512==0, fine N-parallelism)
    //   1: dir_sb_64x8_k256_wk2   (Direct-grid, K%256==0, Stages=1 for K==256)
    //   2: dir_sb_64x8_k128       (Direct-grid, K%128==0, Stages=2 for K==256)
    //   3: sb_128x32_k128         (Swapped persistent, mid-batch deep-K)
    //   4: pt_32x128_s3           (Normal pipe-tile, mid-batch short-K/wide-N)
    //   5: pt_64x128_s2           (Normal pipe-tile, 2 CTAs/SM transition)
    //   6: pt_128x128_s3          (Normal pipe-tile, large-batch balanced)
    //   7: pt_128x256_s2          (Normal pipe-tile, large-batch deep-K)
    // -----------------------------------------------------------------------
    case 0:  // dir_sb_16x8_k512_wk4 (requires k % 512 == 0)
      if (k % 512 == 0) {
        launch_moe_sb_direct_typed<ElementOut, 16, 8, 512, 2, 1, 4, 4>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
        return;
      }
      [[fallthrough]];
    case 1:  // dir_sb_64x8_k256_wk2 (Stages=1 for k==256 -> 4 CTAs/SM!)
      // TP2 W2: keep each 64-column weight tile across hot expert rows.
      if (k == 256 && n_cols == 2048 && num_experts == 256) {
        launch_moe_sb_direct_typed<ElementOut, 64, 8, 256, 1, 4, 8, 2, false, true>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
        return;
      }
      if (k == 256) {
        launch_moe_sb_direct_typed<ElementOut, 64, 8, 256, 1, 4, 8, 2>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
        return;
      }
      if (k % 256 == 0) {
        launch_moe_sb_direct_typed<ElementOut, 64, 8, 256, 2, 4, 8, 2>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
        return;
      }
      [[fallthrough]];
    case 2:  // dir_sb_64x8_k128 (Stages=2 for k==256 -> 4 CTAs/SM!)
      if (k == 256) {
        launch_moe_sb_direct_typed<ElementOut, 64, 8, 128, 2, 4, 4, 1>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
        return;
      }
      launch_moe_sb_direct_typed<ElementOut, 64, 8, 128, 3, 4, 4, 1>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
      return;
    case 3:  // sb_128x32_k128 (compact tile map, persistent)
      launch_moe_sb_typed<ElementOut, 128, 32, 128, 3, 4, 8, 1, false>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
      return;
    case 4:  // pt_32x128_s3 (GroupSize=4, AlongM=false -> N-tiles of same expert consecutive!)
      launch_moe_pt_typed<ElementOut, 32, 128, 3, 2, 4, 4, false, 1>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
      return;
    case 5:  // pt_64x128 (2x4 square warp tiles; Stages=4 for deep-K, Stages=2 2 CTAs/SM for short-K)
      if (k >= 1024) {
        launch_moe_pt_typed<ElementOut, 64, 128, 4, 2, 4, 1, false, 1>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
      } else {
        launch_moe_pt_typed<ElementOut, 64, 128, 2, 2, 4, 1, false, 2>(
            output, activation, activation_scales, weight, weight_scales,
            expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
            device_index, use_pdl);
      }
      return;
    case 6:  // pt_128x128_s3 (0 spills, 96 KiB SMEM, 2x4 warps, AlongM=false for A-activation L2 reuse!)
      launch_moe_pt_typed<ElementOut, 128, 128, 3, 2, 4, 1, false, 1>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
      return;
    case 7:  // pt_128x256_s2 (0 spills, 96 KiB SMEM, AlongM=false for A-activation L2 reuse!)
      launch_moe_pt_typed<ElementOut, 128, 256, 2, 4, 2, 1, false, 1>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
      return;
    default:
      TORCH_CHECK(false, "Unknown w6a8_moe_grouped config_id: ", config_id);
  }
}

void launch_moe_grouped(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl, int config_id) {
  if (output.scalar_type() == at::kBFloat16) {
    dispatch_moe_grouped_typed<__nv_bfloat16>(
        output, activation, activation_scales, weight, weight_scales,
        expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
        device_index, use_pdl, config_id);
  } else {
    dispatch_moe_grouped_typed<__half>(
        output, activation, activation_scales, weight, weight_scales,
        expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
        device_index, use_pdl, config_id);
  }
}

void launch_moe_sb_direct_pre_pdl(
    at::Tensor& output,
    at::Tensor const& activation,
    at::Tensor const& activation_scales,
    at::Tensor const& weight,
    at::Tensor const& weight_scales,
    at::Tensor const& expert_offsets,
    at::Tensor const& scale_offsets,
    int num_experts, int total_rows, int n_cols, int k,
    int device_index, bool use_pdl) {
  auto launch_typed = [&]<class ElementOut>() {
    if (k == 256) {
      launch_moe_sb_direct_typed<ElementOut, 64, 8, 256, 1, 4, 8, 2, true>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
    } else if (k % 256 == 0) {
      launch_moe_sb_direct_typed<ElementOut, 64, 8, 256, 2, 4, 8, 2, true>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
    } else {
      launch_moe_sb_direct_typed<ElementOut, 64, 8, 128, 3, 4, 4, 1, true>(
          output, activation, activation_scales, weight, weight_scales,
          expert_offsets, scale_offsets, num_experts, total_rows, n_cols, k,
          device_index, use_pdl);
    }
  };
  if (output.scalar_type() == at::kBFloat16) {
    launch_typed.template operator()<__nv_bfloat16>();
  } else {
    launch_typed.template operator()<__half>();
  }
}

}  // namespace mxfp6_w6a8_moe_grouped
