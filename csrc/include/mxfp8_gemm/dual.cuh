// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "mxfp_common/launch_utils.cuh"
#include "mxfp_common/pdl.cuh"

namespace mxfp8_dual_detail {

__device__ __forceinline__ int sf_index(int r, int g, int k) {
  return (r / 128) * (k / 128) * 512 + (g / 4) * 512
      + (r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4;
}

template<int Rows>
__device__ __forceinline__ int sm_index(int r, int c) {
  return (c / 128) * Rows * 128 + r * 128 + ((c % 128) ^ ((r % 8) * 16));
}

inline CUtensorMap tensor_map(void* ptr, int rows, int tile_rows, int k, int bk) {
  return mxfp_common::make_tma_map_3d_fp8(
      ptr, rows, k, tile_rows, bk,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, "MXFP8 dual TMA");
}

} // namespace mxfp8_dual_detail
