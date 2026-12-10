#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>

#include "cutlass/cuda_host_adapter.hpp"

namespace mxfp_common {

struct StreamKey {
  int device;
  uintptr_t stream;

  bool operator==(StreamKey const& other) const {
    return device == other.device && stream == other.stream;
  }
};

struct StreamKeyHash {
  size_t operator()(StreamKey const& key) const {
    return std::hash<int>{}(key.device) ^
        (std::hash<uintptr_t>{}(key.stream) << 1);
  }
};

inline int active_sm_count(int device_index = -1, int default_sm_count = 170) {
  if (device_index >= 0) {
    return at::cuda::getDeviceProperties(device_index)->multiProcessorCount;
  }
  if (at::cuda::is_available()) {
    return at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  }
  return default_sm_count;
}

template <class Tag, int SmemBytes, class KernelFn>
inline void configure_dynamic_smem(KernelFn kernel_fn, int device_index) {
  if constexpr (SmemBytes >= (48 << 10)) {
    if (device_index >= 0 && device_index < 64) {
      static std::atomic<uint64_t> configured_mask{0};
      uint64_t const bit = uint64_t{1} << device_index;
      if ((configured_mask.load(std::memory_order_acquire) & bit) != 0) {
        return;
      }
      static std::mutex mu;
      std::lock_guard<std::mutex> lock(mu);
      if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
        return;
      }
      cudaError_t const result = cudaFuncSetAttribute(
          kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes);
      TORCH_CHECK(
          result == cudaSuccess,
          "failed to configure dynamic shared memory (", SmemBytes, " B): ",
          cudaGetErrorString(result));
      configured_mask.fetch_or(bit, std::memory_order_release);
      return;
    }

    static std::mutex fallback_mu;
    static std::set<int> configured_devices;
    std::lock_guard<std::mutex> lock(fallback_mu);
    if (configured_devices.count(device_index) != 0) {
      return;
    }
    cudaError_t const result = cudaFuncSetAttribute(
        kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes);
    TORCH_CHECK(
        result == cudaSuccess,
        "failed to configure dynamic shared memory (", SmemBytes, " B): ",
        cudaGetErrorString(result));
    configured_devices.insert(device_index);
  }
}

inline CUtensorMap make_tma_map_3d_fp6(
    void* ptr,
    int64_t rows,
    int k,
    int tile_rows,
    int bk,
    CUtensorMapL2promotion promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    char const* label = "W6A8 FP6 TMA") {
  CUtensorMap map{};
  uint64_t dims[3] = {128, static_cast<uint64_t>(rows), static_cast<uint64_t>(k / 128)};
  uint64_t strides[2] = {static_cast<uint64_t>(k) * 3 / 4, 96};
  uint32_t box[3] = {128, static_cast<uint32_t>(tile_rows), static_cast<uint32_t>(bk / 128)};
  uint32_t est[3] = {1, 1, 1};
  CUresult st = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      &map, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, 3, ptr, dims, strides, box, est,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(st == CUDA_SUCCESS, label, " descriptor failed: ", static_cast<int>(st));
  return map;
}

inline CUtensorMap make_tma_map_3d_fp8(
    void* ptr,
    int64_t rows,
    int k,
    int tile_rows,
    int bk,
    CUtensorMapL2promotion promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    char const* label = "W6A8 FP8 TMA") {
  CUtensorMap map{};
  uint64_t dims[3] = {128, static_cast<uint64_t>(rows), static_cast<uint64_t>(k / 128)};
  uint64_t strides[2] = {static_cast<uint64_t>(k), 128};
  uint32_t box[3] = {128, static_cast<uint32_t>(tile_rows), static_cast<uint32_t>(bk / 128)};
  uint32_t est[3] = {1, 1, 1};
  CUresult st = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, ptr, dims, strides, box, est,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(st == CUDA_SUCCESS, label, " descriptor failed: ", static_cast<int>(st));
  return map;
}

}  // namespace mxfp_common
