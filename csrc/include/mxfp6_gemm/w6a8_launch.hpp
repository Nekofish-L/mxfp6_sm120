#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace mxfp6_w6a8_small_batch {

at::Tensor launch_small_batch(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    int64_t m, int64_t n, int64_t k,
    double alpha, int device_index, at::ScalarType out_dtype,
    bool use_pdl, int64_t sub_config);

}  // namespace mxfp6_w6a8_small_batch

namespace mxfp6_w6a8_pipe_tile {

at::Tensor launch_pipe_tile(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    int64_t m, int64_t n, int64_t k,
    double alpha, int device_index, at::ScalarType out_dtype,
    bool use_pdl, int64_t sub_config);

}  // namespace mxfp6_w6a8_pipe_tile
