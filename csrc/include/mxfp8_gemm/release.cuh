#pragma once
#include <ATen/ATen.h>
#include "mxfp8_gemm/launch.hpp"
#include "mxfp8_gemm/release_common.hpp"

namespace mxfp8_release {
using namespace mxfp8_release_detail;

int64_t mm_out(at::Tensor const& a, at::Tensor const& b, at::Tensor const& sa,
               at::Tensor const& sb, at::Tensor const& out, int64_t config,
               bool use_pdl) {
#define RUN(ID, SWAP, ...) \
  case ID: return mxfp8_common::launch<ReleaseConfig<__VA_ARGS__>, SWAP>( \
      a, b, sa, sb, out, 1, 1, std::nullopt, false, 0, 0, use_pdl)
  switch (config) {
    RUN(15, true, Swapped<128, 64, 128, Coop, Dynamic, cutlass::gemm::collective::StageCount<3>>);
    default: TORCH_CHECK(false, "Unknown schedule configuration");
  }
#undef RUN
}
}  // namespace mxfp8_release
