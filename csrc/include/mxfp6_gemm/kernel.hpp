#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cute/tensor.hpp"

namespace mxfp6_gemm {

using ElementPairW6 = cutlass::mx_float6_t<cutlass::float_e3m2_t>;
using ElementPairA8 = cutlass::mx_float8_t<cutlass::float_e4m3_t>;

}  // namespace mxfp6_gemm
