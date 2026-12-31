#pragma once

namespace mxfp6_gemm {
// Set before workspace planning and graph capture. Scoped to one model worker.
bool qwen35_tp2_compat(int device);
}  // namespace mxfp6_gemm
