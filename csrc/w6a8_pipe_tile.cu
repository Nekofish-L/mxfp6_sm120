#ifndef NDEBUG
#define NDEBUG
#endif

#include "mxfp6_gemm/w6a8_pipe_tile.cuh"

namespace mxfp6_w6a8_pipe_tile {

// Pruned orthogonal 5-config pipe_tile portfolio for W6A8 transition & prefill:
//   0:  32x128x128 s4 TmaScales (84 KiB, 4 warps, AlongN, H=1) — M=17..96 wide-N / short-K
//   1:  64x64x128  s5 TmaScales (85 KiB, AlongN, H=1) — M=33..128 & narrow-N wave filler
//   2:  64x128x128 s3 TmaScales (75 KiB, AlongM, H=1) — M=65..256 med-wide N
//   3: 128x256x128 s2 (96 KiB, 0 spills, AlongM, H=0) — wide-N / deep-K prefill compute king
//   4: 256x128x128 s2 (96 KiB, 0 spills, AlongN, H=0) — tall-M / deep-K prefill compute king
at::Tensor launch_pipe_tile(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    int64_t m, int64_t n, int64_t k,
    double alpha, int device_index, at::ScalarType out_dtype,
    bool use_pdl, int64_t sub_config) {
#define RUN_PT(ID, BM, BN, S, WM, WN, G, AM, P, TS, H) \
  case ID: return launch<BM, BN, S, WM, WN, G, AM, P, TS, H>(a, b, sfa, sfb, m, n, k, alpha, device_index, out_dtype, use_pdl)
  switch (sub_config) {
    RUN_PT(0,  32, 128, 4, 2, 2, 4, false, false, true,  1);
    RUN_PT(1,  64,  64, 5, 4, 2, 4, false, false, true,  1);
    RUN_PT(2,  64, 128, 3, 4, 2, 8, true,  false, true,  1);
    RUN_PT(3, 128, 256, 2, 2, 4, 8, true,  false, false, 0);
    RUN_PT(4, 256, 128, 2, 4, 2, 8, false, false, false, 0);
    default:
      TORCH_CHECK(false, "Unknown w6a8_pipe_tile sub_config: ", sub_config);
  }
#undef RUN_PT
}

}  // namespace mxfp6_w6a8_pipe_tile
