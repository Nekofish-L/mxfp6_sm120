#ifndef NDEBUG
#define NDEBUG
#endif

#include "mxfp6_gemm/w6a8_small_batch.cuh"

namespace mxfp6_w6a8_small_batch {

// Pruned orthogonal 9-config small-batch portfolio for W6A8 decode & transition:
// Multi-stage cp.async scale prefetch + adaptive L2 hint (EVICT_FIRST for 1 M-tile,
// EVICT_NORMAL for >1 M-tile) + single-kernel deterministic SplitK.
at::Tensor launch_small_batch(
    at::Tensor const& a, at::Tensor const& b,
    at::Tensor const& sfa, at::Tensor const& sfb,
    int64_t m, int64_t n, int64_t k,
    double alpha, int device_index, at::ScalarType out_dtype,
    bool use_pdl, int64_t sub_config) {
#define RUN_SB(ID, BM, BN, BK, S, WM, W, WK, SK) \
  case ID: return launch<BM, BN, BK, S, WM, W, WK, SK>(a, b, sfa, sfb, m, n, k, alpha, device_index, out_dtype, use_pdl)
  switch (sub_config) {
    RUN_SB(0, 16,  8, 512, 3, 1, 4, 4, 1);  // sb_16x8_k512_wk4: narrow N / deep K, M<=8
    RUN_SB(1, 32,  8, 256, 3, 2, 4, 2, 1);  // sb_32x8_k256_wk2: med-narrow N, M<=8
    RUN_SB(2, 64,  8, 256, 2, 2, 2, 1, 1);  // sb_64x8_k256_wk1: 1-wave wide N / shallow K, M<=8
    RUN_SB(3, 64,  8, 512, 2, 2, 4, 2, 1);  // sb_64x8_k512_wk2: wide / ultra-wide N, M<=8
    RUN_SB(4, 32, 16, 512, 3, 1, 4, 2, 1);  // sb_32x16_k512_wk2: primary M=9..16 & ultra-narrow M<=96
    RUN_SB(5, 64, 16, 256, 3, 2, 4, 1, 1);  // sb_64x16_k256_wk1: med-wide N, M=9..16
    RUN_SB(6, 32, 32, 512, 2, 1, 4, 2, 1);  // sb_32x32_k512_wk2: narrow/med N, M=17..64
    RUN_SB(7, 64, 32, 256, 3, 2, 4, 1, 1);  // sb_64x32_k256_wk1: med/wide N, M=17..128
    RUN_SB(8, 32, 64, 256, 2, 2, 4, 1, 2);  // sb_32x64_k256_sk2: narrow/deep K SplitK=2, M=33..64
    default:
      TORCH_CHECK(false, "Unknown w6a8_small_batch sub_config: ", sub_config);
  }
#undef RUN_SB
}

}  // namespace mxfp6_w6a8_small_batch
