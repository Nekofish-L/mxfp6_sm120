#include <ATen/ATen.h>
#include "mxfp8_gemm/launch.hpp"
#include "mxfp8_gemm/release_common.hpp"

namespace mxfp8_release_core {
using namespace mxfp8_release_detail;
using mxfp8_common::launch;

int64_t mm_out(at::Tensor const& a, at::Tensor const& b, at::Tensor const& sa,
               at::Tensor const& sb, at::Tensor const& out, int64_t tactic,
               int64_t splits, int64_t swizzle,
               std::optional<at::Tensor> persistent, bool query, int64_t sms,
               bool use_pdl) {
  // 800/900/1000 + base select heuristic/AlongM/AlongN raster.
  int raster = int(tactic / 100) - 8;
  TORCH_CHECK(raster >= 0 && raster <= 2, "Unknown release tactic");
  tactic %= 100;
#define RUN(ID, SWAP, ...) \
  case ID: return launch<ReleaseConfig<__VA_ARGS__>, SWAP>( \
      a, b, sa, sb, out, splits, swizzle, persistent, query, sms, raster, use_pdl)
  switch (tactic) {
    RUN(9,  false, Normal<128, 128, 128, Ping, Static>);
    RUN(15, false, Normal<128,  64, 128, Coop, StreamK>);
    RUN(16, false, Normal<128, 128, 128, Coop, StreamK>);
    default: TORCH_CHECK(false, "Unknown MXFP8 tactic ", tactic);
  }
#undef RUN
}
}  // namespace mxfp8_release_core
