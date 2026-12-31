#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include "cutlass/util/packed_stride.hpp"
#include "mxfp6_gemm/kernel_normal.hpp"
#include "mxfp6_gemm/kernel_swapped.hpp"
#include "mxfp6_gemm/packing.hpp"
#include "mxfp6_gemm/quantization.hpp"
#include "mxfp6_gemm/qwen35_tp2.hpp"
#include "mxfp6_gemm/w6a8_dispatch_policy.hpp"
#include "mxfp6_gemm/w6a8_launch.hpp"
#include "mxfp_common/launch_utils.cuh"
#include "mxfp_common/workspace.hpp"

using namespace cute;

namespace {

inline constexpr int64_t kMaxW6A8ConfigId = mxfp6_w6a8_policy::num_configs - 1;

bool stream_k_enabled() {
  static bool const enabled = [] {
    char const* raw = std::getenv("MXFP6_STREAM_K");
    if (raw == nullptr) {
      return true;
    }
    std::string value(raw);
    auto const not_space = [](unsigned char character) {
      return !std::isspace(character);
    };
    value.erase(
        value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(
        std::find_if(value.rbegin(), value.rend(), not_space).base(),
        value.end());
    std::transform(
        value.begin(), value.end(), value.begin(), [](unsigned char character) {
          return static_cast<char>(std::tolower(character));
        });
    return value != "" && value != "0" && value != "false" &&
        value != "no" && value != "off";
  }();
  return enabled;
}

enum class RasterOrder {
  Heuristic,
  AlongM,
  AlongN,
};

struct W6A8ShapeKey {
  int device_index;
  int64_t m;
  int64_t n;
  int64_t k;
  at::ScalarType output_dtype;

  bool operator==(W6A8ShapeKey const& other) const {
    return device_index == other.device_index && m == other.m &&
        n == other.n && k == other.k && output_dtype == other.output_dtype;
  }
};

struct W6A8ShapeKeyHash {
  size_t operator()(W6A8ShapeKey const& key) const {
    size_t value = std::hash<int>{}(key.device_index);
    auto combine = [&value](int64_t field) {
      value ^= std::hash<int64_t>{}(field) + 0x9e3779b9 +
          (value << 6) + (value >> 2);
    };
    combine(key.m);
    combine(key.n);
    combine(key.k);
    combine(static_cast<int64_t>(key.output_dtype));
    return value;
  }
};

struct W6A8LaunchConfig {
  int64_t config_id;
  int64_t swizzle;
  int64_t raster_order;
  int64_t splits;
};

std::shared_mutex w6a8_overrides_mutex;
std::unordered_map<W6A8ShapeKey, W6A8LaunchConfig, W6A8ShapeKeyHash>
    w6a8_overrides;
std::unordered_set<int> qwen35_tp2_devices;

void set_qwen35_tp2_compat_cuda(at::Tensor const& anchor, bool enabled) {
  std::unique_lock<std::shared_mutex> lock(w6a8_overrides_mutex);
  if (enabled) {
    qwen35_tp2_devices.insert(anchor.get_device());
  } else {
    qwen35_tp2_devices.erase(anchor.get_device());
  }
}

using mxfp_common::WorkspaceLayout;
using mxfp_common::WorkspaceSelection;
using mxfp_common::get_workspace_layout;
struct MXFP6WorkspaceTag {};
mxfp_common::WorkspacePool<MXFP6WorkspaceTag> workspace_pool;

bool find_w6a8_override(int device_index,
                        int64_t m,
                        int64_t n,
                        int64_t k,
                        at::ScalarType output_dtype,
                        W6A8LaunchConfig& result) {
  std::shared_lock<std::shared_mutex> lock(w6a8_overrides_mutex);
  auto const iterator = w6a8_overrides.find(
      {device_index, m, n, k, output_dtype});
  if (iterator == w6a8_overrides.end()) {
    return false;
  }
  result = iterator->second;
  return true;
}

template <class Kernel, class Arguments>
void configure_scheduler(Arguments& arguments,
                         int max_swizzle_size,
                         RasterOrder raster_order,
                         int splits) {
  using SchedulerRaster = decltype(arguments.scheduler.raster_order);
  arguments.scheduler.max_swizzle_size = max_swizzle_size;
  if (raster_order == RasterOrder::AlongN) {
    arguments.scheduler.raster_order = SchedulerRaster::AlongN;
  } else if (raster_order == RasterOrder::AlongM) {
    arguments.scheduler.raster_order = SchedulerRaster::AlongM;
  } else {
    arguments.scheduler.raster_order = SchedulerRaster::Heuristic;
  }

  if constexpr (Kernel::IsStreamK) {
    using DecompositionMode = cutlass::gemm::kernel::detail::
        PersistentTileSchedulerSm90StreamKParams::DecompositionMode;
    arguments.scheduler.splits = splits;
    arguments.scheduler.decomposition_mode = splits > 1
        ? DecompositionMode::SplitK
        : DecompositionMode::Heuristic;
  }
}

int64_t round_up(int64_t value, int64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

void check_input(at::Tensor const& tensor,
                 char const* name,
                 c10::Device device) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.device() == device,
              name, " must be on ", device, "; got ", tensor.device());
  TORCH_CHECK(tensor.scalar_type() == at::kByte,
              name, " must have dtype torch.uint8");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
              name, " must be at least 16-byte aligned");
}

void validate_w6a8_problem(int64_t m, int64_t n, int64_t k) {
  TORCH_CHECK(m > 0, "m must be positive; got ", m);
  TORCH_CHECK(n > 0 && n % 8 == 0,
              "n must be a positive multiple of 8; got ", n);
  TORCH_CHECK(k > 0 && k % 128 == 0,
              "k must be a positive multiple of 128; got ", k);
  TORCH_CHECK(m <= std::numeric_limits<int>::max() &&
                  n <= std::numeric_limits<int>::max() &&
                  k <= std::numeric_limits<int>::max(),
              "m, n, and k must fit in a 32-bit integer");
  TORCH_CHECK(m <= std::numeric_limits<int64_t>::max() / k &&
                  n <= std::numeric_limits<int64_t>::max() / k,
              "operand size exceeds int64 range");
}

void validate_w6a8_weight(at::Tensor const& b,
                          at::Tensor const& sfb,
                          int64_t n,
                          int64_t k,
                          c10::Device device) {
  check_input(b, "b", device);
  check_input(sfb, "sfb", device);
  TORCH_CHECK(b.numel() == n * k * 3 / 4,
              "b must contain exactly ", n * k * 3 / 4,
              " packed E3M2 bytes; got ", b.numel());
  TORCH_CHECK(sfb.numel() == round_up(n, 128) * k / 32,
              "sfb has an invalid physical-layout size");
}

int require_sm120_sm_count(int device_index, char const* op_name) {
  cudaDeviceProp const& properties =
      *at::cuda::getDeviceProperties(device_index);
  TORCH_CHECK(properties.major == 12 && properties.minor == 0,
              op_name, " requires SM120; current device is SM",
              properties.major, properties.minor);
  return properties.multiProcessorCount;
}

at::ScalarType resolve_output_dtype(
    std::optional<at::ScalarType> output_dtype) {
  at::ScalarType const resolved = output_dtype.value_or(at::kHalf);
  TORCH_CHECK(resolved == at::kHalf || resolved == at::kBFloat16,
              "out_dtype must be torch.float16 or torch.bfloat16; got ",
              resolved);
  return resolved;
}

class WorkspaceCollectionGuard {
 public:
  explicit WorkspaceCollectionGuard(bool enabled)
      : previous_(workspace_pool.collection_enabled()) {
    workspace_pool.collection_enabled() = enabled;
  }

  ~WorkspaceCollectionGuard() {
    workspace_pool.collection_enabled() = previous_;
  }

 private:
  bool previous_;
};

template <class Kernel, class Arguments>
void run_gemm(Arguments& arguments,
              at::Tensor const& workspace_anchor,
              int device_index,
              bool use_pdl) {
  using Gemm = typename Kernel::Gemm;
  Gemm gemm;
  auto status = gemm.can_implement(arguments);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS can_implement failed: ", cutlassGetStatusString(status));

  WorkspaceLayout const workspace_layout =
      get_workspace_layout<Kernel>(arguments);
  size_t const workspace_bytes = Kernel::IsStreamK
      ? workspace_layout.reduction_bytes + workspace_layout.barrier_bytes
      : Gemm::get_workspace_size(arguments);
  auto stream = c10::cuda::getCurrentCUDAStream(device_index);
  WorkspaceSelection const workspace_selection = workspace_pool.select_workspace(
      device_index, stream.stream(), workspace_layout);

  if (workspace_selection.persistent) {
    using GemmKernel = typename Gemm::GemmKernel;
    mxfp_common::configure_dynamic_smem<
        GemmKernel, GemmKernel::SharedStorageSize>(
        cutlass::device_kernel<GemmKernel>, device_index);
    status = gemm.update(arguments, workspace_selection.pointer);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "CUTLASS update failed: ", cutlassGetStatusString(status));
    status = gemm.run(stream.stream(), nullptr, use_pdl);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "CUTLASS launch failed: ", cutlassGetStatusString(status));
    return;
  }

  at::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_bytes > 0) {
    workspace = at::empty(
        {static_cast<int64_t>(workspace_bytes)},
        workspace_anchor.options().dtype(at::kByte));
    workspace_ptr = workspace.data_ptr();
  }

  status = gemm.initialize(arguments, workspace_ptr, stream.stream());
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS initialize failed: ", cutlassGetStatusString(status));
  status = gemm.run(stream.stream(), nullptr, use_pdl);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS launch failed: ", cutlassGetStatusString(status));
  if (workspace.defined()) {
    c10::cuda::CUDACachingAllocator::recordStream(
        workspace.storage().data_ptr(), stream);
  }
}

template <class Kernel, bool Swapped>
at::Tensor launch_cutlass_typed(at::Tensor const& a,
                                at::Tensor const& b,
                                at::Tensor const& sfa,
                                at::Tensor const& sfb,
                                int64_t m,
                                int64_t n,
                                int64_t k,
                                double alpha,
                                int device_index,
                                int max_swizzle_size,
                                RasterOrder raster_order,
                                int splits,
                                int sm_count,
                                bool use_pdl) {
  using Gemm = typename Kernel::Gemm;
  using BlockScaledConfig = typename Kernel::BlockScaledConfig;
  static_assert(
      std::is_same_v<typename Kernel::ElementD, cutlass::half_t> ||
      std::is_same_v<typename Kernel::ElementD, cutlass::bfloat16_t>);
  constexpr at::ScalarType output_dtype =
      std::is_same_v<typename Kernel::ElementD, cutlass::bfloat16_t>
      ? at::kBFloat16
      : at::kHalf;
  auto output = at::empty({m, n}, a.options().dtype(output_dtype));
  int const pm = static_cast<int>(Swapped ? n : m);
  int const pn = static_cast<int>(Swapped ? m : n);
  int const pk = static_cast<int>(k);
  auto problem = cute::make_shape(pm, pn, pk, 1);
  auto stride_a = cutlass::make_cute_packed_stride(
      typename Kernel::StrideA{}, cute::make_shape(pm, pk, 1));
  auto stride_b = cutlass::make_cute_packed_stride(
      typename Kernel::StrideB{}, cute::make_shape(pn, pk, 1));
  auto stride_c = cutlass::make_cute_packed_stride(
      typename Kernel::StrideC{}, cute::make_shape(pm, pn, 1));
  auto stride_d = cutlass::make_cute_packed_stride(
      typename Kernel::StrideD{}, cute::make_shape(pm, pn, 1));
  auto layout_sfa = BlockScaledConfig::tile_atom_to_shape_SFA(problem);
  auto layout_sfb = BlockScaledConfig::tile_atom_to_shape_SFB(problem);

  auto const* ptr_a = (Swapped ? b : a).data_ptr<uint8_t>();
  auto const* ptr_b = (Swapped ? a : b).data_ptr<uint8_t>();
  auto const* ptr_sfa = (Swapped ? sfb : sfa).data_ptr<uint8_t>();
  auto const* ptr_sfb = (Swapped ? sfa : sfb).data_ptr<uint8_t>();

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem,
      {reinterpret_cast<typename Kernel::ElementA const*>(ptr_a),
       stride_a,
       reinterpret_cast<typename Kernel::ElementB const*>(ptr_b),
       stride_b,
       reinterpret_cast<typename Kernel::ElementSF const*>(ptr_sfa),
       layout_sfa,
       reinterpret_cast<typename Kernel::ElementSF const*>(ptr_sfb),
       layout_sfb},
      {{static_cast<float>(alpha), 0.0f},
       static_cast<typename Kernel::ElementC const*>(nullptr), stride_c,
       reinterpret_cast<typename Kernel::ElementD*>(output.data_ptr()),
       stride_d}};

  arguments.hw_info.device_id = device_index;
  arguments.hw_info.sm_count = sm_count;
  configure_scheduler<Kernel>(
      arguments, max_swizzle_size, raster_order, splits);

  run_gemm<Kernel>(arguments, a, device_index, use_pdl);
  return output;
}

template <class Kernel, bool Swapped>
at::Tensor launch_cutlass(at::Tensor const& a,
                          at::Tensor const& b,
                          at::Tensor const& sfa,
                          at::Tensor const& sfb,
                          int64_t m,
                          int64_t n,
                          int64_t k,
                          double alpha,
                          int device_index,
                          at::ScalarType output_dtype,
                          int max_swizzle_size = 8,
                          RasterOrder raster_order = RasterOrder::Heuristic,
                          int splits = 1,
                          int sm_count = 0,
                          bool use_pdl = false) {
  if (output_dtype == at::kBFloat16) {
    using BFloat16Kernel = typename Kernel::template RebindOutput<
        cutlass::bfloat16_t>;
    return launch_cutlass_typed<BFloat16Kernel, Swapped>(
        a, b, sfa, sfb, m, n, k, alpha, device_index, max_swizzle_size,
        raster_order, splits, sm_count, use_pdl);
  }
  return launch_cutlass_typed<Kernel, Swapped>(
      a, b, sfa, sfb, m, n, k, alpha, device_index, max_swizzle_size,
      raster_order, splits, sm_count, use_pdl);
}

RasterOrder parse_raster_order(int64_t value) {
  switch (value) {
    case 0:
      return RasterOrder::Heuristic;
    case 1:
      return RasterOrder::AlongM;
    case 2:
      return RasterOrder::AlongN;
  }
  TORCH_CHECK(false, "raster_order must be 0 (heuristic), 1 (along_m), or "
                     "2 (along_n); got ", value);
}

void check_swizzle(int64_t value) {
  TORCH_CHECK(value == 1 || value == 2 || value == 4 || value == 8,
              "swizzle must be one of 1, 2, 4, or 8; got ", value);
}

void check_splits(int64_t value) {
  TORCH_CHECK(value >= 1, "splits must be positive; got ", value);
}

// Pruned 18-config orthogonal W6A8 portfolio (9 small_batch + 5 pipe_tile +
// 4 CUTLASS kernels). Config IDs 0..17 are stable across static dispatch and
// optional runtime autotuning.
at::Tensor launch_w6a8_config(at::Tensor const& a,
                              at::Tensor const& b,
                              at::Tensor const& sfa,
                              at::Tensor const& sfb,
                              int64_t m,
                              int64_t n,
                              int64_t k,
                              double alpha,
                              int device_index,
                              int sm_count,
                              int64_t config_id,
                              int64_t swizzle,
                              int64_t raster_order,
                              at::ScalarType output_dtype,
                              bool use_pdl,
                              int64_t splits = 1) {
  namespace normal = mxfp6_gemm::normal;
  namespace swapped = mxfp6_gemm::swapped;
  check_swizzle(swizzle);
  check_splits(splits);
  RasterOrder const raster = parse_raster_order(raster_order);
  int const swizzle_value = static_cast<int>(swizzle);
  int const splits_value = static_cast<int>(splits);

  if (config_id >= 0 && config_id <= 8) {
    return mxfp6_w6a8_small_batch::launch_small_batch(
        a, b, sfa, sfb, m, n, k, alpha, device_index,
        output_dtype, use_pdl, config_id);
  }
  if (config_id >= 9 && config_id <= 13) {
    return mxfp6_w6a8_pipe_tile::launch_pipe_tile(
        a, b, sfa, sfb, m, n, k, alpha, device_index,
        output_dtype, use_pdl, config_id - 9);
  }
  switch (config_id) {
    case 14:
      return launch_cutlass<swapped::KernelW6A8_128x64Stage3Cooperative, true>(
          a, b, sfa, sfb, m, n, k, alpha, device_index, output_dtype,
          swizzle_value, raster, 1, 0, use_pdl);
    case 15:
      return launch_cutlass<normal::KernelW6A8_128x128x128Pingpong, false>(
          a, b, sfa, sfb, m, n, k, alpha, device_index, output_dtype,
          swizzle_value, raster, 1, 0, use_pdl);
    case 16:
      if (!stream_k_enabled()) {
        return launch_cutlass<normal::KernelW6A8_128x128x128Pingpong, false>(
            a, b, sfa, sfb, m, n, k, alpha, device_index, output_dtype,
            swizzle_value, raster, 1, 0, use_pdl);
      }
      return launch_cutlass<normal::KernelW6A8_128x128x128StreamK, false>(
          a, b, sfa, sfb, m, n, k, alpha, device_index, output_dtype,
          swizzle_value, raster, splits_value, sm_count, use_pdl);
    case 17:
      if (!stream_k_enabled()) {
        return launch_cutlass<swapped::KernelW6A8_128x64Stage3Cooperative, true>(
            a, b, sfa, sfb, m, n, k, alpha, device_index, output_dtype,
            swizzle_value, raster, 1, 0, use_pdl);
      }
      return launch_cutlass<normal::KernelW6A8_128x64x128StreamK, false>(
          a, b, sfa, sfb, m, n, k, alpha, device_index, output_dtype,
          swizzle_value, raster, splits_value, sm_count, use_pdl);
  }
  TORCH_CHECK(false, "unknown W6A8 config_id ", config_id,
              "; expected an integer in [0, ", kMaxW6A8ConfigId, "]");
}

bool set_w6a8_config_cuda(at::Tensor const& anchor,
                          int64_t m,
                          int64_t n,
                          int64_t k,
                          int64_t config_id,
                          int64_t swizzle,
                          int64_t raster_order,
                          std::optional<at::ScalarType> output_dtype,
                          int64_t splits = 1) {
  TORCH_CHECK(anchor.is_cuda(), "anchor must be a CUDA tensor");
  validate_w6a8_problem(m, n, k);
  W6A8ShapeKey const key{
      anchor.get_device(), m, n, k, resolve_output_dtype(output_dtype)};
  std::unique_lock<std::shared_mutex> lock(w6a8_overrides_mutex);
  if (config_id < 0) {
    w6a8_overrides.erase(key);
    return true;
  }
  TORCH_CHECK(config_id <= kMaxW6A8ConfigId,
              "config_id must be in [0, ", kMaxW6A8ConfigId,
              "], or negative to erase; got ", config_id);
  check_swizzle(swizzle);
  check_splits(splits);
  parse_raster_order(raster_order);
  w6a8_overrides[key] = {config_id, swizzle, raster_order, splits};
  return true;
}

std::string w6a8_config_abi_cuda(at::Tensor const& anchor) {
  TORCH_CHECK(anchor.is_cuda(), "anchor must be a CUDA tensor");
  return "native-w6a8-18-v6";
}

std::vector<int64_t> w6a8_select_config_op(int64_t m,
                                           int64_t n,
                                           int64_t k,
                                           int64_t sm_count,
                                           bool stream_k) {
  TORCH_CHECK(m > 0 && n > 0 && k > 0, "W6A8 dimensions must be positive");
  TORCH_CHECK(sm_count >= 0, "sm_count must be non-negative; got ", sm_count);
  int64_t const effective_sms = sm_count > 0
      ? sm_count
      : mxfp_common::active_sm_count(
            -1, mxfp6_w6a8_policy::default_policy_sm_count);
  auto const cfg =
      mxfp6_w6a8_policy::select_config(m, n, k, effective_sms, stream_k);
  return {cfg.config_id, cfg.splits, cfg.swizzle, cfg.raster_order};
}

std::string w6a8_policy_sha256_op() {
  return std::string(mxfp6_w6a8_policy::policy_sha256);
}

// SM-aware W6A8 static dispatcher generated from python/mxfp6/w6a8_dispatch.json.
at::Tensor launch_w6a8_policy(at::Tensor const& a,
                              at::Tensor const& b,
                              at::Tensor const& sfa,
                              at::Tensor const& sfb,
                              int64_t m,
                              int64_t n,
                              int64_t k,
                              double alpha,
                              int device_index,
                              int sm_count,
                              at::ScalarType output_dtype,
                              bool use_pdl) {
  W6A8LaunchConfig override_config{};
  if (find_w6a8_override(
          device_index, m, n, k, output_dtype, override_config)) {
    return launch_w6a8_config(
        a, b, sfa, sfb, m, n, k, alpha, device_index, sm_count,
        override_config.config_id, override_config.swizzle,
        override_config.raster_order, output_dtype, use_pdl,
        override_config.splits);
  }

  bool const compat = output_dtype == at::kBFloat16 &&
      ((k == 2048 && (n == 512 || n == 2048 || n == 4608 || n == 6144)) ||
       (k == 256 && n == 2048)) &&
      mxfp6_gemm::qwen35_tp2_compat(device_index);
  auto cfg = mxfp6_w6a8_policy::select_config(
      m, n, k, sm_count, !compat && stream_k_enabled());
  if (compat) {
    // Match v5's FP32 reduction order. Its underfilled prefill waves used
    // Stream-K, so forcing a serial reduction everywhere also changes logits.
    if (m > 128) {
      int64_t const tiles = ((m + 127) / 128) * (n / 128);
      int64_t const tail = tiles % sm_count;
      if (stream_k_enabled() && k >= 2048 &&
          (tiles < sm_count ||
           (tiles <= 4LL * sm_count && tail > 0 && tail < sm_count / 2))) {
        cfg = {16, 1, 1, 0};
      }
    } else if (cfg.config_id <= 8 && cfg.config_id != 2 &&
               cfg.config_id != 5 && cfg.config_id != 7) {
      // Replace only the split reductions with single-WarpK or pipe tiles.
      cfg = {m <= 8 ? 2 : m <= 16 ? 5 : m <= 32 ? 7 : 10, 1, 1, 0};
    }
  }
  return launch_w6a8_config(
      a, b, sfa, sfb, m, n, k, alpha, device_index, sm_count,
      cfg.config_id, cfg.swizzle, cfg.raster_order, output_dtype, use_pdl,
      cfg.splits);
}

at::Tensor gemm_w6a8_cuda_impl(at::Tensor const& a,
                               at::Tensor const& b,
                               at::Tensor const& sfa,
                               at::Tensor const& sfb,
                               int64_t m,
                               int64_t n,
                               int64_t k,
                               double alpha,
                               int64_t config_id,
                               int64_t swizzle,
                               int64_t raster_order,
                               at::ScalarType output_dtype,
                               int64_t splits = 1,
                               bool use_pdl = false) {
#if !defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  TORCH_CHECK(false, "mxfp6_torch must be compiled for sm_120a");
#else
  validate_w6a8_problem(m, n, k);
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  c10::cuda::CUDAGuard device_guard(a.device());
  check_input(a, "a", a.device());
  check_input(sfa, "sfa", a.device());
  validate_w6a8_weight(b, sfb, n, k, a.device());
  TORCH_CHECK(a.numel() == m * k,
              "a must contain exactly ", m * k,
              " E4M3 bytes; got ", a.numel());
  TORCH_CHECK(sfa.numel() == round_up(m, 128) * k / 32,
              "sfa has an invalid physical-layout size");

  int const device_index = a.get_device();
  int const sm_count = require_sm120_sm_count(device_index, "mxfp6::gemm_w6a8");
  if (config_id >= 0) {
    return launch_w6a8_config(
        a, b, sfa, sfb, m, n, k, alpha, device_index,
        sm_count, config_id, swizzle, raster_order,
        output_dtype, use_pdl, splits);
  }
  return launch_w6a8_policy(
      a, b, sfa, sfb, m, n, k, alpha, device_index,
      sm_count, output_dtype, use_pdl);
#endif
}

at::Tensor gemm_w6a8_cuda(at::Tensor const& a,
                          at::Tensor const& b,
                          at::Tensor const& sfa,
                          at::Tensor const& sfb,
                          int64_t m,
                          int64_t n,
                          int64_t k,
                          double alpha,
                          std::optional<at::ScalarType> output_dtype,
                          bool use_pdl) {
  return gemm_w6a8_cuda_impl(
      a, b, sfa, sfb, m, n, k, alpha, -1, 1, 0,
      resolve_output_dtype(output_dtype), 1, use_pdl);
}

// Prequantized producer entry; identical dispatch/workspace and PDL policy
// to gemm_from_float. The preceding producer must signal grid readiness or
// finish normally before the consumer's dependency wait can complete.
at::Tensor gemm_w6a8_pdl_cuda(at::Tensor const& a,
                             at::Tensor const& b,
                             at::Tensor const& sfa,
                             at::Tensor const& sfb,
                             int64_t m, int64_t n, int64_t k,
                             double alpha,
                             std::optional<at::ScalarType> output_dtype) {
  return gemm_w6a8_cuda_impl(a, b, sfa, sfb, m, n, k, alpha, -1, 1, 0,
                            resolve_output_dtype(output_dtype), 1, true);
}

at::Tensor gemm_w6a8_config_cuda(at::Tensor const& a,
                                 at::Tensor const& b,
                                 at::Tensor const& sfa,
                                 at::Tensor const& sfb,
                                 int64_t m,
                                 int64_t n,
                                 int64_t k,
                                 double alpha,
                                 int64_t config_id,
                                 int64_t swizzle,
                                 int64_t raster_order,
                                 std::optional<at::ScalarType> output_dtype,
                                 int64_t splits,
                                 bool use_pdl) {
  TORCH_CHECK(config_id >= 0,
              "config_id must be nonnegative; got ", config_id);
  // Explicit configs are candidate probes used by the autotuner. Only the
  // selected production dispatch should contribute to arena capacity.
  WorkspaceCollectionGuard collection_guard(false);
  return gemm_w6a8_cuda_impl(
      a, b, sfa, sfb, m, n, k, alpha,
      config_id, swizzle, raster_order, resolve_output_dtype(output_dtype),
      splits, use_pdl);
}

at::Tensor gemm_from_float_cuda_impl(at::Tensor const& input,
                                     at::Tensor const& b,
                                     at::Tensor const& sfb,
                                     int64_t n,
                                     double alpha,
                                     int64_t config_id,
                                     int64_t swizzle,
                                     int64_t raster_order,
                                     at::ScalarType output_dtype,
                                     int64_t splits = 1,
                                     bool silu_and_mul = false) {
#if !defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)
  TORCH_CHECK(false, "mxfp6_torch must be compiled for sm_120a");
#else
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(input.dim() == 2, "input must have shape [M,K]");
  int64_t const m = input.size(0);
  int64_t const k = input.size(1) / (silu_and_mul ? 2 : 1);
  TORCH_CHECK(!silu_and_mul || input.size(1) % 256 == 0,
              "SwiGLU input must have 2K columns with K divisible by 128");
  validate_w6a8_problem(m, n, k);

  c10::cuda::CUDAGuard device_guard(input.device());
  validate_w6a8_weight(b, sfb, n, k, input.device());

  int const device_index = input.get_device();
  int const sm_count = require_sm120_sm_count(
      device_index, "mxfp6::gemm_from_float");

  auto quantized = silu_and_mul
      ? mxfp6_gemm::torch_ext::silu_and_mul_mxfp8_cuda(input)
      : mxfp6_gemm::torch_ext::quantize_mxfp8_cuda(input);
  if (config_id >= 0) {
    return launch_w6a8_config(
        std::get<0>(quantized), b, std::get<1>(quantized), sfb,
        m, n, k, alpha, device_index, sm_count,
        config_id, swizzle, raster_order, output_dtype, true, splits);
  }
  return launch_w6a8_policy(
      std::get<0>(quantized), b, std::get<1>(quantized), sfb,
      m, n, k, alpha, device_index, sm_count, output_dtype, true);
#endif
}

at::Tensor gemm_from_swiglu_cuda(at::Tensor const& input,
                                at::Tensor const& b,
                                at::Tensor const& sfb,
                                int64_t n,
                                double alpha,
                                std::optional<at::ScalarType> output_dtype) {
  return gemm_from_float_cuda_impl(
      input, b, sfb, n, alpha, -1, 1, 0,
      resolve_output_dtype(output_dtype), 1, true);
}

at::Tensor gemm_from_float_cuda(at::Tensor const& input,
                                at::Tensor const& b,
                                at::Tensor const& sfb,
                                int64_t n,
                                double alpha,
                                std::optional<at::ScalarType> output_dtype) {
  return gemm_from_float_cuda_impl(
      input, b, sfb, n, alpha, -1, 1, 0,
      resolve_output_dtype(output_dtype));
}

at::Tensor gemm_from_float_config_cuda(at::Tensor const& input,
                                       at::Tensor const& b,
                                       at::Tensor const& sfb,
                                       int64_t n,
                                       double alpha,
                                       int64_t config_id,
                                       int64_t swizzle,
                                       int64_t raster_order,
                                       std::optional<at::ScalarType> output_dtype,
                                       int64_t splits) {
  TORCH_CHECK(config_id >= 0,
              "config_id must be nonnegative; got ", config_id);
  WorkspaceCollectionGuard collection_guard(false);
  return gemm_from_float_cuda_impl(
      input, b, sfb, n, alpha, config_id, swizzle, raster_order,
      resolve_output_dtype(output_dtype), splits);
}


void begin_workspace_planning_cuda(at::Tensor const& anchor) {
  workspace_pool.begin_workspace_planning_cuda(anchor);
}
c10::Dict<std::string, int64_t> finalize_workspace_planning_cuda(at::Tensor const& anchor) {
  return workspace_pool.finalize_workspace_planning_cuda(anchor);
}
c10::Dict<std::string, int64_t> workspace_stats_cuda(at::Tensor const& anchor) {
  return workspace_pool.workspace_stats_cuda(anchor);
}
bool workspace_barriers_zero_cuda(at::Tensor const& anchor) {
  return workspace_pool.workspace_barriers_zero_cuda(anchor);
}
bool set_workspace_collection_cuda(at::Tensor const& anchor, bool enabled) {
  return workspace_pool.set_workspace_collection_cuda(anchor, enabled);
}

}  // namespace

bool mxfp6_gemm::qwen35_tp2_compat(int device) {
  std::shared_lock<std::shared_mutex> lock(w6a8_overrides_mutex);
  return qwen35_tp2_devices.count(device) != 0;
}

TORCH_LIBRARY(mxfp6, m) {
  m.def("set_qwen35_tp2_compat(Tensor anchor, bool enabled) -> ()");
  m.def("gemm_w6a8(Tensor a, Tensor b, Tensor sfa, Tensor sfb, "
        "int m, int n, int k, float alpha=1.0, "
        "ScalarType? out_dtype=None, bool use_pdl=False) -> Tensor");
  m.def("gemm_w6a8_config(Tensor a, Tensor b, Tensor sfa, Tensor sfb, "
        "int m, int n, int k, float alpha, int config_id, int swizzle, "
        "int raster_order, ScalarType? out_dtype=None, int splits=1, "
        "bool use_pdl=False) -> Tensor");
  m.def("gemm_w6a8_pdl(Tensor a, Tensor b, Tensor sfa, Tensor sfb, "
        "int m, int n, int k, float alpha=1.0, ScalarType? out_dtype=None) -> Tensor");
  m.def("gemm_from_swiglu(Tensor input, Tensor b, Tensor sfb, "
        "int n, float alpha=1.0, ScalarType? out_dtype=None) -> Tensor");
  m.def("gemm_from_float(Tensor input, Tensor b, Tensor sfb, "
        "int n, float alpha=1.0, ScalarType? out_dtype=None) -> Tensor");
  m.def("gemm_from_float_config(Tensor input, Tensor b, Tensor sfb, "
        "int n, float alpha, int config_id, int swizzle, "
        "int raster_order, ScalarType? out_dtype=None, int splits=1) -> Tensor");
  m.def("set_w6a8_config(Tensor anchor, int m, int n, int k, "
        "int config_id, int swizzle, int raster_order, "
        "ScalarType? out_dtype=None, int splits=1) -> bool");
  m.def("w6a8_config_abi(Tensor anchor) -> str");
  m.def("w6a8_select_config(int m, int n, int k, int sm_count=0, bool stream_k=True) -> int[]",
        &w6a8_select_config_op);
  m.def("w6a8_policy_sha256() -> str", &w6a8_policy_sha256_op);
  m.def("begin_workspace_planning(Tensor anchor) -> ()");
  m.def("finalize_workspace_planning(Tensor anchor) -> Dict(str, int)");
  m.def("workspace_stats(Tensor anchor) -> Dict(str, int)");
  m.def("workspace_barriers_zero(Tensor anchor) -> bool");
  m.def("_set_workspace_collection(Tensor anchor, bool enabled) -> bool");
  m.def("pack_fp6(Tensor codes) -> Tensor");
  m.def("unpack_fp6(Tensor packed, int rows, int k) -> Tensor");
  m.def("pad_fp6(Tensor packed) -> Tensor");
  m.def("expand_fp6_to_fp8(Tensor packed, int rows, int k) -> Tensor");
  m.def("quantize_mxfp8(Tensor input) -> (Tensor values, Tensor scales)");
  m.def("quantize_mxfp8_dual(Tensor input) -> "
        "(Tensor values, Tensor logical_scales, Tensor packed_scales)");
  m.def("quantize_mxfp8_dual_out("
        "Tensor(a!) output, Tensor(b!) logical_scales, "
        "Tensor(c!) packed_scales, Tensor input) -> ()");
  m.def("quantize_mxfp6(Tensor input) -> (Tensor values, Tensor scales)");
  m.def("pack_scales(Tensor logical, int rows, int k) -> Tensor");
  m.def("unpack_scales(Tensor packed, int rows, int k) -> Tensor");
}

TORCH_LIBRARY_IMPL(mxfp6, CUDA, m) {
  m.impl("gemm_w6a8", &gemm_w6a8_cuda);
  m.impl("gemm_w6a8_config", &gemm_w6a8_config_cuda);
  m.impl("gemm_from_float", &gemm_from_float_cuda);
  m.impl("gemm_w6a8_pdl", &gemm_w6a8_pdl_cuda);
  m.impl("gemm_from_swiglu", &gemm_from_swiglu_cuda);
  m.impl("gemm_from_float_config", &gemm_from_float_config_cuda);
  m.impl("set_w6a8_config", &set_w6a8_config_cuda);
  m.impl("w6a8_config_abi", &w6a8_config_abi_cuda);
  m.impl("set_qwen35_tp2_compat", &set_qwen35_tp2_compat_cuda);
  m.impl("begin_workspace_planning", &begin_workspace_planning_cuda);
  m.impl("finalize_workspace_planning", &finalize_workspace_planning_cuda);
  m.impl("workspace_stats", &workspace_stats_cuda);
  m.impl("workspace_barriers_zero", &workspace_barriers_zero_cuda);
  m.impl("_set_workspace_collection", &set_workspace_collection_cuda);
  m.impl("pack_fp6", &mxfp6_gemm::torch_ext::pack_fp6_cuda);
  m.impl("unpack_fp6", &mxfp6_gemm::torch_ext::unpack_fp6_cuda);
  m.impl("pad_fp6", &mxfp6_gemm::torch_ext::pad_fp6_cuda);
  m.impl("expand_fp6_to_fp8",
         &mxfp6_gemm::torch_ext::expand_fp6_to_fp8_cuda);
  m.impl("quantize_mxfp8", &mxfp6_gemm::torch_ext::quantize_mxfp8_cuda);
  m.impl("quantize_mxfp8_dual",
         &mxfp6_gemm::torch_ext::quantize_mxfp8_dual_cuda);
  m.impl("quantize_mxfp8_dual_out",
         &mxfp6_gemm::torch_ext::quantize_mxfp8_dual_out_cuda);
  m.impl("quantize_mxfp6", &mxfp6_gemm::torch_ext::quantize_mxfp6_cuda);
  m.impl("pack_scales", &mxfp6_gemm::torch_ext::pack_scales_cuda);
  m.impl("unpack_scales", &mxfp6_gemm::torch_ext::unpack_scales_cuda);
}
