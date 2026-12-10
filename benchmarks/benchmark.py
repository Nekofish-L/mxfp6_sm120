#!/usr/bin/env python3
"""Correctness and performance benchmark for native W6A8 GEMM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Callable

import torch

from model_shapes import DEFAULT_SHAPES, QWEN35_27B_TP2_NK


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "build" / "mxfp6_torch.so"
SHAPE_NAMES = {(n, k): name for name, n, k in QWEN35_27B_TP2_NK}


@dataclass(frozen=True)
class Timing:
    """Independently profiled CUDA kernel latencies."""

    kernel_us: float
    conversion_us: float = 0.0


def parse_shapes(value: str) -> list[tuple[int, int, int]]:
    shapes = []
    for item in value.split(","):
        try:
            m, n, k = (int(x) for x in item.lower().split("x"))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid shape {item!r}; expected MxNxK"
            ) from exc
        shapes.append((m, n, k))
    return shapes


def decode_e3m2(codes: torch.Tensor) -> torch.Tensor:
    raw = codes.to(torch.int32)
    exponent = (raw >> 2) & 0x07
    mantissa = raw & 0x03
    subnormal = mantissa.float() * (2.0**-4)
    normal = torch.ldexp(1.0 + mantissa.float() / 4.0, exponent - 3)
    value = torch.where(exponent == 0, subnormal, normal)
    return torch.where((raw & 0x20) != 0, -value, value)


def make_inputs(mxfp6, m: int, n: int, k: int, seed: int, dtype: torch.dtype):
    if m <= 0 or n <= 0 or n % 8 or k <= 0 or k % 128:
        raise ValueError(
            "M must be positive, N a multiple of 8, and K a multiple of 128"
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    # Restrict magnitudes to <= 1.75 so large-K reference results stay finite.
    a_codes = torch.randint(0, 16, (m, k), generator=generator, dtype=torch.uint8)
    b_codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8)
    a_codes |= torch.randint(0, 2, (m, k), generator=generator, dtype=torch.uint8) << 5
    b_codes |= torch.randint(0, 2, (n, k), generator=generator, dtype=torch.uint8) << 5

    source = decode_e3m2(a_codes).to(device="cuda", dtype=dtype)
    sfb = torch.full((n, k // 32), 0x7F, dtype=torch.uint8, device="cuda")
    return source, mxfp6.pack_operand(b_codes.cuda(), sfb)


def check_float_correctness(
    mxfp6, source, weight, out_dtype: torch.dtype
) -> tuple[float, float]:
    actual = mxfp6.gemm(source, weight, out_dtype=out_dtype)
    quantized = mxfp6.quantize_activation(source)
    a_values = quantized.values.view(quantized.shape).view(
        torch.float8_e4m3fn
    ).float()
    a_scales = mxfp6.unpack_scales(
        quantized.scales, quantized.rows, quantized.k
    )
    a_ref = a_values * torch.ldexp(
        torch.ones_like(a_scales, dtype=torch.float32),
        a_scales.to(torch.int32) - 127,
    ).repeat_interleave(32, dim=1)
    b_codes, b_scales = mxfp6.unpack_operand(weight)
    b_ref = decode_e3m2(b_codes) * torch.ldexp(
        torch.ones_like(b_scales, dtype=torch.float32),
        b_scales.to(torch.int32) - 127,
    ).repeat_interleave(32, dim=1)
    reference = (a_ref @ b_ref.t()).to(out_dtype)
    torch.cuda.synchronize()
    error = (actual.float() - reference.float()).abs()
    denominator = actual.double().square().sum() + reference.double().square().sum()
    relative_diff = (
        1.0
        - 2.0 * (actual.double() * reference.double()).sum() / denominator
    ).item()
    torch.testing.assert_close(actual, reference, rtol=2e-3, atol=0.25)
    return error.max().item(), relative_diff


def benchmark_operation(
    run: Callable[[], object],
    kernel_filter: Callable[[str], bool],
    warmup: int,
    iterations: int,
    flush_l2_mb: int,
) -> Timing:
    """Measure selected CUDA kernels without using host-side elapsed time."""
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    flush = None
    if flush_l2_mb > 0:
        flush = torch.empty(
            flush_l2_mb * 1_000_000 // 4, dtype=torch.int32, device="cuda"
        )

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA], acc_events=True
    ) as profiler:
        for _ in range(iterations):
            if flush is not None:
                flush.zero_()
            run()
    torch.cuda.synchronize()

    kernel_times = [
        event.self_device_time_total
        for event in profiler.events()
        if event.device_type.name == "CUDA" and kernel_filter(event.name.lower())
    ]
    if len(kernel_times) < iterations:
        raise RuntimeError(
            f"expected at least {iterations} main kernels, profiler found "
            f"{len(kernel_times)}"
        )
    return Timing(kernel_us=sum(kernel_times) / iterations)


def benchmark_float(
    mxfp6,
    source: torch.Tensor,
    weight,
    warmup: int,
    iterations: int,
    flush_l2_mb: int,
    out_dtype: torch.dtype,
) -> Timing:
    # A profiler event spans kernel residency, not just instructions issued by
    # that kernel. With PDL, the fused GEMM can be resident while it waits for
    # the quantizer's GDC signal. Profile prequantized GEMM and quantization in
    # separate runs so the two reported compute times cannot include that wait.
    quantized = mxfp6.quantize_activation(source)
    mxfp6.autotune_w6a8(quantized, weight, out_dtype=out_dtype)
    a_values, sfa = quantized.values, quantized.scales
    direct_run = lambda: torch.ops.mxfp6.gemm_w6a8(
        a_values,
        weight.values,
        sfa,
        weight.scales,
        source.size(0),
        weight.rows,
        source.size(1),
        1.0,
        out_dtype,
    )
    direct = benchmark_operation(
        direct_run,
        lambda name: any(
            marker in name
            for marker in ("cutlass", "mxfp6_w6a8_small_batch", "mxfp6_w6a8_pipe_tile")
        ),
        warmup,
        iterations,
        flush_l2_mb,
    )
    quant = benchmark_operation(
        lambda: torch.ops.mxfp6.quantize_mxfp8(source),
        lambda name: "quantize_mx_kernel" in name,
        warmup,
        iterations,
        0,
    )
    return Timing(
        kernel_us=direct.kernel_us,
        conversion_us=quant.kernel_us,
    )


def quantize_fp8_per_block(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 128x128 blocks for vLLM's block-scaled FP8 kernel."""
    m, k = x.shape
    padded_m = ((m + 127) // 128) * 128
    padded_k = ((k + 127) // 128) * 128
    padded = torch.zeros((padded_m, padded_k), dtype=x.dtype, device=x.device)
    padded[:m, :k] = x
    blocks = padded.view(-1, 128, padded_k // 128, 128)
    scale = blocks.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1.0e-4)
    scale = scale / 448.0
    values = (blocks / scale).to(torch.float8_e4m3fn)
    return values.view_as(padded)[:m, :k].contiguous(), scale.flatten(1, 3)


def benchmark_fp8(
    m: int,
    n: int,
    k: int,
    seed: int,
    input_dtype: torch.dtype,
    out_dtype: torch.dtype,
    iterations: int,
    warmup: int,
    flush_l2_mb: int,
) -> Timing:
    try:
        from vllm import _custom_ops as vllm_ops
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8,
        )
    except ImportError as error:
        raise RuntimeError(
            "--compare-fp8 requires an installed vLLM build with SM120 CUTLASS ops"
        ) from error

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    a_source = torch.randn((m, k), device="cuda", dtype=input_dtype)
    b_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    a, scale_a = per_token_group_quant_fp8(
        a_source, 128, use_ue8m0=False
    )
    b, scale_b = quantize_fp8_per_block(b_bf16)
    run = lambda: vllm_ops.cutlass_scaled_mm(
        a,
        b.t(),
        scale_a=scale_a,
        scale_b=scale_b.t(),
        # Match the native MXFP6/W6A8 output type.  Keeping this identical is
        # important for both output traffic and epilogue cost.
        out_dtype=out_dtype,
    )
    return benchmark_operation(
        run,
        lambda name: "cutlass" in name,
        warmup,
        iterations,
        flush_l2_mb,
    )


def benchmark_torch_scaled_mm(
    mxfp6,
    source: torch.Tensor,
    weight,
    iterations: int,
    warmup: int,
    flush_l2_mb: int,
    check: bool,
    out_dtype: torch.dtype,
) -> Timing:
    """Benchmark PyTorch's dense FP8 GEMM on the same numerical inputs.

    The synthetic activation values and unit-scaled E3M2 weights are
    representable in E4M3 with unit scales. Convert them before timing.
    """
    a_fp8 = source.to(torch.float8_e4m3fn)
    b_fp8 = mxfp6.expand_fp6_to_fp8(weight.values, weight.rows, weight.k)
    scale_a = torch.ones((), dtype=torch.float32, device="cuda")
    scale_b = torch.ones((), dtype=torch.float32, device="cuda")
    run = lambda: torch._scaled_mm(
        a_fp8,
        b_fp8.t(),
        scale_a,
        scale_b,
        out_dtype=out_dtype,
        use_fast_accum=False,
    )
    if check:
        expected = mxfp6.gemm(source, weight, out_dtype=out_dtype)
        torch.testing.assert_close(run(), expected, rtol=2e-3, atol=0.25)
        torch.cuda.synchronize()
    return benchmark_operation(
        run,
        lambda name: any(
            marker in name
            for marker in ("nvjet_sm120", "cutlass", "cublas", "scaled_mm")
        ),
        warmup,
        iterations,
        flush_l2_mb,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes",
        type=parse_shapes,
        default=DEFAULT_SHAPES,
        help="comma-separated MxNxK problems",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--flush-l2-mb",
        type=int,
        default=256,
        help="L2 flush buffer size before every profiled GEMM; use 0 for warm-cache",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument(
        "--activation-input",
        choices=("fp16", "bf16"),
        default="bf16",
        help="activation dtype before quantization to MXFP8",
    )
    parser.add_argument(
        "--output-dtype",
        choices=("fp16", "bf16"),
        default="fp16",
        help="native and comparison GEMM output dtype (default: fp16)",
    )
    parser.add_argument(
        "--check-all", action="store_true", help="run FP32 reference for every shape"
    )
    parser.add_argument(
        "--compare-fp8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="also run the installed vLLM block-scaled FP8 CUTLASS kernel",
    )
    parser.add_argument(
        "--compare-torch-scaled-mm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="also run torch._scaled_mm with losslessly expanded FP8 inputs",
    )
    options = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) != (12, 0):
        raise RuntimeError(f"SM120 is required; found SM{major}{minor}")
    if not options.library.is_file():
        raise FileNotFoundError(
            f"{options.library} was not found; run: cmake --build build -j"
        )
    if (
        options.warmup < 0
        or options.iterations <= 0
        or options.flush_l2_mb < 0
    ):
        raise ValueError(
            "warmup/flush-l2-mb must be nonnegative and "
            "iterations must be positive"
        )

    os.environ["MXFP6_LIBRARY_PATH"] = str(options.library.resolve())
    os.environ.setdefault(
        "MXFP6_AUTOTUNE_FLUSH_L2_MB", str(options.flush_l2_mb)
    )
    sys.path.insert(0, str(ROOT / "python"))
    import mxfp6

    mxfp6.load_library()
    out_dtype = (
        torch.float16
        if options.output_dtype == "fp16"
        else torch.bfloat16
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"Device: {torch.cuda.get_device_name()} (SM120)")
    print(
        f"Op: {options.activation_input.upper()} activation -> native "
        f"MXFP8 x MXFP6 -> {options.output_dtype.upper()}"
    )
    print(
        "Latency: CUDA kernels only; native total is the sum of the "
        "independently measured GEMM and activation-conversion kernels"
    )
    vllm_fp8_kernel_speedups: list[tuple[int, float]] = []
    torch_fp8_speedups: list[tuple[int, float]] = []

    dtype = torch.float16 if options.activation_input == "fp16" else torch.bfloat16
    for index, (m, n, k) in enumerate(options.shapes):
        layer = SHAPE_NAMES.get((n, k), "custom")
        source, packed_b = make_inputs(mxfp6, m, n, k, options.seed + index, dtype)
        if index == 0 or options.check_all:
            max_abs, diff = check_float_correctness(
                mxfp6, source, packed_b, out_dtype
            )
            correctness = f"max_abs={max_abs:.4g}, diff={diff:.3g}"
        else:
            correctness = "check=skipped"

        timing = benchmark_float(
            mxfp6,
            source,
            packed_b,
            options.warmup,
            options.iterations,
            options.flush_l2_mb,
            out_dtype,
        )
        compute_us = timing.kernel_us + timing.conversion_us
        compute_tflops = 2.0 * m * n * k / compute_us / 1.0e6
        kernel_tflops = 2.0 * m * n * k / timing.kernel_us / 1.0e6
        # Include the floating activation reads and quantizer output writes.
        input_bytes = n * k * 3 // 4 + m * k * 3
        scale_bytes = (n + ((m + 127) // 128) * 128) * k // 32
        output_bytes = m * n * 2
        bandwidth = (
            input_bytes + scale_bytes + output_bytes
        ) / compute_us / 1.0e3
        comparison = ""
        if options.compare_fp8:
            fp8_timing = benchmark_fp8(
                m,
                n,
                k,
                options.seed + index,
                source.dtype,
                out_dtype,
                options.iterations,
                options.warmup,
                options.flush_l2_mb,
            )
            comparison = (
                f" | vLLM block-FP8 gemm={fp8_timing.kernel_us:8.3f} us | "
                f"native GEMM speedup="
                f"{fp8_timing.kernel_us / timing.kernel_us:5.3f}x"
            )
            vllm_fp8_kernel_speedups.append(
                (m, fp8_timing.kernel_us / timing.kernel_us)
            )
        if options.compare_torch_scaled_mm:
            torch_fp8_timing = benchmark_torch_scaled_mm(
                mxfp6,
                source,
                packed_b,
                options.iterations,
                options.warmup,
                options.flush_l2_mb,
                index == 0 or options.check_all,
                out_dtype,
            )
            comparison += (
                f" | torch._scaled_mm gemm="
                f"{torch_fp8_timing.kernel_us:8.3f} us | "
                f"native GEMM speedup="
                f"{torch_fp8_timing.kernel_us / timing.kernel_us:5.3f}x"
            )
            torch_fp8_speedups.append(
                (m, torch_fp8_timing.kernel_us / timing.kernel_us)
            )
        print(
            f" > Perf (layer={layer}, m={m:6}, n={n:6}, k={k:6}, "
            f"layout=NT, input={options.activation_input}, w6a8): "
            f"gemm+quant={compute_us:8.3f} us "
            f"(gemm={timing.kernel_us:8.3f}, quant={timing.conversion_us:6.3f}) | "
            f"{compute_tflops:7.2f} gemm+quant TFLOPS | "
            f"{kernel_tflops:7.2f} gemm TFLOPS | "
            f"{bandwidth:7.2f} GB/s | {correctness}{comparison}"
        )

    if vllm_fp8_kernel_speedups:
        print(
            "MXFP6 isolated-GEMM speedup over vLLM block-scaled FP8 "
            "(FP8 GEMM time / MXFP6 GEMM time):"
        )
        for batch in sorted({m for m, _ in vllm_fp8_kernel_speedups}):
            values = [
                value
                for m, value in vllm_fp8_kernel_speedups
                if m == batch
            ]
            geometric_mean = math.exp(
                sum(math.log(value) for value in values) / len(values)
            )
            print(
                f"  bs{batch:<4}: {geometric_mean:.3f}x "
                f"over {len(values)} shapes"
            )
        kernel_overall = math.exp(
            sum(math.log(value) for _, value in vllm_fp8_kernel_speedups)
            / len(vllm_fp8_kernel_speedups)
        )
        print(
            f"  overall: {kernel_overall:.3f}x over "
            f"{len(vllm_fp8_kernel_speedups)} shapes"
        )

    if torch_fp8_speedups:
        print(
            "MXFP6 isolated-GEMM speedup over torch._scaled_mm "
            "(torch GEMM time / MXFP6 GEMM time):"
        )
        for batch in sorted({m for m, _ in torch_fp8_speedups}):
            values = [value for m, value in torch_fp8_speedups if m == batch]
            geometric_mean = math.exp(
                sum(math.log(value) for value in values) / len(values)
            )
            print(
                f"  bs{batch:<4}: {geometric_mean:.3f}x "
                f"over {len(values)} shapes"
            )
        overall = math.exp(
            sum(math.log(value) for _, value in torch_fp8_speedups)
            / len(torch_fp8_speedups)
        )
        print(
            f"  overall: {overall:.3f}x over "
            f"{len(torch_fp8_speedups)} shapes"
        )

if __name__ == "__main__":
    main()
