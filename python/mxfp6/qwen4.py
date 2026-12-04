"""Fused Qwen4-35B-A3B gated residual read for SM120 decode."""

import torch

from ._loader import load_library


def pack_qwen4_gr_weight(values: torch.Tensor, logical_scales: torch.Tensor):
    """Reorder checkpoint E3M2 bytes and E8M0 scales once during model loading."""
    if values.dtype != torch.uint8 or logical_scales.dtype != torch.uint8:
        raise TypeError("expected uint8 checkpoint values and scales")
    if values.device != logical_scales.device or values.ndim != 2:
        raise ValueError("expected a weight matrix and scales on the same device")
    if values.shape not in ((256, 6144), (8192, 192)):
        raise ValueError("expected Qwen4 GR down or up checkpoint geometry")
    n, packed_k = values.shape
    groups = packed_k // 24
    if logical_scales.shape != (n, groups):
        raise ValueError("expected one logical weight scale for each 32 K elements")
    # In each warp, a lane consumes four 3-byte E3M2 groups in MMA register
    # order. Group four K steps into three coalesced 128-bit loads per lane.
    tiles = values.reshape(n // 16, 2, 8, groups, 4, 2, 3)
    lanes = tiles.permute(0, 3, 2, 4, 5, 1, 6).contiguous()
    lanes = lanes.view(n // 16, groups // 4, 4, 32, 12).transpose(2, 3).contiguous()
    vectors = lanes.view(n // 16, groups // 4, 32, 3, 16).transpose(2, 3).contiguous()
    scales = logical_scales.reshape(n // 16, 16, groups // 4, 4).transpose(1, 2)
    return vectors, scales.contiguous()


def qwen4_gr_decode(
    xn: torch.Tensor,
    down: tuple[torch.Tensor, torch.Tensor],
    up: tuple[torch.Tensor, torch.Tensor],
    injection_weight: torch.Tensor | None = None,
    *,
    schedule: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mix aligned, normalized BF16 streams [M,8192] for 1–64 tokens.

    Pass weights from pack_qwen4_gr_weight and the BF16 [4,8192] injection
    weight for decoder blocks. Omit injection_weight for the final mixer.
    On RTX 5090 the auto schedule uses one launch at M=1, two at M=2–16,
    and three at M=17–64. Use single to
    force one cooperative launch, after_partials or after_quant to test a
    two-launch boundary, or three for independent down, reduction, and up grids.
    Returns the BF16 mixed input [M,2048] and optional raw injection logits [M,4].
    """
    load_library()
    return torch.ops.mxfp6.qwen4_gr_decode(xn, *down, *up, injection_weight, schedule)
