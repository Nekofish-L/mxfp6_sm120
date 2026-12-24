"""Qwen4-35B-A3B gated residual and routed expert kernels for SM120."""

import torch

from ._loader import load_library
from .qwen35 import Qwen35GroupedWorkspace, _grouped_gemm_out


def qwen4_m64_grouped_gemm_out(
    workspace: Qwen35GroupedWorkspace,
    hidden: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    renormalize: bool = True,
) -> None:
    """Write TP2 routed W2 output with the four-way grouped W1 order at M64."""
    if hidden.shape != (64, 2048):
        raise ValueError("Qwen4 M64 requires hidden shape [64,2048]")
    load_library()
    _grouped_gemm_out(
        workspace, hidden, router_logits, w1, w1_scales, w2, w2_scales,
        renormalize, torch.ops.mxfp6.qwen4_m64_grouped_w1_silu_mxfp8_out,
    )


def pack_qwen4_gr_weight(values: torch.Tensor, logical_scales: torch.Tensor):
    """Reorder checkpoint E3M2 bytes and E8M0 scales once during model loading.

    For up projections ``(8192, 192)``, rows are additionally interleaved from
    stream-major ``[4, 2048]`` to channel-major ``[2048, 4]`` so each 16-row
    SM120 MMA tile holds 4 channels across all 4 residual streams, enabling
    register-only warp-shuffle stream reduction without shared-memory transpose.
    """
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
    if values.shape == (8192, 192):
        values = values.view(4, 2048, packed_k).transpose(0, 1).contiguous().view(n, packed_k)
        logical_scales = (
            logical_scales.view(4, 2048, groups).transpose(0, 1).contiguous().view(n, groups)
        )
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
    Uses L1-direct Split-K down + Tensor Core m16n8k16 injection + last-CTA
    SiLU/quant + stream-interleaved up/gate_mix with PDL weight prefetching.
    Returns the BF16 mixed input [M,2048] and optional raw injection logits [M,4].
    """
    load_library()
    return torch.ops.mxfp6.qwen4_gr_decode(xn, *down, *up, injection_weight, schedule)


def qwen4_gr_forward(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    down: tuple[torch.Tensor, torch.Tensor],
    up: tuple[torch.Tensor, torch.Tensor],
    *,
    prev_block_output: torch.Tensor | None = None,
    prev_injection: torch.Tensor | None = None,
    injection_weight: torch.Tensor | None = None,
    down_cutlass: tuple[torch.Tensor, torch.Tensor] | None = None,
    up_cutlass: tuple[torch.Tensor, torch.Tensor] | None = None,
    shared_expert_gate_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    emit_mxfp8: bool = True,
    schedule: str = "auto",
    tp2_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """End-to-end fused Qwen4-35B-A3B MXFP6 Gated Residual across all M >= 1.

    Fuses upstream residual combine + grouped GemmaRMSNorm + MXFP8(xn) quant,
    internal W6A8 down/up + BF16 injection + SiLU + gated stream mix, and
    downstream bit-exact MXFP8(x_mix) quantization (in CUTLASS packed UE8M0
    scale layout) plus optional MoE shared_expert_gate [1, 2048] projection.

    Auto schedule partitions fusion boundaries by token regime on RTX 5090:
      - M <= 128:      3-launch PDL full-fused (custom L1-direct Split-K + interleaved up)
      - 129 <= M <= 256: 4-launch PDL hybrid (custom Split-K down + CUTLASS TMA up)
      - M > 256:       5-launch PDL CUTLASS Split-K down + TMA up + fused glue
    For TP2 prefill, pass (local_mailbox, peer_mailbox, local_epochs) and the
    unreduced local prev_block_output. Both ranks must issue the same sequence
    of calls on one stream. See docs/producer-fusion.md for the workspace layout.
    """
    load_library()
    dw_raw, ds_packed = down_cutlass if down_cutlass is not None else (None, None)
    uw_raw, us_packed = up_cutlass if up_cutlass is not None else (None, None)
    return torch.ops.mxfp6.qwen4_gr_forward(
        residual,
        prev_block_output,
        prev_injection,
        norm_weight,
        *down,
        *up,
        injection_weight,
        dw_raw,
        ds_packed,
        uw_raw,
        us_packed,
        shared_expert_gate_weight,
        eps,
        emit_mxfp8,
        schedule,
        *(tp2_workspace or ()),
    )
