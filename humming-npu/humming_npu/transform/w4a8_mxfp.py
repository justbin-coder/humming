"""Offline weight & scale layout transform for Ascend 950 W4A8 MXFP CATLASS TLA.

Layout comparison vs vllm-ascend / CANN AOT (`npu_quant_matmul`):
- Humming input weight: packed FP4 E2M1 in `int32` of shape `(N, K // 8)` OR `uint8`/`int8` of
  shape `(N, K // 2)` (low nibble first along K).
- CATLASS TLA `w4a8_mx_matmul`: consumes plain contiguous RowMajor `int8` of shape `(N, K // 2)`
  directly (Vector cores widen FP4 -> FP8 on-chip in UB), and plain column-major E8M0 scale of
  shape `(K // 32, N)` (which is a zero-copy `.transpose(0, 1)` view of contiguous `(N, K // 32)`).
- CANN AOT `npu_quant_matmul` (vllm-ascend): requires `npu_format_cast(weight, FRACTAL_NZ)` +
  transpose, and scale reshaped to `(K // 64, N, 2)`.
- Therefore CATLASS TLA needs ZERO offline `FRACTAL_NZ` format cast (near-zero transform time),
  and uses plain packed bytes + transposed scale view.
"""

from __future__ import annotations

from typing import Any

import torch


def _normalize_fp4_weight_to_int8(
    weight: torch.Tensor,
    shape_n: int,
    shape_k: int,
) -> torch.Tensor:
    """Convert Humming int32-packed `(N, K//8)` or uint8/int8 `(N, K//2)` FP4 weight to `(N, K//2)` int8."""
    expected_cols = shape_k // 2
    if weight.dtype == torch.int32:
        if weight.shape != (shape_n, shape_k // 8):
            raise ValueError(
                f"Expected int32-packed FP4 weight shape {(shape_n, shape_k // 8)}, got {tuple(weight.shape)}"
            )
        weight_bytes = weight.contiguous().view(torch.int8).reshape(shape_n, expected_cols)
        return weight_bytes.contiguous()

    if weight.dtype in (torch.uint8, torch.int8):
        if weight.shape != (shape_n, expected_cols):
            raise ValueError(
                f"Expected byte-packed FP4 weight shape {(shape_n, expected_cols)}, got {tuple(weight.shape)}"
            )
        return weight.contiguous().view(torch.int8)

    raise ValueError(f"Unsupported MXFP4 weight dtype {weight.dtype}; expected int32, uint8, or int8")


def _normalize_e8m0_weight_scale(
    weight_scale: torch.Tensor,
    shape_n: int,
    shape_k: int,
    group_size: int = 32,
) -> torch.Tensor:
    """Normalize E8M0 weight scale to contiguous `(N, K_groups)` int8 (transposed at launch to `(K_groups, N)`)."""
    k_groups = shape_k // group_size
    scale_i8 = weight_scale.view(torch.int8) if weight_scale.dtype != torch.int8 else weight_scale

    if scale_i8.ndim == 2 and scale_i8.shape == (shape_n, k_groups):
        return scale_i8.contiguous()
    if scale_i8.ndim == 2 and scale_i8.shape == (k_groups, shape_n):
        return scale_i8.transpose(0, 1).contiguous()
    if scale_i8.ndim == 3 and scale_i8.shape == (k_groups // 2, shape_n, 2):
        # Accept vllm-ascend `(K//64, N, 2)` scale layout too.
        return scale_i8.transpose(0, 1).contiguous().reshape(shape_n, k_groups)

    raise ValueError(
        f"Unexpected E8M0 weight_scale shape {tuple(weight_scale.shape)} for (N={shape_n}, K={shape_k}, gs={group_size})"
    )


def transform_w4a8_mxfp_tensors(
    layer_config: Any,
    tensors: dict[str, torch.Tensor],
    *,
    already_padded: bool = False,
    allow_inplace: bool = False,
) -> dict[str, torch.Tensor]:
    """Transform Humming tensors into Ascend 950 CATLASS TLA W4A8 MXFP format."""
    out = tensors if allow_inplace else dict(tensors)
    shape_n = int(layer_config.shape_n)
    shape_k = int(layer_config.shape_k)
    group_size = int(layer_config.weight_scale_group_size or 32)
    if group_size != 32:
        raise ValueError(f"Ascend 950 W4A8 MXFP requires weight_scale_group_size=32, got {group_size}")

    out["weight"] = _normalize_fp4_weight_to_int8(out["weight"], shape_n, shape_k)
    if "weight_scale" in out and out["weight_scale"] is not None:
        out["weight_scale"] = _normalize_e8m0_weight_scale(
            out["weight_scale"], shape_n, shape_k, group_size=group_size
        )
    if "bias" in out and out["bias"] is not None:
        bias = out["bias"]
        if bias.ndim == 2 and bias.shape[0] == 1:
            bias = bias.squeeze(0)
        out["bias"] = bias.to(torch.float32).contiguous()

    return out
