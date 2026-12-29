"""Offline weight & scale layout transform for Ascend 950 W4A8 MXFP CATLASS TLA.

Following Humming's native load-time weight-repacking paradigm (analogous to CUDA
Marlin/WGMMA/TMA weight transforms in `humming/transform/`) and `cannbot-knowledge`
`matmul_memory_and_layout.md` (`weightnz`):

- Input Humming weight: packed FP4 E2M1 in `int32` of shape `(N, K // 8)` OR
  `uint8`/`int8` of shape `(N, K // 2)` (low nibble first along K).
- Offline Ascend 950 `zN` fractal pre-pack (`pack_fp4_weight_to_zn`):
  Reshapes `(N, K // 2)` -> `(N, K // 32, 16)` -> `.transpose(0, 1).contiguous()`
  -> `(K // 32, N * 16)` (`int8`).
  - **Tile-size-independent**: works identically for `tn in {64, 128, 256}` and any
    `tk` multiple of 64.
  - **Hardware alignment proof**: in CATLASS `zN` layout for FP8 (`c0=32B, fractal=16x32B`),
    element `(n_idx, k1*32 + k0)` sits at byte offset `(k1 * tn + n_idx) * 32 + k0`.
    Storing packed FP4 as `(k1, n_idx, k0_byte)` at `(k1 * tn + n_idx) * 16 + k0_byte`
    means linear in-order FP4 -> FP8 widening (`convertFp4W4A8Aligned`) produces the
    EXACT `zN` fractal layout in UB with ZERO transpose, unlocking:
    1. `GM -> UB` (`aiv_mte2`): 2 wide contiguous 4KB bursts instead of 256 strided 32B rows;
    2. `FP4 -> FP8` (`aiv_vec`): hits `convertFp4W4A8Aligned` bitwise SIMD fast path;
    3. `UB(zN) -> L1(zN)` (`aiv_mte3`): single bulk `DataCopy` (8KB burst, stride=0)
       instead of `burstLen=1` (32B) strided transpose loop.
"""

from __future__ import annotations

from typing import Any

import torch

# Exact exponent bias offset canceling the 2^(-6) factor of ShiftW4ToW8
# (FP4 E2M1 bias=1 -> FP8 E4M3FN bias=7 => 2^(1-7) = 2^(-6)).
E8M0_SHIFT_W4_TO_W8_BIAS = 6


def shift_e8m0_weight_scale(
    weight_scale: torch.Tensor,
    delta: int = E8M0_SHIFT_W4_TO_W8_BIAS,
) -> torch.Tensor:
    """Add +6 to unsigned E8M0 exponents offline to cancel the exact 2^(-6) factor of ShiftW4ToW8."""
    u8 = weight_scale.view(torch.uint8)
    shifted = (u8.to(torch.int16) + delta).clamp_(0, 254).to(torch.uint8)
    return shifted.view(torch.int8).contiguous()


def pack_fp4_weight_to_zn(weight_nk2: torch.Tensor) -> torch.Tensor:
    """Pack contiguous `(N, K // 2)` uint8/int8 FP4 weight into tile-independent `(K // 32, N * 16)` zN int8."""
    w_i8 = weight_nk2.view(torch.int8) if weight_nk2.dtype != torch.int8 else weight_nk2
    if w_i8.ndim != 2:
        raise ValueError(f"Expected 2D `(N, K//2)` weight, got shape {tuple(w_i8.shape)}")
    n, half_k = w_i8.shape
    if half_k % 16 != 0:
        raise ValueError(f"K // 2 ({half_k}) must be divisible by 16 (K multiple of 32) for MXFP4 zN packing")
    k_c0 = half_k // 16
    return w_i8.contiguous().reshape(n, k_c0, 16).transpose(0, 1).contiguous().reshape(k_c0, n * 16)


def _normalize_fp4_weight_to_zn_int8(
    weight: torch.Tensor,
    shape_n: int,
    shape_k: int,
) -> torch.Tensor:
    """Convert Humming int32 `(N, K//8)` or uint8/int8 `(N, K//2)` FP4 weight to `(K//32, N*16)` zN int8."""
    expected_cols = shape_k // 2
    k_c0 = shape_k // 32

    # Already zN pre-packed (only unambiguous when shape_n != k_c0).
    if (
        shape_n != k_c0
        and weight.dtype in (torch.uint8, torch.int8)
        and weight.shape == (k_c0, shape_n * 16)
    ):
        return weight.contiguous().view(torch.int8)

    if weight.dtype == torch.int32:
        if weight.shape != (shape_n, shape_k // 8):
            raise ValueError(
                f"Expected int32-packed FP4 weight shape {(shape_n, shape_k // 8)}, got {tuple(weight.shape)}"
            )
        w_nk2 = weight.contiguous().view(torch.int8).reshape(shape_n, expected_cols)
        return pack_fp4_weight_to_zn(w_nk2)

    if weight.dtype in (torch.uint8, torch.int8):
        if weight.shape != (shape_n, expected_cols):
            raise ValueError(
                f"Expected byte-packed FP4 weight shape {(shape_n, expected_cols)}, got {tuple(weight.shape)}"
            )
        return pack_fp4_weight_to_zn(weight)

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
    """Transform Humming tensors into Ascend 950 CATLASS TLA W4A8 MXFP offline zN format."""
    out = tensors if allow_inplace else dict(tensors)
    shape_n = int(layer_config.shape_n)
    shape_k = int(layer_config.shape_k)
    group_size = int(layer_config.weight_scale_group_size or 32)
    if group_size != 32:
        raise ValueError(f"Ascend 950 W4A8 MXFP requires weight_scale_group_size=32, got {group_size}")

    out["weight"] = _normalize_fp4_weight_to_zn_int8(out["weight"], shape_n, shape_k)
    if "weight_scale" in out and out["weight_scale"] is not None:
        norm_scale = _normalize_e8m0_weight_scale(
            out["weight_scale"], shape_n, shape_k, group_size=group_size
        )
        out["weight_scale"] = shift_e8m0_weight_scale(norm_scale)
    if "bias" in out and out["bias"] is not None:
        bias = out["bias"]
        if bias.ndim == 2 and bias.shape[0] == 1:
            bias = bias.squeeze(0)
        out["bias"] = bias.to(torch.float32).contiguous()

    return out
