"""Offline weight & scale layout transform for Ascend 950 W4A4 MXFP4 CATLASS TLA.

Following Humming's native load-time weight-repacking paradigm (`humming/transform/`) and
CATLASS 2.3.0's native `REGISTER_GM_TO_L1(nZ, nZ, float4_e2m1x2_t)` hardware DMA path:

- Input Humming weight: packed FP4 E2M1 in `int32` of shape `(N, K // 8)` OR
  `uint8`/`int8` of shape `(N, K // 2)` (low nibble first along K).
- Offline Ascend 950 `nZ` fractal pre-pack (`pack_fp4_weight_to_nz`):
  For a `(K, N)` column-major FP4 matrix stored as `(N, K // 2)` bytes (16 rows × 32B = 64 FP4
  elements per fractal block, matching `host_nd2nz(w_nk2, "zN")` for `float4_e2m1x2`):
    `(N, K // 2)` -> pad N to 16, K//2 to 32 -> `(N1, 16, K1, 32)` -> `permute(2, 0, 1, 3)`
    -> contiguous flat byte buffer (stored as `(K1 * N1, 512)` or flat 1D `int8`).
  - **Tile-size-independent**: works identically for any `(tm, tn, tk)` including non-aligned
    single-wave `tn=160` on `N=4096` (`4096 % 160 = 96`) with ZERO runtime weight padding!
  - **Unlocks hardware path unavailable to CANN 9.2.1 AOT**: CANN 9.2.1 `npu_format_cast`
    rejects FP4 `FRACTAL_NZ` (`aclnnNpuFormatCast not support recovery format`), forcing CANN
    AOT onto ND layout, whereas our TLA kernel consumes offline `nZ` directly via
    `GM(nZ) -> L1(nZ)` bulk DMA (~13% faster on Decode).
- Unlike W4A8 MXFP (which shifts E8M0 weight scale by `+6` for `ShiftW4ToW8`), W4A4 MXFP4
  consumes FP4 weights natively on Cube (`mmad_mx`), so E8M0 scales stay **unshifted** (`delta=0`).
"""

from __future__ import annotations

from typing import Any

import torch


def pack_fp4_weight_to_nz(weight_nk2: torch.Tensor) -> torch.Tensor:
    """Pack `(N, K // 2)` uint8/int8 FP4 weight into Ascend 950 `nZ` fractal format (`int8`).

    Bit-exact with CATLASS `host_nd2nz(weight_nk2, "zN")` for `(K, N)` column-major
    `Float4E2M1` (`tla.arch.nZ` with `origin_shape=(K, N)`).
    """
    w_i8 = weight_nk2.view(torch.int8) if weight_nk2.dtype != torch.int8 else weight_nk2
    if w_i8.ndim != 2:
        raise ValueError(f"Expected 2D `(N, K//2)` FP4 weight, got shape {tuple(w_i8.shape)}")
    n, half_k = w_i8.shape
    pad_n = (16 - (n % 16)) % 16
    pad_hk = (32 - (half_k % 32)) % 32
    if pad_n > 0 or pad_hk > 0:
        w_i8 = torch.nn.functional.pad(w_i8.contiguous(), (0, pad_hk, 0, pad_n), value=0)
    else:
        w_i8 = w_i8.contiguous()
    n_pad, hk_pad = w_i8.shape
    n1 = n_pad // 16
    k1 = hk_pad // 32
    # Store as 2D (k1, n1 * 512) int8 so N-tail / K-tail padding & shape inspection are trivial,
    # while flat contiguous storage matches `host_nd2nz(w_nk2, "zN")` byte-for-byte.
    return w_i8.reshape(n1, 16, k1, 32).permute(2, 0, 1, 3).contiguous().reshape(k1, n1 * 512)


def _normalize_fp4_weight_to_nz_int8(
    weight: torch.Tensor,
    shape_n: int,
    shape_k: int,
) -> torch.Tensor:
    """Convert Humming int32 `(N, K//8)` or uint8/int8 `(N, K//2)` FP4 weight into `nZ` int8."""
    expected_cols = shape_k // 2
    n_pad = ((shape_n + 15) // 16) * 16
    hk_pad = ((expected_cols + 31) // 32) * 32
    k1 = hk_pad // 32
    n1 = n_pad // 16

    # Already nZ pre-packed (2D `(k1, n1 * 512)` or flat 1D `(k1 * n1 * 512,)`).
    if weight.dtype in (torch.uint8, torch.int8):
        if weight.ndim == 2 and shape_n != k1 and weight.shape == (k1, n1 * 512):
            return weight.contiguous().view(torch.int8)
        if weight.ndim == 1 and weight.numel() == k1 * n1 * 512:
            return weight.contiguous().view(torch.int8).reshape(k1, n1 * 512)

    if weight.dtype == torch.int32:
        if weight.shape != (shape_n, shape_k // 8):
            raise ValueError(
                f"Expected int32-packed FP4 weight shape {(shape_n, shape_k // 8)}, got {tuple(weight.shape)}"
            )
        w_nk2 = weight.contiguous().view(torch.int8).reshape(shape_n, expected_cols)
        return pack_fp4_weight_to_nz(w_nk2)

    if weight.dtype in (torch.uint8, torch.int8):
        if weight.shape != (shape_n, expected_cols):
            raise ValueError(
                f"Expected byte-packed FP4 weight shape {(shape_n, expected_cols)}, got {tuple(weight.shape)}"
            )
        return pack_fp4_weight_to_nz(weight)

    raise ValueError(f"Unsupported MXFP4 weight dtype {weight.dtype}; expected int32, uint8, or int8")


def _normalize_e8m0_weight_scale_unshifted(
    weight_scale: torch.Tensor,
    shape_n: int,
    shape_k: int,
    group_size: int = 32,
) -> torch.Tensor:
    """Normalize unshifted E8M0 weight scale to contiguous `(N, K_groups)` int8."""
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


def transform_w4a4_mxfp4_tensors(
    layer_config: Any,
    tensors: dict[str, torch.Tensor],
    *,
    already_padded: bool = False,
    allow_inplace: bool = False,
) -> dict[str, torch.Tensor]:
    """Transform Humming tensors into Ascend 950 CATLASS TLA W4A4 MXFP4 offline `nZ` format."""
    out = tensors if allow_inplace else dict(tensors)
    shape_n = int(layer_config.shape_n)
    shape_k = int(layer_config.shape_k)
    group_size = int(layer_config.weight_scale_group_size or 32)
    if group_size != 32:
        raise ValueError(f"Ascend 950 W4A4 MXFP4 requires weight_scale_group_size=32, got {group_size}")

    out["weight"] = _normalize_fp4_weight_to_nz_int8(out["weight"], shape_n, shape_k)
    if "weight_scale" in out and out["weight_scale"] is not None:
        out["weight_scale"] = _normalize_e8m0_weight_scale_unshifted(
            out["weight_scale"], shape_n, shape_k, group_size=group_size
        )
    if "bias" in out and out["bias"] is not None:
        bias = out["bias"]
        if bias.ndim == 2 and bias.shape[0] == 1:
            bias = bias.squeeze(0)
        out["bias"] = bias.to(torch.float32).contiguous()

    return out
