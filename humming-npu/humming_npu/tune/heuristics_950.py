"""Ascend 950PR (28 Cube / 56 Vector / 128MB L2) heuristics for W4A8 MXFP GEMM.

Tuned empirically on Ascend950PR_9579 for the refactored offline-zN +
`copy_ub_zN_to_l1_zN` + `convertFp4W4A8Aligned` kernel (Rounds 4–5).
"""

from __future__ import annotations

from typing import Any

# Default M-bucketed tiling presets for Ascend 950PR W4A8 MXFP CATLASS TLA kernels.
DEFAULT_W4A8_BUCKETS: list[tuple[int, int, dict[str, Any]]] = [
    (
        1,
        16,
        {
            "tm": 16,
            "tn": 64,
            "tk": 256,
            "l0_tk": 256,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 1,
            "scale_k_mult": 8,
        },
    ),
    (
        17,
        32,
        {
            "tm": 32,
            "tn": 128,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 1,
            "scale_k_mult": 8,
        },
    ),
    (
        33,
        128,
        {
            "tm": 64,
            "tn": 128,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 4,
            "scale_k_mult": 8,
        },
    ),
    (
        129,
        512,
        {
            "tm": 256,
            "tn": 128,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 4,
            "scale_k_mult": 8,
        },
    ),
    (
        513,
        10**9,
        {
            "tm": 256,
            "tn": 128,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 8,
            "scale_k_mult": 8,
        },
    ),
]


def select_w4a8_tiling_for_m(shape_m: int, shape_n: int, shape_k: int) -> dict[str, Any]:
    """Select an Ascend 950PR tiling configuration for the given runtime (M, N, K)."""
    selected: dict[str, Any] | None = None
    for m_min, m_max, cfg in DEFAULT_W4A8_BUCKETS:
        if m_min <= shape_m <= m_max:
            selected = dict(cfg)
            break
    if selected is None:
        selected = dict(DEFAULT_W4A8_BUCKETS[-1][2])

    # Wave-balance N-aware adjustments on 28 Cube cores:
    # - Decode M<=16 with wide N (e.g., N=7168): tn=128 gives 56 blocks = exact 2 waves on 28 cores.
    # - Decode M in 17..32 with narrow N (e.g., N=1536): tn=64 gives 24 blocks vs 12 blocks.
    # - Small/unaligned N (< 1536, e.g., N=1000): tn=64 reduces N-padding waste and boosts occupancy.
    if shape_m <= 16 and shape_n >= 6144:
        selected["tn"] = 128
        selected["l0_tk"] = 128
    elif 17 <= shape_m <= 32 and shape_n <= 1792 and shape_n >= 64:
        selected["tn"] = 64
        selected["l0_tk"] = 256
    elif shape_n < 1536 and shape_n >= 64 and selected["tn"] > 64:
        selected["tn"] = 64
        selected["l0_tk"] = 128

    return selected


def get_ascend950_heuristics_config(
    layer_config: Any,
    *,
    shape_m: int | None = None,
    gemm_type: Any = "dense",
    cube_core_num: int = 28,
) -> dict[str, Any] | list[list[Any]]:
    """Return Humming-compatible heuristics config (single dict if shape_m given, else M-intervals)."""
    shape_n = int(layer_config.shape_n)
    shape_k = int(layer_config.shape_k)
    gemm_type_str = gemm_type.value if hasattr(gemm_type, "value") else str(gemm_type or "dense")

    if isinstance(shape_m, int):
        cfg = select_w4a8_tiling_for_m(shape_m, shape_n, shape_k)
        cfg["block_num"] = cube_core_num
        cfg["gemm_type"] = gemm_type_str
        return cfg

    intervals: list[list[Any]] = []
    for m_min, m_max, _ in DEFAULT_W4A8_BUCKETS:
        cfg = select_w4a8_tiling_for_m(m_min, shape_n, shape_k)
        cfg["block_num"] = cube_core_num
        cfg["gemm_type"] = gemm_type_str
        intervals.append([m_min, m_max, cfg])
    return intervals
