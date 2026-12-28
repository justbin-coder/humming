"""Ascend 950PR (28 Cube / 56 Vector / 128MB L2) heuristics for W4A8 MXFP GEMM.

Tuned empirically on Ascend950PR_9579 using cannbot-skills (`gemm_pipelined.md`,
`catlass-python-optimize`) and cannbot-knowledge (`scale_cache`, `SWAT`, `BK > SK`).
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
            "tn": 128,
            "tk": 128,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 8,
            "scale_k_mult": 16,
        },
    ),
    (
        17,
        32,
        {
            "tm": 32,
            "tn": 128,
            "tk": 128,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 8,
            "scale_k_mult": 16,
        },
    ),
    (
        33,
        128,
        {
            "tm": 64,
            "tn": 128,
            "tk": 128,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 8,
            "scale_k_mult": 16,
        },
    ),
    (
        129,
        512,
        {
            "tm": 128,
            "tn": 128,
            "tk": 128,
            "l0_tk": 128,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 4,
            "scale_k_mult": 16,
        },
    ),
    (
        513,
        10**9,
        {
            "tm": 256,
            "tn": 256,
            "tk": 128,
            "l0_tk": 64,
            "dual": 1,
            "credits": 2,
            "swizzle_m": 4,
            "scale_k_mult": 16,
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
    # - Decode small M with narrow N (e.g., N=1536): tn=64 gives 24 tiles vs 12 tiles.
    # - Prefill large M with narrow N (e.g., N=1536 < 2048): use tn=128, l0_tk=128.
    if shape_m <= 32 and shape_n <= 1792 and shape_n >= 64:
        selected["tn"] = 64
        selected["l0_tk"] = 128
    elif selected["tn"] == 256 and shape_n < 2048:
        selected["tn"] = 128
        selected["l0_tk"] = 128
    elif shape_n < selected["tn"] and shape_n >= 64:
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
