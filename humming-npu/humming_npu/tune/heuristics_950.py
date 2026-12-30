"""Ascend 950PR (28 Cube / 56 Vector / 128MB L2) heuristics for W4A8 MXFP GEMM.

Empirically tuned on Ascend950PR_9579 for the Rounds 6–12 kernel architecture:
- ShiftW4ToW8_Wide512 + offline E8M0 + 6 + 4-stage UB + monotonic 4-credit L1B.
- Single-wave Decode/Mid-M `tn` sizing (`tn=160` zero-pad on N=4096, `tn=256` on N=7168,
  `tn=64, tk=512` on N=1536) with `cross_preload=0` to avoid single-wave scalar overhead.
- W4A8 asymmetric-bandwidth `128x256` L0C Ping-Pong (`l0c_stages=2`) + N-group swizzle
  (`swizzle_dir=1`) + cross-tile preload + compact M-TailSplit on Prefill (`M >= 256`).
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
            "tn": 160,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 4,
            "ub_stages": 4,
            "swizzle_m": 1,
            "swizzle_dir": 0,
            "scale_k_mult": 16,
            "tail_split_m": 1,
            "l0c_stages": 1,
            "cross_preload": 0,
            "fixed_b_layout": 1,
        },
    ),
    (
        17,
        32,
        {
            "tm": 32,
            "tn": 160,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 4,
            "ub_stages": 4,
            "swizzle_m": 1,
            "swizzle_dir": 0,
            "scale_k_mult": 16,
            "tail_split_m": 1,
            "l0c_stages": 1,
            "cross_preload": 0,
            "fixed_b_layout": 1,
        },
    ),
    (
        33,
        128,
        {
            "tm": 64,
            "tn": 160,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 4,
            "ub_stages": 4,
            "swizzle_m": 1,
            "swizzle_dir": 0,
            "scale_k_mult": 16,
            "tail_split_m": 1,
            "l0c_stages": 1,
            "cross_preload": 0,
            "fixed_b_layout": 1,
        },
    ),
    (
        129,
        512,
        {
            "tm": 128,
            "tn": 256,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 4,
            "ub_stages": 4,
            "swizzle_m": 2,
            "swizzle_dir": 0,
            "scale_k_mult": 16,
            "tail_split_m": 1,
            "l0c_stages": 2,
            "cross_preload": 1,
            "fixed_b_layout": 1,
        },
    ),
    (
        513,
        10**9,
        {
            "tm": 128,
            "tn": 256,
            "tk": 256,
            "l0_tk": 128,
            "dual": 1,
            "credits": 4,
            "ub_stages": 4,
            "swizzle_m": 4,
            "swizzle_dir": 1,
            "scale_k_mult": 16,
            "tail_split_m": 2,
            "l0c_stages": 2,
            "cross_preload": 1,
            "fixed_b_layout": 1,
        },
    ),
]


def _pick_scale_k_mult(tm: int, tn: int, tk: int, shape_k: int, credits: int) -> int:
    """Coalesce K-scales into as few MTE2 bursts as possible while staying safely under 480KB L1."""
    k_tiles = max(1, (shape_k + tk - 1) // tk)
    sk = tk // 32
    base_l1 = 2 * tm * tk + credits * tk * tn
    budget = max(8192, 476 * 1024 - base_l1)
    scale_per_tile = 2 * (tm + tn) * sk
    max_mult = max(1, budget // max(scale_per_tile, 1))
    if k_tiles <= max_mult:
        return k_tiles
    # Pick largest divisor/chunk <= max_mult to minimize tail waste.
    best = min(max_mult, 32)
    for d in (32, 28, 24, 16, 14, 12, 8, 7, 4, 2, 1):
        if d <= max_mult and (k_tiles % d == 0 or d <= max_mult // 2):
            best = d
            break
    return max(1, min(best, k_tiles))


def select_w4a8_tiling_for_m(shape_m: int, shape_n: int, shape_k: int) -> dict[str, Any]:
    """Select an Ascend 950PR tiling configuration for the given runtime (M, N, K)."""
    cfg: dict[str, Any] = {
        "tm": 128,
        "tn": 256,
        "tk": 256,
        "l0_tk": 128,
        "dual": 1,
        "credits": 4,
        "ub_stages": 4,
        "swizzle_m": 4,
        "swizzle_dir": 0,
        "scale_k_mult": 16,
        "tail_split_m": 1,
        "l0c_stages": 1,
        "cross_preload": 0,
        "fixed_b_layout": 1,
    }

    if shape_m <= 128:
        # Decode & small-batch single-wave regime (28 AIC cores): zero cross_preload overhead.
        if shape_m <= 16:
            tm = 16
        elif shape_m <= 32:
            tm = 32
        elif shape_m <= 64:
            tm = 64
        else:
            tm = 128

        if shape_n >= 6144:
            # e.g. N=7168 -> 28 blocks = exact 1 wave on 28 AIC cores.
            tn = 256
            tk = 128 if shape_m <= 32 else 256
            l0_tk = 128
        elif 3584 <= shape_n <= 4480:
            # e.g. N=4096 -> ceil(4096/160)=26 blocks = single wave, zero-pad fixed_b_layout.
            tn = 160
            tk = 256
            l0_tk = 128
        elif 1280 <= shape_n <= 2048:
            # e.g. N=1536 -> 24 blocks = single wave, wide tk=512 when K>=4096.
            tn = 64
            tk = 512 if (shape_k >= 4096 and shape_k % 512 == 0) else 256
            l0_tk = 256 if tk >= 256 and 2 * tm * 256 <= 65536 and 2 * 256 * tn <= 65536 else 128
        elif shape_n < 1280:
            # Small/unaligned N (e.g., 256, 1000): tn=64 maximizes occupancy & cuts padding.
            tn = 64
            tk = 256 if shape_k >= 256 else 128
            l0_tk = 128
        else:
            # Intermediate N in (2048, 3584) or (4480, 6144): target <=28 blocks.
            tn = 128 if shape_n <= 3584 else 256
            tk = 256
            l0_tk = 128

        cfg.update(
            tm=tm,
            tn=tn,
            tk=tk,
            l0_tk=l0_tk,
            swizzle_m=1,
            swizzle_dir=0,
            tail_split_m=1,
            l0c_stages=1,
            cross_preload=0,
        )
    elif shape_m <= 512:
        # Mid-Prefill (M=256, 512).
        if shape_m <= 256 and 3584 <= shape_n <= 4480:
            # 256x4096: 256x160 = 26 single-wave blocks (0.977x of AOT!).
            cfg.update(
                tm=256,
                tn=160,
                tk=256,
                l0_tk=128,
                swizzle_m=1,
                swizzle_dir=0,
                tail_split_m=1,
                l0c_stages=1,
                cross_preload=0,
            )
        elif shape_n >= 6144:
            # 256x7168: 128x256 L0C Ping-Pong = 56 blocks (2 exact waves, 0.982x of AOT!).
            cfg.update(
                tm=128,
                tn=256,
                tk=256,
                l0_tk=128,
                swizzle_m=2 if shape_m <= 256 else 4,
                swizzle_dir=1 if shape_m > 256 else 0,
                tail_split_m=1,
                l0c_stages=2,
                cross_preload=1,
            )
        elif 1280 <= shape_n <= 2048:
            # 256x1536: 128x128 L0C Ping-Pong = 24 blocks (0.872x of AOT).
            cfg.update(
                tm=128,
                tn=128,
                tk=256,
                l0_tk=128,
                swizzle_m=2,
                swizzle_dir=0,
                tail_split_m=1,
                l0c_stages=2,
                cross_preload=1,
            )
        elif shape_n < 1280:
            cfg.update(
                tm=128,
                tn=64,
                tk=256 if shape_k >= 256 else 128,
                l0_tk=128,
                swizzle_m=2,
                swizzle_dir=0,
                tail_split_m=1,
                l0c_stages=2,
                cross_preload=1,
            )
        else:
            cfg.update(
                tm=128,
                tn=256,
                tk=256,
                l0_tk=128,
                swizzle_m=4,
                swizzle_dir=1,
                tail_split_m=2,
                l0c_stages=2,
                cross_preload=1,
            )
    else:
        # Large-Prefill (M >= 513, e.g., 1024, 2048, 4096):
        # W4A8 asymmetric-bandwidth 128x256 L0C Ping-Pong + N-group swizzle!
        if shape_n >= 6144:
            cfg.update(
                tm=128,
                tn=256,
                tk=256,
                l0_tk=128,
                swizzle_m=4,
                swizzle_dir=1,
                tail_split_m=1,
                l0c_stages=2,
                cross_preload=1,
            )
        elif shape_n >= 2048:
            cfg.update(
                tm=128,
                tn=256,
                tk=256,
                l0_tk=128,
                swizzle_m=4,
                swizzle_dir=1,
                tail_split_m=2,
                l0c_stages=2,
                cross_preload=1,
            )
        elif shape_n >= 1280:
            # Narrow N (e.g., 1536): 256x128 PP for M>=2048 (0.962x), 128x256 PP for M=1024 (0.880x).
            if shape_m >= 2048:
                cfg.update(
                    tm=256,
                    tn=128,
                    tk=256,
                    l0_tk=128,
                    swizzle_m=8,
                    swizzle_dir=0,
                    tail_split_m=1,
                    l0c_stages=2,
                    cross_preload=1,
                )
            else:
                cfg.update(
                    tm=128,
                    tn=256,
                    tk=256,
                    l0_tk=128,
                    swizzle_m=8,
                    swizzle_dir=0,
                    tail_split_m=1,
                    l0c_stages=2,
                    cross_preload=1,
                )
        else:
            cfg.update(
                tm=128,
                tn=64,
                tk=256 if shape_k >= 256 else 128,
                l0_tk=128,
                swizzle_m=4,
                swizzle_dir=0,
                tail_split_m=1,
                l0c_stages=2,
                cross_preload=1,
            )

    # Ensure tk fits K cleanly when K is small (e.g. K=256 in unit tests).
    if shape_k < cfg["tk"]:
        cfg["tk"] = 128
        cfg["l0_tk"] = min(cfg["l0_tk"], 128)
    if 2 * cfg["tm"] * cfg["l0_tk"] > 65536 or 2 * cfg["l0_tk"] * cfg["tn"] > 65536:
        cfg["l0_tk"] = 64
    if 2 * cfg["tm"] * cfg["tn"] * 4 > 256 * 1024:
        cfg["l0c_stages"] = 1

    # Fit L1 safely (adjust credits/scale_k_mult).
    while cfg["credits"] > 2 and (2 * cfg["tm"] * cfg["tk"] + cfg["credits"] * cfg["tk"] * cfg["tn"] > 440 * 1024):
        cfg["credits"] -= 1
    cfg["scale_k_mult"] = _pick_scale_k_mult(cfg["tm"], cfg["tn"], cfg["tk"], shape_k, cfg["credits"])

    # Fit UB safely per AIV subblock.
    kn = cfg["tk"] // (2 if cfg["dual"] else 1)
    while cfg["ub_stages"] > 2 and cfg["ub_stages"] * (cfg["tn"] * kn * 3 // 2) > 224 * 1024:
        cfg["ub_stages"] -= 1

    return cfg


def _pick_w4a4_scale_k_mult(tm: int, tn: int, tk: int, shape_k: int) -> int:
    """Coalesce K-scales for pure-Cube W4A4 while staying safely under 480KB L1."""
    k_tiles = max(1, (shape_k + tk - 1) // tk)
    sk = tk // 32
    base_l1 = 2 * (tm * tk // 2 + tk * tn // 2)
    budget = max(8192, 480 * 1024 - base_l1)
    scale_per_tile = 2 * (tm + tn) * sk
    max_mult = max(1, budget // max(scale_per_tile, 1))
    if k_tiles <= max_mult:
        return k_tiles
    best = min(max_mult, 16)
    for d in (16, 14, 12, 8, 7, 4, 2, 1):
        if d <= max_mult and (k_tiles % d == 0 or d <= max_mult // 2):
            best = d
            break
    return max(1, min(best, k_tiles))


def select_w4a4_tiling_for_m(
    shape_m: int,
    shape_n: int,
    shape_k: int,
    *,
    has_bias: bool = False,
) -> dict[str, Any]:
    """Select an empirically tuned Ascend 950PR pure-Cube W4A4 MXFP4 tiling for `(M, N, K)`."""
    cfg: dict[str, Any] = {
        "tm": 256,
        "tn": 256,
        "tk": 512,
        "l0_tk": 256,
        "swizzle_m": 8,
        "swizzle_dir": 0,
        "scale_k_mult": 8,
        "tail_split_m": 1,
        "l0c_stages": 1,
        "cross_preload": 1,
        "use_fix_flag": 0,
        "kernel_mode": "standard",
    }

    if shape_m <= 128:
        # Single-wave Decode / small-M regime (1.55x-3.27x vs CANN 9.2.1 AOT).
        if shape_m <= 16:
            tm = 16
        elif shape_m <= 32:
            tm = 32
        elif shape_m <= 64:
            tm = 64
        else:
            tm = 128

        if shape_n >= 6144:
            # N=7168 -> 28 blocks = exact 1 wave on 28 AIC cores.
            tn = 256
            tk = 512
        elif 3584 <= shape_n <= 4480:
            # N=4096 -> ceil(4096/160)=26 blocks = single wave, zero-pad nZ!
            tn = 160
            tk = 512
        elif 1280 <= shape_n <= 2048:
            # N=1536 -> 24 blocks = single wave, wide tk=1024 when K>=4096.
            tn = 64
            tk = 1024 if (shape_k >= 4096 and shape_k % 1024 == 0) else 512
        elif shape_n < 1280:
            tn = 64
            tk = 512 if shape_k >= 512 else 256
        else:
            tn = 128 if shape_n <= 3584 else 256
            tk = 512

        cfg.update(
            tm=tm,
            tn=tn,
            tk=tk,
            l0_tk=256,
            swizzle_m=1,
            swizzle_dir=0,
            tail_split_m=1,
            l0c_stages=1,
            cross_preload=0,
            use_fix_flag=0,
            kernel_mode="standard",
        )
    elif shape_m <= 512:
        # Mid-Prefill (M=256, 512): beats AOT on N=4096 (1.01x) & N=7168 (1.27x).
        if shape_m <= 256 and 3584 <= shape_n <= 4480:
            cfg.update(tm=256, tn=160, tk=512, l0_tk=256, swizzle_m=1, swizzle_dir=0, tail_split_m=1, cross_preload=0)
        elif shape_m <= 256 and shape_n >= 6144:
            cfg.update(tm=256, tn=256, tk=512, l0_tk=256, swizzle_m=1, swizzle_dir=0, tail_split_m=1, cross_preload=0)
        elif shape_m <= 256 and 1280 <= shape_n <= 2048:
            cfg.update(tm=128, tn=128, tk=512, l0_tk=256, swizzle_m=2, swizzle_dir=0, tail_split_m=1, cross_preload=0)
        elif shape_n < 1280:
            cfg.update(tm=128, tn=64, tk=512 if shape_k >= 512 else 256, l0_tk=256, swizzle_m=2, swizzle_dir=0, tail_split_m=1, cross_preload=1)
        else:
            cfg.update(tm=256, tn=256, tk=512, l0_tk=256, swizzle_m=4, swizzle_dir=0, tail_split_m=2, cross_preload=1)
    else:
        # Large-Prefill (M >= 513):
        # Use Balanced On-The-Fly AL1-Full-Load (`128x256` L0C PP) when K<=4096, N>=4096, no bias
        # (beats 256x256 on 4096x7168 [0.975x], 4096^3 [0.948x], 1024x7168 [0.963x]),
        # and Pure Bidirectional unit_flag=3 (`256x256`, ts=2/4) on K>4096 or narrow-N!
        can_al1_bal = (
            (not has_bias)
            and (shape_m >= 1024)
            and (shape_m % 128 == 0)
            and (shape_n >= 4096)
            and (shape_n % 256 == 0)
            and (shape_k >= 512)
            and (shape_k <= 4096)
            and (shape_k % 512 == 0)
            and (
                128 * shape_k // 2
                + 128 * (shape_k // 32)
                + 2 * (512 * 256 // 2)
                + 2 * ((shape_k // 32) * 256)
                <= 488 * 1024
            )
        )
        if can_al1_bal and not (shape_m == 1024 and shape_n == 4096):
            cfg.update(
                tm=128,
                tn=256,
                tk=512,
                l0_tk=256,
                swizzle_m=1,
                swizzle_dir=0,
                tail_split_m=1,
                l0c_stages=2,
                cross_preload=1,
                use_fix_flag=1,
                kernel_mode="al1_bal",
            )
        elif shape_n >= 6144:
            cfg.update(
                tm=256,
                tn=256,
                tk=512,
                l0_tk=256,
                swizzle_m=4,
                swizzle_dir=1,
                tail_split_m=1,
                l0c_stages=1,
                cross_preload=1,
                use_fix_flag=0,
            )
        elif shape_n >= 2048:
            cfg.update(
                tm=256,
                tn=256,
                tk=512,
                l0_tk=256,
                swizzle_m=8 if shape_m >= 2048 else 4,
                swizzle_dir=0,
                tail_split_m=4 if shape_m >= 2048 else 2,
                l0c_stages=1,
                cross_preload=1,
                use_fix_flag=0,
            )
        elif shape_n >= 1280:
            cfg.update(
                tm=256,
                tn=256,
                tk=512,
                l0_tk=256,
                swizzle_m=8 if shape_m >= 2048 else 4,
                swizzle_dir=0,
                tail_split_m=2 if shape_m >= 2048 else 1,
                l0c_stages=1,
                cross_preload=1,
                use_fix_flag=0,
            )
        else:
            cfg.update(
                tm=128,
                tn=64,
                tk=512 if shape_k >= 512 else 256,
                l0_tk=256,
                swizzle_m=4,
                swizzle_dir=0,
                tail_split_m=1,
                l0c_stages=1,
                cross_preload=1,
                use_fix_flag=0,
            )

    if cfg["kernel_mode"] == "standard":
        if shape_k < cfg["tk"]:
            cfg["tk"] = 256 if shape_k >= 256 else 128
        if cfg["l0_tk"] > cfg["tk"]:
            cfg["l0_tk"] = cfg["tk"]
        # L0A/L0B = 64KB each; double-buffered FP4 bytes = 2 * (tm * l0_tk / 2) = tm * l0_tk <= 65536.
        while cfg["l0_tk"] > 64 and (cfg["tm"] * cfg["l0_tk"] > 65536 or cfg["l0_tk"] * cfg["tn"] > 65536):
            cfg["l0_tk"] //= 2
        if 2 * cfg["tm"] * cfg["tn"] * 4 > 256 * 1024:
            cfg["l0c_stages"] = 1
        cfg["scale_k_mult"] = _pick_w4a4_scale_k_mult(cfg["tm"], cfg["tn"], cfg["tk"], shape_k)

    return cfg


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
    a_dtype_str = str(getattr(layer_config, "a_dtype", "")).lower()
    is_w4a4 = "float4" in a_dtype_str
    has_bias = bool(getattr(layer_config, "has_bias", False))

    def _select(m_val: int) -> dict[str, Any]:
        if is_w4a4:
            return select_w4a4_tiling_for_m(m_val, shape_n, shape_k, has_bias=has_bias)
        return select_w4a8_tiling_for_m(m_val, shape_n, shape_k)

    if isinstance(shape_m, int):
        cfg = _select(shape_m)
        cfg["block_num"] = cube_core_num
        cfg["gemm_type"] = gemm_type_str
        return cfg

    intervals: list[list[Any]] = []
    for m_min, m_max, _ in DEFAULT_W4A8_BUCKETS:
        cfg = _select(m_min)
        cfg["block_num"] = cube_core_num
        cfg["gemm_type"] = gemm_type_str
        intervals.append([m_min, m_max, cfg])
    return intervals
