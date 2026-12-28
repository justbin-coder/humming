"""Top-level CATLASS TLA kernel definitions for Ascend 950 W4A8 MXFP GEMM.

Note: CATLASS TLA's AST rewriter requires `@tla.kernel` functions and `import catlass.tla as tla`
to be defined at module top level (not nested inside closures).

Pipeline (Ascend 950PR, 28 AIC / 56 AIV, 512KB L1 / 64KB L0A / 64KB L0B / 256KB L0C / 248KB UB):
- Vector side: 2-stage UB double buffer (ub_b4/ub_b8) so GM->UB (MTE2), FP4->FP8 widening
  (VECTOR `tla.experimental.mx_to`) and UB->L1B (MTE3) overlap across kk on each AIV sub-block.
- Cube side:
  - 2-stage L1A + 2-stage L1B (cross-core `credits`) + 2-stage L0A/L0B double buffering.
  - `scale_cache` (from cannbot-knowledge `matmul_memory_and_layout.md` & C++ `L1_SCALE_FACTOR_K`):
    coalesces `scale_k_mult` consecutive K-tiles of E8M0 SA & SB into a single wide L1 DMA
    (64B/row at `scale_k_mult=16`), eliminating strided 4B-wide scale DMA amplification.
  - Optional `BK > SK` L0 K-subtiling (`l0_tk = 64` for `tk = 128`), enabling `256x256x128`
    within Ascend 950's 64KB L0A/L0B and 256KB L0C budgets (`gemm_optimization_ladder.md` L3).
- Block mapping: zero-waste SWAT serpentine group-M rasterization (`swizzle_m`), identical on
  Vector and Cube so cross-core flag counts stay 1:1 matched while maximizing 128MB L2 reuse.
"""

from __future__ import annotations

from dataclasses import dataclass

import catlass.tla as tla

MX_SCALE_GROUP_NUM = 32


@dataclass(frozen=True)
class W4A8Tiling:
    tm: tla.Constexpr[int] = 128
    tn: tla.Constexpr[int] = 128
    tk: tla.Constexpr[int] = 128
    l0_tk: tla.Constexpr[int] = 128
    credits: tla.Constexpr[int] = 2
    dual: tla.Constexpr[int] = 1
    swizzle_m: tla.Constexpr[int] = 8
    scale_k_mult: tla.Constexpr[int] = 16


@tla.kernel
def w4a8_mx_matmul_kernel(
    gm_a: tla.Tensor,
    gm_b4: tla.Tensor,
    gm_b4_shape: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[W4A8Tiling],
) -> None:
    tm = _tiling.tm
    tn = _tiling.tn
    tk = _tiling.tk
    l0_tk = _tiling.l0_tk
    credits = _tiling.credits
    dual = _tiling.dual
    swizzle_m = _tiling.swizzle_m
    scale_k_mult = _tiling.scale_k_mult

    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    sk_cache = sk * scale_k_mult

    m = gm_a.origin_shape[0]
    n = gm_b4_shape.origin_shape[1]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n
    k_tiles = (gm_a.origin_shape[1] + tk - 1) // tk
    sc_groups = (k_tiles + scale_k_mult - 1) // scale_k_mult
    c0 = 0
    c1 = 1

    ks = 2 if dual else 1
    kb = tk // 2 // ks
    kn = tk // ks
    ub_b4_stride = tn * kb
    ub_b8_stride = tn * kn
    l1a_stride = tm * tk
    l1sa_stride = tm * sk_cache
    l1sb_stride = sk_cache * tn
    l1b_stride = tk * tn
    l0a_stride = tm * l0_tk
    l0b_stride = l0_tk * tn

    ub_b4 = tla.allocate(2 * ub_b4_stride, tla.Int8, tla.AddressSpace.ub, 256)
    ub_b8 = tla.allocate(2 * ub_b8_stride, tla.Int8, tla.AddressSpace.ub, 256)
    ub_scale_in = tla.allocate(tn * kn // 32, tla.Int8, tla.AddressSpace.ub, 256)

    l1a = tla.allocate(2 * l1a_stride, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(credits * l1b_stride, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(2 * l1sa_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(2 * l0a_stride, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_stride, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    # Cube-side buffer mutexes.
    m_l1a0 = tla.mutex("l1a0", id=0)
    m_l1a1 = tla.mutex("l1a1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_l0c = tla.mutex("l0c", id=4)
    m_l1sc0 = tla.mutex("l1sc0", id=5)
    m_l1sc1 = tla.mutex("l1sc1", id=6)

    # Vector-side per-stage UB mutexes.
    m_ub4_0 = tla.mutex("ub4_0", id=8)
    m_ub4_1 = tla.mutex("ub4_1", id=9)
    m_ub8_0 = tla.mutex("ub8_0", id=10)
    m_ub8_1 = tla.mutex("ub8_1", id=11)
    m_ub4_0b = tla.mutex("ub4_0b", id=12)
    m_ub4_1b = tla.mutex("ub4_1b", id=13)
    m_ub8_0b = tla.mutex("ub8_0b", id=14)
    m_ub8_1b = tla.mutex("ub8_1b", id=15)

    l1b_full = tla.cross_flag("l1b_full", mode=4)
    l1b_free = tla.cross_flag("l1b_free", mode=4)

    with tla.vector():
        scale_flat = tla.make_tensor(
            ub_scale_in, tla.make_layout(tla.make_shape(tn * kn // 32), tla.make_stride(1))
        )
        with tla.vec.func(mode="simd"):
            scale_flat.store(tla.full(127, dtype=tla.Int8))
        if tla.arch.sub_block_idx() == 0:
            vblocks = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
            for block_linear in vblocks:
                group_size = swizzle_m * grid_n
                group_id = block_linear // group_size
                first_m = group_id * swizzle_m
                rem_m = grid_m - first_m
                cur_group_m = swizzle_m if rem_m > swizzle_m else rem_m
                in_group = block_linear % group_size
                raw_col = in_group // cur_group_m
                block_col = (grid_n - c1 - raw_col) if (group_id % 2 == c1) else raw_col
                for kk in tla.range(c0, k_tiles, c1):
                    st = kk % 2
                    b4_ptr = ub_b4 + st * ub_b4_stride
                    b8_ptr = ub_b8 + st * ub_b8_stride
                    gm_b_t = tla.tile_view(
                        gm_b4,
                        tla.make_shape(tn, kb),
                        tla.make_coord(block_col, kk * ks + 0),
                    )
                    t_ub_b4 = tla.make_tensor(
                        b4_ptr,
                        tla.make_layout(
                            tla.make_shape(tn, kb),
                            tla.make_stride(kb, 1),
                            origin_shape=tla.make_shape(tn, kb),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    t_ub_b8 = tla.make_tensor(
                        b8_ptr,
                        tla.make_layout(
                            tla.make_shape(tn, kn),
                            tla.make_stride(kn, 1),
                            origin_shape=tla.make_shape(tn, kn),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_1.lock(pipe=tla.pipes.MTE2)
                    tla.copy(t_ub_b4, gm_b_t)
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_1.unlock(pipe=tla.pipes.MTE2)
                    mx_in = tla.make_tensor(
                        tla.recast_ptr(b4_ptr, dtype=tla.Float4E2M1),
                        tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                    )
                    mx_out = tla.make_tensor(
                        tla.recast_ptr(b8_ptr, dtype=tla.Float8E4M3FN),
                        tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                    )
                    mx_si = tla.make_tensor(
                        ub_scale_in,
                        tla.make_layout(tla.make_shape(tn, kn // 32), tla.make_stride(kn // 32, 1)),
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.lock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_1.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.lock(pipe=tla.pipes.VECTOR)
                    tla.experimental.mx_to((mx_in, mx_si), (mx_out, mx_si))
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.unlock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_1.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.unlock(pipe=tla.pipes.VECTOR)
                    l1b_half = l1b + (kk % credits) * l1b_stride
                    t_l1b = tla.make_tensor_like(l1b_half, t_ub_b8, tla.arch.zN)
                    if st == 0:
                        m_ub8_0.lock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_1.lock(pipe=tla.pipes.MTE3)
                    tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(t_l1b, t_ub_b8)
                    tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=0)
                    if st == 0:
                        m_ub8_0.unlock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_1.unlock(pipe=tla.pipes.MTE3)
        if dual:
            if tla.arch.sub_block_idx() == 1:
                vblocks_b = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
                for block_linear_b in vblocks_b:
                    group_size_b = swizzle_m * grid_n
                    group_id_b = block_linear_b // group_size_b
                    first_m_b = group_id_b * swizzle_m
                    rem_m_b = grid_m - first_m_b
                    cur_group_m_b = swizzle_m if rem_m_b > swizzle_m else rem_m_b
                    in_group_b = block_linear_b % group_size_b
                    raw_col_b = in_group_b // cur_group_m_b
                    block_col_b = (grid_n - c1 - raw_col_b) if (group_id_b % 2 == c1) else raw_col_b
                    for kk_b in tla.range(c0, k_tiles, c1):
                        st_b = kk_b % 2
                        b4_ptr_b = ub_b4 + st_b * ub_b4_stride
                        b8_ptr_b = ub_b8 + st_b * ub_b8_stride
                        gm_b_t_b = tla.tile_view(
                            gm_b4,
                            tla.make_shape(tn, kb),
                            tla.make_coord(block_col_b, kk_b * ks + 1),
                        )
                        t_ub_b4_b = tla.make_tensor(
                            b4_ptr_b,
                            tla.make_layout(
                                tla.make_shape(tn, kb),
                                tla.make_stride(kb, 1),
                                origin_shape=tla.make_shape(tn, kb),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        t_ub_b8_b = tla.make_tensor(
                            b8_ptr_b,
                            tla.make_layout(
                                tla.make_shape(tn, kn),
                                tla.make_stride(kn, 1),
                                origin_shape=tla.make_shape(tn, kn),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_1b.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_ub_b4_b, gm_b_t_b)
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_1b.unlock(pipe=tla.pipes.MTE2)
                        mx_in_b = tla.make_tensor(
                            tla.recast_ptr(b4_ptr_b, dtype=tla.Float4E2M1),
                            tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                        )
                        mx_out_b = tla.make_tensor(
                            tla.recast_ptr(b8_ptr_b, dtype=tla.Float8E4M3FN),
                            tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                        )
                        mx_si_b = tla.make_tensor(
                            ub_scale_in,
                            tla.make_layout(
                                tla.make_shape(tn, kn // 32), tla.make_stride(kn // 32, 1)
                            ),
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.lock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_1b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.lock(pipe=tla.pipes.VECTOR)
                        tla.experimental.mx_to((mx_in_b, mx_si_b), (mx_out_b, mx_si_b))
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.unlock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_1b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.unlock(pipe=tla.pipes.VECTOR)
                        l1b_half_b = l1b + (kk_b % credits) * l1b_stride + tn * kn
                        t_l1b_b = tla.make_tensor_like(l1b_half_b, t_ub_b8_b, tla.arch.zN)
                        if st_b == 0:
                            m_ub8_0b.lock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_1b.lock(pipe=tla.pipes.MTE3)
                        tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=1)
                        tla.copy(t_l1b_b, t_ub_b8_b)
                        tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=1)
                        if st_b == 0:
                            m_ub8_0b.unlock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_1b.unlock(pipe=tla.pipes.MTE3)

    with tla.cube():
        for _ in tla.range(0, credits, 1):
            tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
            if dual:
                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=1)

        cblocks = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
        for block_linear in cblocks:
            group_size_c = swizzle_m * grid_n
            group_id_c = block_linear // group_size_c
            first_m_c = group_id_c * swizzle_m
            rem_m_c = grid_m - first_m_c
            cur_group_m_c = swizzle_m if rem_m_c > swizzle_m else rem_m_c
            in_group_c = block_linear % group_size_c
            block_row = first_m_c + in_group_c % cur_group_m_c
            raw_col_c = in_group_c // cur_group_m_c
            block_col = (grid_n - c1 - raw_col_c) if (group_id_c % 2 == c1) else raw_col_c

            gm_c_t = tla.tile_view(gm_c, tla.make_shape(tm, tn), tla.make_coord(block_row, block_col))
            t_l0c = tla.make_tensor_like(l0c, gm_c_t)

            # Prologue: prefetch A[kk=0] and coalesced Scale Group 0 into L1 slot 0.
            gm_a_p = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, c0))
            t_l1a_p = tla.make_tensor_like(l1a, gm_a_p, tla.arch.zN)
            m_l1a0.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1a_p, gm_a_p)
            m_l1a0.unlock(pipe=tla.pipes.MTE2)

            gm_sa_g0 = tla.tile_view(
                gm_sa, tla.make_shape(tm, sk_cache), tla.make_coord(block_row, c0)
            )
            gm_sb_g0 = tla.tile_view(
                gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, block_col)
            )
            t_l1sa_g0 = tla.make_tensor_like(l1sa, gm_sa_g0, tla.arch.zZMxScale)
            t_l1sb_g0 = tla.make_tensor_like(l1sb, gm_sb_g0, tla.arch.nNMxScale)
            m_l1sc0.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1sa_g0, gm_sa_g0)
            tla.copy(t_l1sb_g0, gm_sb_g0)
            m_l1sc0.unlock(pipe=tla.pipes.MTE2)

            m_l0c.lock(pipe=tla.pipes.CUBE)

            for kk in tla.range(c0, k_tiles, c1):
                cur = kk % 2
                sc_g = kk // scale_k_mult
                sc_sub = kk % scale_k_mult
                sc_slot = sc_g % 2

                if sc_sub == c0:
                    if sc_slot == c0:
                        m_l1sc0.lock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.lock(pipe=tla.pipes.MTE1)
                    if sc_g + c1 < sc_groups:
                        gm_sa_gn = tla.tile_view(
                            gm_sa, tla.make_shape(tm, sk_cache), tla.make_coord(block_row, sc_g + c1)
                        )
                        gm_sb_gn = tla.tile_view(
                            gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g + c1, block_col)
                        )
                        if sc_slot == c0:
                            t_l1sa_gn = tla.make_tensor_like(
                                l1sa + l1sa_stride, gm_sa_gn, tla.arch.zZMxScale
                            )
                            t_l1sb_gn = tla.make_tensor_like(
                                l1sb + l1sb_stride, gm_sb_gn, tla.arch.nNMxScale
                            )
                            m_l1sc1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1sa_gn, gm_sa_gn)
                            tla.copy(t_l1sb_gn, gm_sb_gn)
                            m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            t_l1sa_gn = tla.make_tensor_like(l1sa, gm_sa_gn, tla.arch.zZMxScale)
                            t_l1sb_gn = tla.make_tensor_like(l1sb, gm_sb_gn, tla.arch.nNMxScale)
                            m_l1sc0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1sa_gn, gm_sa_gn)
                            tla.copy(t_l1sb_gn, gm_sb_gn)
                            m_l1sc0.unlock(pipe=tla.pipes.MTE2)

                if kk + c1 < k_tiles:
                    gm_a_n = tla.tile_view(
                        gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, kk + c1)
                    )
                    if cur == c0:
                        t_l1a_n = tla.make_tensor_like(l1a + l1a_stride, gm_a_n, tla.arch.zN)
                        m_l1a1.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_l1a_n, gm_a_n)
                        m_l1a1.unlock(pipe=tla.pipes.MTE2)
                    else:
                        t_l1a_n = tla.make_tensor_like(l1a, gm_a_n, tla.arch.zN)
                        m_l1a0.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_l1a_n, gm_a_n)
                        m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, kk))
                gm_b_shape = tla.tile_view(
                    gm_b4_shape, tla.make_shape(tk, tn), tla.make_coord(kk, block_col)
                )
                gm_sa_gc = tla.tile_view(
                    gm_sa, tla.make_shape(tm, sk_cache), tla.make_coord(block_row, sc_g)
                )
                gm_sb_gc = tla.tile_view(
                    gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g, block_col)
                )
                t_l1a = tla.make_tensor_like(l1a + cur * l1a_stride, gm_a_c, tla.arch.zN)
                t_l1b = tla.make_tensor_like(
                    tla.recast_ptr(l1b + (kk % credits) * l1b_stride, dtype=tla.Float8E4M3FN),
                    gm_b_shape,
                    tla.arch.nZ,
                )
                t_l1sa_blk = tla.make_tensor_like(
                    l1sa + sc_slot * l1sa_stride, gm_sa_gc, tla.arch.zZMxScale
                )
                t_l1sb_blk = tla.make_tensor_like(
                    l1sb + sc_slot * l1sb_stride, gm_sb_gc, tla.arch.nNMxScale
                )

                if cur == c0:
                    m_l1a0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1a1.lock(pipe=tla.pipes.MTE1)
                tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=0)
                if dual:
                    tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = (kk * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(
                        t_l1a, tla.make_shape(tm, l0_tk), tla.make_coord(c0, sub_k)
                    )
                    t_l1b_sub = tla.tile_view(
                        t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0)
                    )
                    t_l1sa_sub = tla.tile_view(
                        t_l1sa_blk,
                        tla.make_shape(tm, l0_sk),
                        tla.make_coord(c0, sc_sub * n_l0_k + sub_k),
                    )
                    t_l1sb_sub = tla.tile_view(
                        t_l1sb_blk,
                        tla.make_shape(l0_sk, tn),
                        tla.make_coord(sc_sub * n_l0_k + sub_k, c0),
                    )
                    t_l0a = tla.make_tensor_like(l0a + l0_slot * l0a_stride, t_l1a_sub, tla.arch.zN)
                    t_l0b = tla.make_tensor_like(l0b + l0_slot * l0b_stride, t_l1b_sub, tla.arch.nZ)
                    if l0_slot == c0:
                        m_l0_0.lock(pipe=tla.pipes.MTE1)
                    else:
                        m_l0_1.lock(pipe=tla.pipes.MTE1)
                    tla.copy(t_l0a, t_l1a_sub, scale=t_l1sa_sub)
                    tla.copy(t_l0b, t_l1b_sub, scale=t_l1sb_sub)
                    if l0_slot == c0:
                        m_l0_0.unlock(pipe=tla.pipes.MTE1)
                    else:
                        m_l0_1.unlock(pipe=tla.pipes.MTE1)

                    if l0_slot == c0:
                        m_l0_0.lock(pipe=tla.pipes.CUBE)
                    else:
                        m_l0_1.lock(pipe=tla.pipes.CUBE)
                    init_c = True if (kk == c0 and sub_k == c0) else False
                    is_last = (kk == k_tiles - c1) and (sub_k == n_l0_k - c1)
                    unit_flag = 3 if is_last else 2
                    tla.mmad_mx(t_l0c, t_l0a, t_l0b, init_c=init_c, unit_flag=unit_flag)
                    if l0_slot == c0:
                        m_l0_0.unlock(pipe=tla.pipes.CUBE)
                    else:
                        m_l0_1.unlock(pipe=tla.pipes.CUBE)

                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
                if dual:
                    tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=1)
                if cur == c0:
                    m_l1a0.unlock(pipe=tla.pipes.MTE1)
                else:
                    m_l1a1.unlock(pipe=tla.pipes.MTE1)

                if (sc_sub == scale_k_mult - c1) or (kk == k_tiles - c1):
                    if sc_slot == c0:
                        m_l1sc0.unlock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.unlock(pipe=tla.pipes.MTE1)

            m_l0c.unlock(pipe=tla.pipes.CUBE)
            m_l0c.lock(pipe=tla.pipes.FIX)
            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            m_l0c.unlock(pipe=tla.pipes.FIX)


@tla.kernel
def w4a8_mx_matmul_bias_kernel(
    gm_a: tla.Tensor,
    gm_b4: tla.Tensor,
    gm_b4_shape: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_bias: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[W4A8Tiling],
) -> None:
    tm = _tiling.tm
    tn = _tiling.tn
    tk = _tiling.tk
    l0_tk = _tiling.l0_tk
    credits = _tiling.credits
    dual = _tiling.dual
    swizzle_m = _tiling.swizzle_m
    scale_k_mult = _tiling.scale_k_mult

    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    sk_cache = sk * scale_k_mult

    m = gm_a.origin_shape[0]
    n = gm_b4_shape.origin_shape[1]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n
    k_tiles = (gm_a.origin_shape[1] + tk - 1) // tk
    sc_groups = (k_tiles + scale_k_mult - 1) // scale_k_mult
    c0 = 0
    c1 = 1

    ks = 2 if dual else 1
    kb = tk // 2 // ks
    kn = tk // ks
    ub_b4_stride = tn * kb
    ub_b8_stride = tn * kn
    l1a_stride = tm * tk
    l1sa_stride = tm * sk_cache
    l1sb_stride = sk_cache * tn
    l1b_stride = tk * tn
    l0a_stride = tm * l0_tk
    l0b_stride = l0_tk * tn

    ub_b4 = tla.allocate(2 * ub_b4_stride, tla.Int8, tla.AddressSpace.ub, 256)
    ub_b8 = tla.allocate(2 * ub_b8_stride, tla.Int8, tla.AddressSpace.ub, 256)
    ub_scale_in = tla.allocate(tn * kn // 32, tla.Int8, tla.AddressSpace.ub, 256)

    l1a = tla.allocate(2 * l1a_stride, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(credits * l1b_stride, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(2 * l1sa_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(2 * l0a_stride, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_stride, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)
    l1_bias = tla.allocate(tn, tla.Float32, tla.AddressSpace.l1, 512)
    l0_bias = tla.allocate(tn, tla.Float32, tla.AddressSpace.biasbuf, 512)

    m_l1a0 = tla.mutex("l1a0", id=0)
    m_l1a1 = tla.mutex("l1a1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_l0c = tla.mutex("l0c", id=4)
    m_l1sc0 = tla.mutex("l1sc0", id=5)
    m_l1sc1 = tla.mutex("l1sc1", id=6)
    m_bias_l1 = tla.mutex("bias_l1", id=7)
    m_bias_l0 = tla.mutex("bias_l0", id=16)

    m_ub4_0 = tla.mutex("ub4_0", id=8)
    m_ub4_1 = tla.mutex("ub4_1", id=9)
    m_ub8_0 = tla.mutex("ub8_0", id=10)
    m_ub8_1 = tla.mutex("ub8_1", id=11)
    m_ub4_0b = tla.mutex("ub4_0b", id=12)
    m_ub4_1b = tla.mutex("ub4_1b", id=13)
    m_ub8_0b = tla.mutex("ub8_0b", id=14)
    m_ub8_1b = tla.mutex("ub8_1b", id=15)

    l1b_full = tla.cross_flag("l1b_full", mode=4)
    l1b_free = tla.cross_flag("l1b_free", mode=4)

    with tla.vector():
        scale_flat = tla.make_tensor(
            ub_scale_in, tla.make_layout(tla.make_shape(tn * kn // 32), tla.make_stride(1))
        )
        with tla.vec.func(mode="simd"):
            scale_flat.store(tla.full(127, dtype=tla.Int8))
        if tla.arch.sub_block_idx() == 0:
            vblocks = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
            for block_linear in vblocks:
                group_size = swizzle_m * grid_n
                group_id = block_linear // group_size
                first_m = group_id * swizzle_m
                rem_m = grid_m - first_m
                cur_group_m = swizzle_m if rem_m > swizzle_m else rem_m
                in_group = block_linear % group_size
                raw_col = in_group // cur_group_m
                block_col = (grid_n - c1 - raw_col) if (group_id % 2 == c1) else raw_col
                for kk in tla.range(c0, k_tiles, c1):
                    st = kk % 2
                    b4_ptr = ub_b4 + st * ub_b4_stride
                    b8_ptr = ub_b8 + st * ub_b8_stride
                    gm_b_t = tla.tile_view(
                        gm_b4,
                        tla.make_shape(tn, kb),
                        tla.make_coord(block_col, kk * ks + 0),
                    )
                    t_ub_b4 = tla.make_tensor(
                        b4_ptr,
                        tla.make_layout(
                            tla.make_shape(tn, kb),
                            tla.make_stride(kb, 1),
                            origin_shape=tla.make_shape(tn, kb),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    t_ub_b8 = tla.make_tensor(
                        b8_ptr,
                        tla.make_layout(
                            tla.make_shape(tn, kn),
                            tla.make_stride(kn, 1),
                            origin_shape=tla.make_shape(tn, kn),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_1.lock(pipe=tla.pipes.MTE2)
                    tla.copy(t_ub_b4, gm_b_t)
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_1.unlock(pipe=tla.pipes.MTE2)
                    mx_in = tla.make_tensor(
                        tla.recast_ptr(b4_ptr, dtype=tla.Float4E2M1),
                        tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                    )
                    mx_out = tla.make_tensor(
                        tla.recast_ptr(b8_ptr, dtype=tla.Float8E4M3FN),
                        tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                    )
                    mx_si = tla.make_tensor(
                        ub_scale_in,
                        tla.make_layout(tla.make_shape(tn, kn // 32), tla.make_stride(kn // 32, 1)),
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.lock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_1.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.lock(pipe=tla.pipes.VECTOR)
                    tla.experimental.mx_to((mx_in, mx_si), (mx_out, mx_si))
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.unlock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_1.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.unlock(pipe=tla.pipes.VECTOR)
                    l1b_half = l1b + (kk % credits) * l1b_stride
                    t_l1b = tla.make_tensor_like(l1b_half, t_ub_b8, tla.arch.zN)
                    if st == 0:
                        m_ub8_0.lock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_1.lock(pipe=tla.pipes.MTE3)
                    tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(t_l1b, t_ub_b8)
                    tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=0)
                    if st == 0:
                        m_ub8_0.unlock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_1.unlock(pipe=tla.pipes.MTE3)
        if dual:
            if tla.arch.sub_block_idx() == 1:
                vblocks_b = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
                for block_linear_b in vblocks_b:
                    group_size_b = swizzle_m * grid_n
                    group_id_b = block_linear_b // group_size_b
                    first_m_b = group_id_b * swizzle_m
                    rem_m_b = grid_m - first_m_b
                    cur_group_m_b = swizzle_m if rem_m_b > swizzle_m else rem_m_b
                    in_group_b = block_linear_b % group_size_b
                    raw_col_b = in_group_b // cur_group_m_b
                    block_col_b = (grid_n - c1 - raw_col_b) if (group_id_b % 2 == c1) else raw_col_b
                    for kk_b in tla.range(c0, k_tiles, c1):
                        st_b = kk_b % 2
                        b4_ptr_b = ub_b4 + st_b * ub_b4_stride
                        b8_ptr_b = ub_b8 + st_b * ub_b8_stride
                        gm_b_t_b = tla.tile_view(
                            gm_b4,
                            tla.make_shape(tn, kb),
                            tla.make_coord(block_col_b, kk_b * ks + 1),
                        )
                        t_ub_b4_b = tla.make_tensor(
                            b4_ptr_b,
                            tla.make_layout(
                                tla.make_shape(tn, kb),
                                tla.make_stride(kb, 1),
                                origin_shape=tla.make_shape(tn, kb),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        t_ub_b8_b = tla.make_tensor(
                            b8_ptr_b,
                            tla.make_layout(
                                tla.make_shape(tn, kn),
                                tla.make_stride(kn, 1),
                                origin_shape=tla.make_shape(tn, kn),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_1b.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_ub_b4_b, gm_b_t_b)
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_1b.unlock(pipe=tla.pipes.MTE2)
                        mx_in_b = tla.make_tensor(
                            tla.recast_ptr(b4_ptr_b, dtype=tla.Float4E2M1),
                            tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                        )
                        mx_out_b = tla.make_tensor(
                            tla.recast_ptr(b8_ptr_b, dtype=tla.Float8E4M3FN),
                            tla.make_layout(tla.make_shape(tn, kn), tla.make_stride(kn, 1)),
                        )
                        mx_si_b = tla.make_tensor(
                            ub_scale_in,
                            tla.make_layout(
                                tla.make_shape(tn, kn // 32), tla.make_stride(kn // 32, 1)
                            ),
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.lock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_1b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.lock(pipe=tla.pipes.VECTOR)
                        tla.experimental.mx_to((mx_in_b, mx_si_b), (mx_out_b, mx_si_b))
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.unlock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_1b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.unlock(pipe=tla.pipes.VECTOR)
                        l1b_half_b = l1b + (kk_b % credits) * l1b_stride + tn * kn
                        t_l1b_b = tla.make_tensor_like(l1b_half_b, t_ub_b8_b, tla.arch.zN)
                        if st_b == 0:
                            m_ub8_0b.lock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_1b.lock(pipe=tla.pipes.MTE3)
                        tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=1)
                        tla.copy(t_l1b_b, t_ub_b8_b)
                        tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=1)
                        if st_b == 0:
                            m_ub8_0b.unlock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_1b.unlock(pipe=tla.pipes.MTE3)

    with tla.cube():
        for _ in tla.range(0, credits, 1):
            tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
            if dual:
                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=1)

        cblocks = tla.range(tla.arch.block_idx(), total_blocks, tla.arch.block_num())
        for block_linear in cblocks:
            group_size_c = swizzle_m * grid_n
            group_id_c = block_linear // group_size_c
            first_m_c = group_id_c * swizzle_m
            rem_m_c = grid_m - first_m_c
            cur_group_m_c = swizzle_m if rem_m_c > swizzle_m else rem_m_c
            in_group_c = block_linear % group_size_c
            block_row = first_m_c + in_group_c % cur_group_m_c
            raw_col_c = in_group_c // cur_group_m_c
            block_col = (grid_n - c1 - raw_col_c) if (group_id_c % 2 == c1) else raw_col_c

            gm_c_t = tla.tile_view(gm_c, tla.make_shape(tm, tn), tla.make_coord(block_row, block_col))
            t_l0c = tla.make_tensor_like(l0c, gm_c_t)
            gm_bias_t = tla.tile_view(gm_bias, tla.make_shape(tn), tla.make_coord(block_col))
            t_l1_bias = tla.make_tensor_like(l1_bias, gm_bias_t, tla.arch.VectorLayout)
            t_l0_bias = tla.make_tensor_like(l0_bias, t_l1_bias, tla.arch.VectorLayout)

            m_bias_l1.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1_bias, gm_bias_t)
            m_bias_l1.unlock(pipe=tla.pipes.MTE2)

            gm_a_p = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, c0))
            t_l1a_p = tla.make_tensor_like(l1a, gm_a_p, tla.arch.zN)
            m_l1a0.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1a_p, gm_a_p)
            m_l1a0.unlock(pipe=tla.pipes.MTE2)

            gm_sa_g0 = tla.tile_view(
                gm_sa, tla.make_shape(tm, sk_cache), tla.make_coord(block_row, c0)
            )
            gm_sb_g0 = tla.tile_view(
                gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, block_col)
            )
            t_l1sa_g0 = tla.make_tensor_like(l1sa, gm_sa_g0, tla.arch.zZMxScale)
            t_l1sb_g0 = tla.make_tensor_like(l1sb, gm_sb_g0, tla.arch.nNMxScale)
            m_l1sc0.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1sa_g0, gm_sa_g0)
            tla.copy(t_l1sb_g0, gm_sb_g0)
            m_l1sc0.unlock(pipe=tla.pipes.MTE2)

            m_l0c.lock(pipe=tla.pipes.CUBE)

            for kk in tla.range(c0, k_tiles, c1):
                cur = kk % 2
                sc_g = kk // scale_k_mult
                sc_sub = kk % scale_k_mult
                sc_slot = sc_g % 2

                if sc_sub == c0:
                    if sc_slot == c0:
                        m_l1sc0.lock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.lock(pipe=tla.pipes.MTE1)
                    if sc_g + c1 < sc_groups:
                        gm_sa_gn = tla.tile_view(
                            gm_sa, tla.make_shape(tm, sk_cache), tla.make_coord(block_row, sc_g + c1)
                        )
                        gm_sb_gn = tla.tile_view(
                            gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g + c1, block_col)
                        )
                        if sc_slot == c0:
                            t_l1sa_gn = tla.make_tensor_like(
                                l1sa + l1sa_stride, gm_sa_gn, tla.arch.zZMxScale
                            )
                            t_l1sb_gn = tla.make_tensor_like(
                                l1sb + l1sb_stride, gm_sb_gn, tla.arch.nNMxScale
                            )
                            m_l1sc1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1sa_gn, gm_sa_gn)
                            tla.copy(t_l1sb_gn, gm_sb_gn)
                            m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            t_l1sa_gn = tla.make_tensor_like(l1sa, gm_sa_gn, tla.arch.zZMxScale)
                            t_l1sb_gn = tla.make_tensor_like(l1sb, gm_sb_gn, tla.arch.nNMxScale)
                            m_l1sc0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1sa_gn, gm_sa_gn)
                            tla.copy(t_l1sb_gn, gm_sb_gn)
                            m_l1sc0.unlock(pipe=tla.pipes.MTE2)

                if kk + c1 < k_tiles:
                    gm_a_n = tla.tile_view(
                        gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, kk + c1)
                    )
                    if cur == c0:
                        t_l1a_n = tla.make_tensor_like(l1a + l1a_stride, gm_a_n, tla.arch.zN)
                        m_l1a1.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_l1a_n, gm_a_n)
                        m_l1a1.unlock(pipe=tla.pipes.MTE2)
                    else:
                        t_l1a_n = tla.make_tensor_like(l1a, gm_a_n, tla.arch.zN)
                        m_l1a0.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_l1a_n, gm_a_n)
                        m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, kk))
                gm_b_shape = tla.tile_view(
                    gm_b4_shape, tla.make_shape(tk, tn), tla.make_coord(kk, block_col)
                )
                gm_sa_gc = tla.tile_view(
                    gm_sa, tla.make_shape(tm, sk_cache), tla.make_coord(block_row, sc_g)
                )
                gm_sb_gc = tla.tile_view(
                    gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g, block_col)
                )
                t_l1a = tla.make_tensor_like(l1a + cur * l1a_stride, gm_a_c, tla.arch.zN)
                t_l1b = tla.make_tensor_like(
                    tla.recast_ptr(l1b + (kk % credits) * l1b_stride, dtype=tla.Float8E4M3FN),
                    gm_b_shape,
                    tla.arch.nZ,
                )
                t_l1sa_blk = tla.make_tensor_like(
                    l1sa + sc_slot * l1sa_stride, gm_sa_gc, tla.arch.zZMxScale
                )
                t_l1sb_blk = tla.make_tensor_like(
                    l1sb + sc_slot * l1sb_stride, gm_sb_gc, tla.arch.nNMxScale
                )

                if cur == c0:
                    m_l1a0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1a1.lock(pipe=tla.pipes.MTE1)
                tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=0)
                if dual:
                    tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=1)

                if kk == c0:
                    m_bias_l1.lock(pipe=tla.pipes.MTE1)
                    m_bias_l0.lock(pipe=tla.pipes.MTE1)
                    tla.copy(t_l0_bias, t_l1_bias)
                    m_bias_l1.unlock(pipe=tla.pipes.MTE1)
                    m_bias_l0.unlock(pipe=tla.pipes.MTE1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = (kk * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(
                        t_l1a, tla.make_shape(tm, l0_tk), tla.make_coord(c0, sub_k)
                    )
                    t_l1b_sub = tla.tile_view(
                        t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0)
                    )
                    t_l1sa_sub = tla.tile_view(
                        t_l1sa_blk,
                        tla.make_shape(tm, l0_sk),
                        tla.make_coord(c0, sc_sub * n_l0_k + sub_k),
                    )
                    t_l1sb_sub = tla.tile_view(
                        t_l1sb_blk,
                        tla.make_shape(l0_sk, tn),
                        tla.make_coord(sc_sub * n_l0_k + sub_k, c0),
                    )
                    t_l0a = tla.make_tensor_like(l0a + l0_slot * l0a_stride, t_l1a_sub, tla.arch.zN)
                    t_l0b = tla.make_tensor_like(l0b + l0_slot * l0b_stride, t_l1b_sub, tla.arch.nZ)
                    if l0_slot == c0:
                        m_l0_0.lock(pipe=tla.pipes.MTE1)
                    else:
                        m_l0_1.lock(pipe=tla.pipes.MTE1)
                    tla.copy(t_l0a, t_l1a_sub, scale=t_l1sa_sub)
                    tla.copy(t_l0b, t_l1b_sub, scale=t_l1sb_sub)
                    if l0_slot == c0:
                        m_l0_0.unlock(pipe=tla.pipes.MTE1)
                    else:
                        m_l0_1.unlock(pipe=tla.pipes.MTE1)

                    if l0_slot == c0:
                        m_l0_0.lock(pipe=tla.pipes.CUBE)
                    else:
                        m_l0_1.lock(pipe=tla.pipes.CUBE)
                    init_c = True if (kk == c0 and sub_k == c0) else False
                    is_last = (kk == k_tiles - c1) and (sub_k == n_l0_k - c1)
                    unit_flag = 3 if is_last else 2
                    if kk == c0 and sub_k == c0:
                        m_bias_l0.lock(pipe=tla.pipes.CUBE)
                        tla.mmad_mx(
                            t_l0c, t_l0a, t_l0b, init_c=init_c, unit_flag=unit_flag, bias=t_l0_bias
                        )
                        m_bias_l0.unlock(pipe=tla.pipes.CUBE)
                    else:
                        tla.mmad_mx(t_l0c, t_l0a, t_l0b, init_c=init_c, unit_flag=unit_flag)
                    if l0_slot == c0:
                        m_l0_0.unlock(pipe=tla.pipes.CUBE)
                    else:
                        m_l0_1.unlock(pipe=tla.pipes.CUBE)

                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
                if dual:
                    tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=1)
                if cur == c0:
                    m_l1a0.unlock(pipe=tla.pipes.MTE1)
                else:
                    m_l1a1.unlock(pipe=tla.pipes.MTE1)

                if (sc_sub == scale_k_mult - c1) or (kk == k_tiles - c1):
                    if sc_slot == c0:
                        m_l1sc0.unlock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.unlock(pipe=tla.pipes.MTE1)

            m_l0c.unlock(pipe=tla.pipes.CUBE)
            m_l0c.lock(pipe=tla.pipes.FIX)
            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            m_l0c.unlock(pipe=tla.pipes.FIX)
