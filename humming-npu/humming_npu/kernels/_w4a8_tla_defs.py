"""High-performance Ascend 950PR W4A8 MXFP CATLASS Python TLA kernels.

Key architectural optimizations (Rounds 4–12, verified bit-exact vs CANN 9.2.1 AOT):
1. Tile-independent offline `zN` FP4 weight layout `(K // 32, N * 16)` + single bulk
   `copy_ub_zN_to_l1_zN` (`UB -> L1`) with zero runtime transpose.
2. `ShiftW4ToW8_Wide512` 2x-unrolled pure-SIMD FP4->FP8 widening (9 vector ops per
   512B FP8 output; 4.76x faster than `mx_to`), paired with zero-cost offline `E8M0 + 6`
   weight-scale exponent compensation.
3. Quad-buffered UB (`ub_stages=4`, mutex IDs 8..23) + monotonic 4-credit L1B ring
   (`(local_iter * k_tiles + kk) % credits`), eliminating cross-block credit corruption.
4. W4A8 asymmetric-bandwidth `128x256` L0C Ping-Pong (`l0c_stages=2`) + N-group swizzle
   (`swizzle_dir=1`), cutting AIC MTE2 FP8 activation reads in half while saturating 96% MAC.
5. Streaming `unit_flag=3` Fixpipe synchronized solely via `FIX -> CUBE` `tla.flag`
   (zero redundant `M -> FIX` barrier) + cross-tile `A`/`Scale` MTE2 preload.
6. Compact M-TailSplit (`tail_split_m`) keeping the Vector `L1B` path unchanged, static
   `(N, K)` constexpr folding, and zero-pad `fixed_b_layout` for single-wave `tn=160`
   on unpadded `N=4096` weights.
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
    credits: tla.Constexpr[int] = 4
    dual: tla.Constexpr[int] = 1
    swizzle_m: tla.Constexpr[int] = 4
    scale_k_mult: tla.Constexpr[int] = 16
    tail_split_m: tla.Constexpr[int] = 1
    l0c_stages: tla.Constexpr[int] = 1
    ub_stages: tla.Constexpr[int] = 4
    cross_preload: tla.Constexpr[int] = 0
    swizzle_dir: tla.Constexpr[int] = 0
    fixed_b_layout: tla.Constexpr[int] = 1
    static_n: tla.Constexpr[int] = 0
    static_k: tla.Constexpr[int] = 0


@tla.kernel
def w4a8_mx_matmul_kernel(
    gm_a: tla.Tensor,
    gm_b4_zn: tla.Tensor,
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
    tail_split_m = _tiling.tail_split_m
    l0c_stages = _tiling.l0c_stages
    ub_stages = _tiling.ub_stages
    static_n = _tiling.static_n
    static_k = _tiling.static_k

    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    sk_cache = sk * scale_k_mult
    sub_tm = tm // tail_split_m

    m = gm_a.origin_shape[0]
    n = static_n if static_n > 0 else gm_b4_shape.origin_shape[1]
    k_dim = static_k if static_k > 0 else gm_a.origin_shape[1]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n
    k_tiles = (k_dim + tk - 1) // tk
    sc_groups = (k_tiles + scale_k_mult - 1) // scale_k_mult
    c0 = 0
    c1 = 1

    bnum = tla.arch.block_num()
    bidx = tla.arch.block_idx()
    tail_blocks = total_blocks % bnum
    full_blocks = total_blocks - tail_blocks
    do_split = (tail_split_m > 1) and (tail_blocks > 0) and (tail_blocks * tail_split_m <= bnum)
    exec_total = (full_blocks + tail_blocks * tail_split_m) if do_split else total_blocks

    ks = 2 if dual else 1
    kn = tk // ks
    kn_c0 = kn // 32
    tn_b4_bytes = tn * 16
    fp4_tile_bytes = tn * kn // 2
    fp8_tile_bytes = tn * kn
    n_wide_iters = fp4_tile_bytes // 256
    n_wide_pairs = fp4_tile_bytes // 512
    use_unroll2 = (fp4_tile_bytes % 512) == 0

    l1a_stride = tm * tk
    l1sa_stride = tm * sk_cache
    l1sb_stride = sk_cache * tn
    l1b_stride = tk * tn
    l0a_stride = tm * l0_tk
    l0b_stride = l0_tk * tn
    l0c_stride = tm * tn

    ub_b4 = tla.allocate(ub_stages * fp4_tile_bytes, tla.Int8, tla.AddressSpace.ub, 256)
    ub_b8 = tla.allocate(ub_stages * fp8_tile_bytes, tla.Int8, tla.AddressSpace.ub, 256)

    l1a = tla.allocate(2 * l1a_stride, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(credits * l1b_stride, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(2 * l1sa_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(2 * l0a_stride, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_stride, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(l0c_stages * l0c_stride, tla.Float32, tla.AddressSpace.l0c, 1024)

    # Cube-side buffer mutexes & FIX->CUBE flags (unit_flag=3 handles M->FIX directly).
    m_l1a0 = tla.mutex("l1a0", id=0)
    m_l1a1 = tla.mutex("l1a1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_l1sc0 = tla.mutex("l1sc0", id=5)
    m_l1sc1 = tla.mutex("l1sc1", id=6)
    f_l0c0_free = tla.flag("l0c0_free", tla.pipes.FIX, tla.pipes.CUBE)
    f_l0c1_free = tla.flag("l0c1_free", tla.pipes.FIX, tla.pipes.CUBE)

    # Vector-side 4-stage UB mutexes (IDs 8..15 for sub_block 0, 16..23 for sub_block 1).
    m_ub4_0 = tla.mutex("ub4_0", id=8)
    m_ub4_1 = tla.mutex("ub4_1", id=9)
    m_ub4_2 = tla.mutex("ub4_2", id=10)
    m_ub4_3 = tla.mutex("ub4_3", id=11)
    m_ub8_0 = tla.mutex("ub8_0", id=12)
    m_ub8_1 = tla.mutex("ub8_1", id=13)
    m_ub8_2 = tla.mutex("ub8_2", id=14)
    m_ub8_3 = tla.mutex("ub8_3", id=15)

    m_ub4_0b = tla.mutex("ub4_0b", id=16)
    m_ub4_1b = tla.mutex("ub4_1b", id=17)
    m_ub4_2b = tla.mutex("ub4_2b", id=18)
    m_ub4_3b = tla.mutex("ub4_3b", id=19)
    m_ub8_0b = tla.mutex("ub8_0b", id=20)
    m_ub8_1b = tla.mutex("ub8_1b", id=21)
    m_ub8_2b = tla.mutex("ub8_2b", id=22)
    m_ub8_3b = tla.mutex("ub8_3b", id=23)

    l1b_full = tla.cross_flag("l1b_full", mode=4)
    l1b_free = tla.cross_flag("l1b_free", mode=4)

    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            for exec_idx in tla.range(bidx, exec_total, bnum):
                local_iter = (exec_idx - bidx) // bnum
                is_tail = do_split and (exec_idx >= full_blocks)
                logical_blk = (
                    (full_blocks + (exec_idx - full_blocks) // tail_split_m)
                    if is_tail
                    else exec_idx
                )
                block_col = c0
                if _tiling.swizzle_dir == 1:
                    gs = swizzle_m * grid_m
                    gid = logical_blk // gs
                    fn_ = gid * swizzle_m
                    rn = grid_n - fn_
                    cgn = swizzle_m if rn > swizzle_m else rn
                    ig = logical_blk % gs
                    block_col = fn_ + ig % cgn
                else:
                    gs = swizzle_m * grid_n
                    gid = logical_blk // gs
                    fm = gid * swizzle_m
                    rm = grid_m - fm
                    cgm = swizzle_m if rm > swizzle_m else rm
                    ig = logical_blk % gs
                    rc = ig // cgm
                    block_col = (grid_n - c1 - rc) if (gid % 2 == c1) else rc
                for kk in tla.range(c0, k_tiles, c1):
                    step = local_iter * k_tiles + kk
                    st = step % ub_stages
                    l1b_slot = step % credits
                    b4_ptr = ub_b4 + st * fp4_tile_bytes
                    b8_ptr = ub_b8 + st * fp8_tile_bytes
                    gm_b_t = tla.tile_view(
                        gm_b4_zn,
                        tla.make_shape(kn_c0, tn_b4_bytes),
                        tla.make_coord(kk * ks + 0, block_col),
                    )
                    t_ub_b4 = tla.make_tensor(
                        b4_ptr,
                        tla.make_layout(
                            tla.make_shape(kn_c0, tn_b4_bytes),
                            tla.make_stride(tn_b4_bytes, 1),
                            origin_shape=(
                                tla.make_shape(gm_b_t.origin_shape[0], gm_b_t.origin_shape[1])
                                if _tiling.fixed_b_layout
                                else tla.make_shape(kn_c0, tn_b4_bytes)
                            ),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.MTE2)
                    elif st == 1:
                        m_ub4_1.lock(pipe=tla.pipes.MTE2)
                    elif st == 2:
                        m_ub4_2.lock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_3.lock(pipe=tla.pipes.MTE2)
                    tla.copy(t_ub_b4, gm_b_t)
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.MTE2)
                    elif st == 1:
                        m_ub4_1.unlock(pipe=tla.pipes.MTE2)
                    elif st == 2:
                        m_ub4_2.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_3.unlock(pipe=tla.pipes.MTE2)

                    t_v_in = tla.make_tensor(
                        b4_ptr, tla.make_layout(tla.make_shape(fp4_tile_bytes), tla.make_stride(1))
                    )
                    t_v_out = tla.make_tensor(
                        b8_ptr, tla.make_layout(tla.make_shape(fp8_tile_bytes), tla.make_stride(1))
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.lock(pipe=tla.pipes.VECTOR)
                    elif st == 1:
                        m_ub4_1.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.lock(pipe=tla.pipes.VECTOR)
                    elif st == 2:
                        m_ub4_2.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_2.lock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_3.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_3.lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        mask_9c = tla.full(-100, dtype=tla.Int8)
                        if use_unroll2:
                            for p in tla.range(n_wide_pairs):
                                w0 = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(p * 2)).load()
                                w1 = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(p * 2 + 1)).load()
                                hi0 = tla.bitwise_and(tla.shift_right(w0, 2), mask_9c)
                                lo0 = tla.bitwise_and(tla.shift_right(tla.shift_left(w0, 4), 2), mask_9c)
                                hi1 = tla.bitwise_and(tla.shift_right(w1, 2), mask_9c)
                                lo1 = tla.bitwise_and(tla.shift_right(tla.shift_left(w1, 4), 2), mask_9c)
                                o0, o1 = tla.interleave(lo0, hi0)
                                o2, o3 = tla.interleave(lo1, hi1)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4)).store(o0)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4 + 1)).store(o1)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4 + 2)).store(o2)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4 + 3)).store(o3)
                        else:
                            for vi_idx in tla.range(n_wide_iters):
                                w = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(vi_idx)).load()
                                w_hi = tla.bitwise_and(tla.shift_right(w, 2), mask_9c)
                                w_lo = tla.bitwise_and(tla.shift_right(tla.shift_left(w, 4), 2), mask_9c)
                                o0, o1 = tla.interleave(w_lo, w_hi)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(vi_idx * 2)).store(o0)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(vi_idx * 2 + 1)).store(o1)
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.unlock(pipe=tla.pipes.VECTOR)
                    elif st == 1:
                        m_ub4_1.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.unlock(pipe=tla.pipes.VECTOR)
                    elif st == 2:
                        m_ub4_2.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_2.unlock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_3.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_3.unlock(pipe=tla.pipes.VECTOR)

                    t_ub_b8_zn = tla.make_tensor(
                        b8_ptr, tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN)
                    )
                    t_l1b_zn = tla.make_tensor(
                        l1b + l1b_slot * l1b_stride,
                        tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN),
                    )
                    if st == 0:
                        m_ub8_0.lock(pipe=tla.pipes.MTE3)
                    elif st == 1:
                        m_ub8_1.lock(pipe=tla.pipes.MTE3)
                    elif st == 2:
                        m_ub8_2.lock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_3.lock(pipe=tla.pipes.MTE3)
                    tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(t_l1b_zn, t_ub_b8_zn)
                    tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=0)
                    if st == 0:
                        m_ub8_0.unlock(pipe=tla.pipes.MTE3)
                    elif st == 1:
                        m_ub8_1.unlock(pipe=tla.pipes.MTE3)
                    elif st == 2:
                        m_ub8_2.unlock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_3.unlock(pipe=tla.pipes.MTE3)

        if _tiling.dual:
            if tla.arch.sub_block_idx() == 1:
                for exec_idx_b in tla.range(bidx, exec_total, bnum):
                    local_iter_b = (exec_idx_b - bidx) // bnum
                    is_tail_b = do_split and (exec_idx_b >= full_blocks)
                    logical_blk_b = (
                        (full_blocks + (exec_idx_b - full_blocks) // tail_split_m)
                        if is_tail_b
                        else exec_idx_b
                    )
                    block_col_b = c0
                    if _tiling.swizzle_dir == 1:
                        gs_b = swizzle_m * grid_m
                        gid_b = logical_blk_b // gs_b
                        fn_b = gid_b * swizzle_m
                        rn_b = grid_n - fn_b
                        cgn_b = swizzle_m if rn_b > swizzle_m else rn_b
                        ig_b = logical_blk_b % gs_b
                        block_col_b = fn_b + ig_b % cgn_b
                    else:
                        gs_b = swizzle_m * grid_n
                        gid_b = logical_blk_b // gs_b
                        fm_b = gid_b * swizzle_m
                        rm_b = grid_m - fm_b
                        cgm_b = swizzle_m if rm_b > swizzle_m else rm_b
                        ig_b = logical_blk_b % gs_b
                        rc_b = ig_b // cgm_b
                        block_col_b = (grid_n - c1 - rc_b) if (gid_b % 2 == c1) else rc_b
                    for kk_b in tla.range(c0, k_tiles, c1):
                        step_b = local_iter_b * k_tiles + kk_b
                        st_b = step_b % ub_stages
                        l1b_slot_b = step_b % credits
                        b4_ptr_b = ub_b4 + st_b * fp4_tile_bytes
                        b8_ptr_b = ub_b8 + st_b * fp8_tile_bytes
                        gm_b_t_b = tla.tile_view(
                            gm_b4_zn,
                            tla.make_shape(kn_c0, tn_b4_bytes),
                            tla.make_coord(kk_b * ks + 1, block_col_b),
                        )
                        t_ub_b4_b = tla.make_tensor(
                            b4_ptr_b,
                            tla.make_layout(
                                tla.make_shape(kn_c0, tn_b4_bytes),
                                tla.make_stride(tn_b4_bytes, 1),
                                origin_shape=(
                                    tla.make_shape(gm_b_t_b.origin_shape[0], gm_b_t_b.origin_shape[1])
                                    if _tiling.fixed_b_layout
                                    else tla.make_shape(kn_c0, tn_b4_bytes)
                                ),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.MTE2)
                        elif st_b == 1:
                            m_ub4_1b.lock(pipe=tla.pipes.MTE2)
                        elif st_b == 2:
                            m_ub4_2b.lock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_3b.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_ub_b4_b, gm_b_t_b)
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.MTE2)
                        elif st_b == 1:
                            m_ub4_1b.unlock(pipe=tla.pipes.MTE2)
                        elif st_b == 2:
                            m_ub4_2b.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_3b.unlock(pipe=tla.pipes.MTE2)

                        t_v_in_b = tla.make_tensor(
                            b4_ptr_b, tla.make_layout(tla.make_shape(fp4_tile_bytes), tla.make_stride(1))
                        )
                        t_v_out_b = tla.make_tensor(
                            b8_ptr_b, tla.make_layout(tla.make_shape(fp8_tile_bytes), tla.make_stride(1))
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.lock(pipe=tla.pipes.VECTOR)
                        elif st_b == 1:
                            m_ub4_1b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.lock(pipe=tla.pipes.VECTOR)
                        elif st_b == 2:
                            m_ub4_2b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_2b.lock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_3b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_3b.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            mask_9c_b = tla.full(-100, dtype=tla.Int8)
                            if use_unroll2:
                                for p_b in tla.range(n_wide_pairs):
                                    w0_b = tla.tile_view(t_v_in_b, tla.make_shape(256), tla.make_coord(p_b * 2)).load()
                                    w1_b = tla.tile_view(t_v_in_b, tla.make_shape(256), tla.make_coord(p_b * 2 + 1)).load()
                                    hi0_b = tla.bitwise_and(tla.shift_right(w0_b, 2), mask_9c_b)
                                    lo0_b = tla.bitwise_and(tla.shift_right(tla.shift_left(w0_b, 4), 2), mask_9c_b)
                                    hi1_b = tla.bitwise_and(tla.shift_right(w1_b, 2), mask_9c_b)
                                    lo1_b = tla.bitwise_and(tla.shift_right(tla.shift_left(w1_b, 4), 2), mask_9c_b)
                                    o0_b, o1_b = tla.interleave(lo0_b, hi0_b)
                                    o2_b, o3_b = tla.interleave(lo1_b, hi1_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4)).store(o0_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4 + 1)).store(o1_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4 + 2)).store(o2_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4 + 3)).store(o3_b)
                            else:
                                for vi_idx_b in tla.range(n_wide_iters):
                                    w_b = tla.tile_view(t_v_in_b, tla.make_shape(256), tla.make_coord(vi_idx_b)).load()
                                    w_hi_b = tla.bitwise_and(tla.shift_right(w_b, 2), mask_9c_b)
                                    w_lo_b = tla.bitwise_and(tla.shift_right(tla.shift_left(w_b, 4), 2), mask_9c_b)
                                    o0_b, o1_b = tla.interleave(w_lo_b, w_hi_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(vi_idx_b * 2)).store(o0_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(vi_idx_b * 2 + 1)).store(o1_b)
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.unlock(pipe=tla.pipes.VECTOR)
                        elif st_b == 1:
                            m_ub4_1b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.unlock(pipe=tla.pipes.VECTOR)
                        elif st_b == 2:
                            m_ub4_2b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_2b.unlock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_3b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_3b.unlock(pipe=tla.pipes.VECTOR)

                        t_ub_b8_zn_b = tla.make_tensor(
                            b8_ptr_b, tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN)
                        )
                        t_l1b_zn_b = tla.make_tensor(
                            l1b + l1b_slot_b * l1b_stride + tn * kn,
                            tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN),
                        )
                        if st_b == 0:
                            m_ub8_0b.lock(pipe=tla.pipes.MTE3)
                        elif st_b == 1:
                            m_ub8_1b.lock(pipe=tla.pipes.MTE3)
                        elif st_b == 2:
                            m_ub8_2b.lock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_3b.lock(pipe=tla.pipes.MTE3)
                        tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=1)
                        tla.copy(t_l1b_zn_b, t_ub_b8_zn_b)
                        tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=1)
                        if st_b == 0:
                            m_ub8_0b.unlock(pipe=tla.pipes.MTE3)
                        elif st_b == 1:
                            m_ub8_1b.unlock(pipe=tla.pipes.MTE3)
                        elif st_b == 2:
                            m_ub8_2b.unlock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_3b.unlock(pipe=tla.pipes.MTE3)

    with tla.cube():
        for _ in tla.range(0, credits, 1):
            tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
            if _tiling.dual:
                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=1)

        group_size_c = (swizzle_m * grid_m) if _tiling.swizzle_dir == 1 else (swizzle_m * grid_n)

        if _tiling.cross_preload:
            if bidx < exec_total:
                is_t0 = do_split and (bidx >= full_blocks)
                lblk0 = (full_blocks + (bidx - full_blocks) // tail_split_m) if is_t0 else bidx
                sm0 = ((bidx - full_blocks) % tail_split_m) if is_t0 else c0
                gid0 = lblk0 // group_size_c
                ig0 = lblk0 % group_size_c
                br0 = c0
                col0 = c0
                if _tiling.swizzle_dir == 1:
                    fn0 = gid0 * swizzle_m
                    rn0 = grid_n - fn0
                    cgn0 = swizzle_m if rn0 > swizzle_m else rn0
                    col0 = fn0 + ig0 % cgn0
                    rr0 = ig0 // cgn0
                    br0 = (grid_m - c1 - rr0) if (gid0 % 2 == c1) else rr0
                else:
                    fm0 = gid0 * swizzle_m
                    rm0 = grid_m - fm0
                    cgm0 = swizzle_m if rm0 > swizzle_m else rm0
                    br0 = fm0 + ig0 % cgm0
                    rc0 = ig0 // cgm0
                    col0 = (grid_n - c1 - rc0) if (gid0 % 2 == c1) else rc0
                tm0 = sub_tm if is_t0 else tm
                mc0 = (br0 * tail_split_m + sm0) if is_t0 else br0

                gm_a_p0 = tla.tile_view(gm_a, tla.make_shape(tm0, tk), tla.make_coord(mc0, c0))
                t_l1a_p0 = tla.make_tensor_like(l1a, gm_a_p0, tla.arch.zN)
                m_l1a0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1a_p0, gm_a_p0)
                m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_p0 = tla.tile_view(gm_sa, tla.make_shape(tm0, sk_cache), tla.make_coord(mc0, c0))
                gm_sb_p0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, col0))
                t_l1sa_p0 = tla.make_tensor_like(l1sa, gm_sa_p0, tla.arch.zZMxScale)
                t_l1sb_p0 = tla.make_tensor_like(l1sb, gm_sb_p0, tla.arch.nNMxScale)
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1sa_p0, gm_sa_p0)
                tla.copy(t_l1sb_p0, gm_sb_p0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

        for exec_idx_c in tla.range(bidx, exec_total, bnum):
            local_iter_c = (exec_idx_c - bidx) // bnum
            l0c_slot = local_iter_c % l0c_stages
            is_tail_c = do_split and (exec_idx_c >= full_blocks)
            logical_blk_c = (
                (full_blocks + (exec_idx_c - full_blocks) // tail_split_m)
                if is_tail_c
                else exec_idx_c
            )
            sub_m_idx = ((exec_idx_c - full_blocks) % tail_split_m) if is_tail_c else c0
            gid_c = logical_blk_c // group_size_c
            ig_c = logical_blk_c % group_size_c
            block_row = c0
            block_col = c0
            if _tiling.swizzle_dir == 1:
                fn_c = gid_c * swizzle_m
                rn_c = grid_n - fn_c
                cgn_c = swizzle_m if rn_c > swizzle_m else rn_c
                block_col = fn_c + ig_c % cgn_c
                rr_c = ig_c // cgn_c
                block_row = (grid_m - c1 - rr_c) if (gid_c % 2 == c1) else rr_c
            else:
                fm_c = gid_c * swizzle_m
                rm_c = grid_m - fm_c
                cgm_c = swizzle_m if rm_c > swizzle_m else rm_c
                block_row = fm_c + ig_c % cgm_c
                rc_c = ig_c // cgm_c
                block_col = (grid_n - c1 - rc_c) if (gid_c % 2 == c1) else rc_c

            cur_tm = sub_tm if is_tail_c else tm
            m_tile_coord = (block_row * tail_split_m + sub_m_idx) if is_tail_c else block_row

            has_next_tile = False
            n_col = c0
            n_tm = tm
            n_mc = c0
            if _tiling.cross_preload:
                next_e = exec_idx_c + bnum
                has_next_tile = next_e < exec_total
                n_is_t = do_split and (next_e >= full_blocks)
                n_lblk = (full_blocks + (next_e - full_blocks) // tail_split_m) if n_is_t else next_e
                n_sm = ((next_e - full_blocks) % tail_split_m) if n_is_t else c0
                n_gid = n_lblk // group_size_c
                n_ig = n_lblk % group_size_c
                n_br = c0
                n_col = c0
                if _tiling.swizzle_dir == 1:
                    n_fn = n_gid * swizzle_m
                    n_rn = grid_n - n_fn
                    n_cgn = swizzle_m if n_rn > swizzle_m else n_rn
                    n_col = n_fn + n_ig % n_cgn
                    n_rr = n_ig // n_cgn
                    n_br = (grid_m - c1 - n_rr) if (n_gid % 2 == c1) else n_rr
                else:
                    n_fm = n_gid * swizzle_m
                    n_rm = grid_m - n_fm
                    n_cgm = swizzle_m if n_rm > swizzle_m else n_rm
                    n_br = n_fm + n_ig % n_cgm
                    n_rc = n_ig // n_cgm
                    n_col = (grid_n - c1 - n_rc) if (n_gid % 2 == c1) else n_rc
                n_tm = sub_tm if n_is_t else tm
                n_mc = (n_br * tail_split_m + n_sm) if n_is_t else n_br

            gm_c_t = tla.tile_view(gm_c, tla.make_shape(cur_tm, tn), tla.make_coord(m_tile_coord, block_col))
            t_l0c = tla.make_tensor_like(l0c + l0c_slot * l0c_stride, gm_c_t)

            if not _tiling.cross_preload:
                gm_a_p = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, c0))
                t_l1a_p = tla.make_tensor_like(l1a, gm_a_p, tla.arch.zN)
                m_l1a0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1a_p, gm_a_p)
                m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_g0 = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, c0))
                gm_sb_g0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, block_col))
                t_l1sa_g0 = tla.make_tensor_like(l1sa, gm_sa_g0, tla.arch.zZMxScale)
                t_l1sb_g0 = tla.make_tensor_like(l1sb, gm_sb_g0, tla.arch.nNMxScale)
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1sa_g0, gm_sa_g0)
                tla.copy(t_l1sb_g0, gm_sb_g0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

            if local_iter_c >= l0c_stages:
                if l0c_slot == c0:
                    tla.wait_flag(f_l0c0_free)
                else:
                    tla.wait_flag(f_l0c1_free)

            for kk in tla.range(c0, k_tiles, c1):
                a_step = (local_iter_c * k_tiles + kk) if _tiling.cross_preload else kk
                cur = a_step % 2
                l1b_slot_c = (local_iter_c * k_tiles + kk) % credits
                sc_g = kk // scale_k_mult
                sc_sub = kk % scale_k_mult
                sc_step = (local_iter_c * sc_groups + sc_g) if _tiling.cross_preload else sc_g
                sc_slot = sc_step % 2

                if sc_sub == c0:
                    if sc_slot == c0:
                        m_l1sc0.lock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.lock(pipe=tla.pipes.MTE1)
                    if sc_g + c1 < sc_groups:
                        gm_sa_gn = tla.tile_view(
                            gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, sc_g + c1)
                        )
                        gm_sb_gn = tla.tile_view(
                            gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g + c1, block_col)
                        )
                        if sc_slot == c0:
                            t_l1sa_gn = tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn, tla.arch.zZMxScale)
                            t_l1sb_gn = tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn, tla.arch.nNMxScale)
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
                    else:
                        if _tiling.cross_preload and has_next_tile:
                            gm_sa_gn2 = tla.tile_view(gm_sa, tla.make_shape(n_tm, sk_cache), tla.make_coord(n_mc, c0))
                            gm_sb_gn2 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, n_col))
                            if sc_slot == c0:
                                t_l1sa_gn2 = tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn2, tla.arch.zZMxScale)
                                t_l1sb_gn2 = tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn2, tla.arch.nNMxScale)
                                m_l1sc1.lock(pipe=tla.pipes.MTE2)
                                tla.copy(t_l1sa_gn2, gm_sa_gn2)
                                tla.copy(t_l1sb_gn2, gm_sb_gn2)
                                m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                            else:
                                t_l1sa_gn2 = tla.make_tensor_like(l1sa, gm_sa_gn2, tla.arch.zZMxScale)
                                t_l1sb_gn2 = tla.make_tensor_like(l1sb, gm_sb_gn2, tla.arch.nNMxScale)
                                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                                tla.copy(t_l1sa_gn2, gm_sa_gn2)
                                tla.copy(t_l1sb_gn2, gm_sb_gn2)
                                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

                if kk + c1 < k_tiles:
                    gm_a_n = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk + c1))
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
                else:
                    if _tiling.cross_preload and has_next_tile:
                        gm_a_n2 = tla.tile_view(gm_a, tla.make_shape(n_tm, tk), tla.make_coord(n_mc, c0))
                        if cur == c0:
                            t_l1a_n2 = tla.make_tensor_like(l1a + l1a_stride, gm_a_n2, tla.arch.zN)
                            m_l1a1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1a_n2, gm_a_n2)
                            m_l1a1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            t_l1a_n2 = tla.make_tensor_like(l1a, gm_a_n2, tla.arch.zN)
                            m_l1a0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1a_n2, gm_a_n2)
                            m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk))
                gm_b_shape = tla.tile_view(gm_b4_shape, tla.make_shape(tk, tn), tla.make_coord(kk, block_col))
                gm_sa_gc = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, sc_g))
                gm_sb_gc = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g, block_col))
                t_l1a = tla.make_tensor_like(l1a + cur * l1a_stride, gm_a_c, tla.arch.zN)
                t_l1b = (
                    tla.make_tensor(
                        tla.recast_ptr(l1b + l1b_slot_c * l1b_stride, dtype=tla.Float8E4M3FN),
                        tla.make_layout_with_tag((tk, tn), tla.Float8E4M3FN, tla.arch.nZ),
                    )
                    if _tiling.fixed_b_layout
                    else tla.make_tensor_like(
                        tla.recast_ptr(l1b + l1b_slot_c * l1b_stride, dtype=tla.Float8E4M3FN),
                        gm_b_shape,
                        tla.arch.nZ,
                    )
                )
                t_l1sa_blk = tla.make_tensor_like(l1sa + sc_slot * l1sa_stride, gm_sa_gc, tla.arch.zZMxScale)
                t_l1sb_blk = tla.make_tensor_like(l1sb + sc_slot * l1sb_stride, gm_sb_gc, tla.arch.nNMxScale)

                if cur == c0:
                    m_l1a0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1a1.lock(pipe=tla.pipes.MTE1)
                tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=0)
                if _tiling.dual:
                    tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = ((local_iter_c * k_tiles + kk) * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(t_l1a, tla.make_shape(cur_tm, l0_tk), tla.make_coord(c0, sub_k))
                    t_l1b_sub = tla.tile_view(t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0))
                    t_l1sa_sub = tla.tile_view(
                        t_l1sa_blk,
                        tla.make_shape(cur_tm, l0_sk),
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
                if _tiling.dual:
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

            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            if exec_idx_c + l0c_stages * bnum < exec_total:
                if l0c_slot == c0:
                    tla.set_flag(f_l0c0_free)
                else:
                    tla.set_flag(f_l0c1_free)


@tla.kernel
def w4a8_mx_matmul_bias_kernel(
    gm_a: tla.Tensor,
    gm_b4_zn: tla.Tensor,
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
    tail_split_m = _tiling.tail_split_m
    l0c_stages = _tiling.l0c_stages
    ub_stages = _tiling.ub_stages
    static_n = _tiling.static_n
    static_k = _tiling.static_k

    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    sk_cache = sk * scale_k_mult
    sub_tm = tm // tail_split_m

    m = gm_a.origin_shape[0]
    n = static_n if static_n > 0 else gm_b4_shape.origin_shape[1]
    k_dim = static_k if static_k > 0 else gm_a.origin_shape[1]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n
    k_tiles = (k_dim + tk - 1) // tk
    sc_groups = (k_tiles + scale_k_mult - 1) // scale_k_mult
    c0 = 0
    c1 = 1

    bnum = tla.arch.block_num()
    bidx = tla.arch.block_idx()
    tail_blocks = total_blocks % bnum
    full_blocks = total_blocks - tail_blocks
    do_split = (tail_split_m > 1) and (tail_blocks > 0) and (tail_blocks * tail_split_m <= bnum)
    exec_total = (full_blocks + tail_blocks * tail_split_m) if do_split else total_blocks

    ks = 2 if dual else 1
    kn = tk // ks
    kn_c0 = kn // 32
    tn_b4_bytes = tn * 16
    fp4_tile_bytes = tn * kn // 2
    fp8_tile_bytes = tn * kn
    n_wide_iters = fp4_tile_bytes // 256
    n_wide_pairs = fp4_tile_bytes // 512
    use_unroll2 = (fp4_tile_bytes % 512) == 0

    l1a_stride = tm * tk
    l1sa_stride = tm * sk_cache
    l1sb_stride = sk_cache * tn
    l1b_stride = tk * tn
    l0a_stride = tm * l0_tk
    l0b_stride = l0_tk * tn
    l0c_stride = tm * tn

    ub_b4 = tla.allocate(ub_stages * fp4_tile_bytes, tla.Int8, tla.AddressSpace.ub, 256)
    ub_b8 = tla.allocate(ub_stages * fp8_tile_bytes, tla.Int8, tla.AddressSpace.ub, 256)

    l1a = tla.allocate(2 * l1a_stride, tla.Float8E4M3FN, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(credits * l1b_stride, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(2 * l1sa_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(2 * l0a_stride, tla.Float8E4M3FN, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_stride, tla.Float8E4M3FN, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(l0c_stages * l0c_stride, tla.Float32, tla.AddressSpace.l0c, 1024)
    l1_bias = tla.allocate(tn, tla.Float32, tla.AddressSpace.l1, 512)
    l0_bias = tla.allocate(tn, tla.Float32, tla.AddressSpace.biasbuf, 512)

    m_l1a0 = tla.mutex("l1a0", id=0)
    m_l1a1 = tla.mutex("l1a1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_bias_l1 = tla.mutex("bias_l1", id=4)
    m_l1sc0 = tla.mutex("l1sc0", id=5)
    m_l1sc1 = tla.mutex("l1sc1", id=6)
    m_bias_l0 = tla.mutex("bias_l0", id=7)
    f_l0c0_free = tla.flag("l0c0_free", tla.pipes.FIX, tla.pipes.CUBE)
    f_l0c1_free = tla.flag("l0c1_free", tla.pipes.FIX, tla.pipes.CUBE)

    m_ub4_0 = tla.mutex("ub4_0", id=8)
    m_ub4_1 = tla.mutex("ub4_1", id=9)
    m_ub4_2 = tla.mutex("ub4_2", id=10)
    m_ub4_3 = tla.mutex("ub4_3", id=11)
    m_ub8_0 = tla.mutex("ub8_0", id=12)
    m_ub8_1 = tla.mutex("ub8_1", id=13)
    m_ub8_2 = tla.mutex("ub8_2", id=14)
    m_ub8_3 = tla.mutex("ub8_3", id=15)

    m_ub4_0b = tla.mutex("ub4_0b", id=16)
    m_ub4_1b = tla.mutex("ub4_1b", id=17)
    m_ub4_2b = tla.mutex("ub4_2b", id=18)
    m_ub4_3b = tla.mutex("ub4_3b", id=19)
    m_ub8_0b = tla.mutex("ub8_0b", id=20)
    m_ub8_1b = tla.mutex("ub8_1b", id=21)
    m_ub8_2b = tla.mutex("ub8_2b", id=22)
    m_ub8_3b = tla.mutex("ub8_3b", id=23)

    l1b_full = tla.cross_flag("l1b_full", mode=4)
    l1b_free = tla.cross_flag("l1b_free", mode=4)

    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            for exec_idx in tla.range(bidx, exec_total, bnum):
                local_iter = (exec_idx - bidx) // bnum
                is_tail = do_split and (exec_idx >= full_blocks)
                logical_blk = (
                    (full_blocks + (exec_idx - full_blocks) // tail_split_m)
                    if is_tail
                    else exec_idx
                )
                block_col = c0
                if _tiling.swizzle_dir == 1:
                    gs = swizzle_m * grid_m
                    gid = logical_blk // gs
                    fn_ = gid * swizzle_m
                    rn = grid_n - fn_
                    cgn = swizzle_m if rn > swizzle_m else rn
                    ig = logical_blk % gs
                    block_col = fn_ + ig % cgn
                else:
                    gs = swizzle_m * grid_n
                    gid = logical_blk // gs
                    fm = gid * swizzle_m
                    rm = grid_m - fm
                    cgm = swizzle_m if rm > swizzle_m else rm
                    ig = logical_blk % gs
                    rc = ig // cgm
                    block_col = (grid_n - c1 - rc) if (gid % 2 == c1) else rc
                for kk in tla.range(c0, k_tiles, c1):
                    step = local_iter * k_tiles + kk
                    st = step % ub_stages
                    l1b_slot = step % credits
                    b4_ptr = ub_b4 + st * fp4_tile_bytes
                    b8_ptr = ub_b8 + st * fp8_tile_bytes
                    gm_b_t = tla.tile_view(
                        gm_b4_zn,
                        tla.make_shape(kn_c0, tn_b4_bytes),
                        tla.make_coord(kk * ks + 0, block_col),
                    )
                    t_ub_b4 = tla.make_tensor(
                        b4_ptr,
                        tla.make_layout(
                            tla.make_shape(kn_c0, tn_b4_bytes),
                            tla.make_stride(tn_b4_bytes, 1),
                            origin_shape=(
                                tla.make_shape(gm_b_t.origin_shape[0], gm_b_t.origin_shape[1])
                                if _tiling.fixed_b_layout
                                else tla.make_shape(kn_c0, tn_b4_bytes)
                            ),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.MTE2)
                    elif st == 1:
                        m_ub4_1.lock(pipe=tla.pipes.MTE2)
                    elif st == 2:
                        m_ub4_2.lock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_3.lock(pipe=tla.pipes.MTE2)
                    tla.copy(t_ub_b4, gm_b_t)
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.MTE2)
                    elif st == 1:
                        m_ub4_1.unlock(pipe=tla.pipes.MTE2)
                    elif st == 2:
                        m_ub4_2.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_ub4_3.unlock(pipe=tla.pipes.MTE2)

                    t_v_in = tla.make_tensor(
                        b4_ptr, tla.make_layout(tla.make_shape(fp4_tile_bytes), tla.make_stride(1))
                    )
                    t_v_out = tla.make_tensor(
                        b8_ptr, tla.make_layout(tla.make_shape(fp8_tile_bytes), tla.make_stride(1))
                    )
                    if st == 0:
                        m_ub4_0.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.lock(pipe=tla.pipes.VECTOR)
                    elif st == 1:
                        m_ub4_1.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.lock(pipe=tla.pipes.VECTOR)
                    elif st == 2:
                        m_ub4_2.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_2.lock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_3.lock(pipe=tla.pipes.VECTOR)
                        m_ub8_3.lock(pipe=tla.pipes.VECTOR)
                    with tla.vec.func(mode="simd"):
                        mask_9c = tla.full(-100, dtype=tla.Int8)
                        if use_unroll2:
                            for p in tla.range(n_wide_pairs):
                                w0 = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(p * 2)).load()
                                w1 = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(p * 2 + 1)).load()
                                hi0 = tla.bitwise_and(tla.shift_right(w0, 2), mask_9c)
                                lo0 = tla.bitwise_and(tla.shift_right(tla.shift_left(w0, 4), 2), mask_9c)
                                hi1 = tla.bitwise_and(tla.shift_right(w1, 2), mask_9c)
                                lo1 = tla.bitwise_and(tla.shift_right(tla.shift_left(w1, 4), 2), mask_9c)
                                o0, o1 = tla.interleave(lo0, hi0)
                                o2, o3 = tla.interleave(lo1, hi1)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4)).store(o0)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4 + 1)).store(o1)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4 + 2)).store(o2)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(p * 4 + 3)).store(o3)
                        else:
                            for vi_idx in tla.range(n_wide_iters):
                                w = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(vi_idx)).load()
                                w_hi = tla.bitwise_and(tla.shift_right(w, 2), mask_9c)
                                w_lo = tla.bitwise_and(tla.shift_right(tla.shift_left(w, 4), 2), mask_9c)
                                o0, o1 = tla.interleave(w_lo, w_hi)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(vi_idx * 2)).store(o0)
                                tla.tile_view(t_v_out, tla.make_shape(256), tla.make_coord(vi_idx * 2 + 1)).store(o1)
                    if st == 0:
                        m_ub4_0.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_0.unlock(pipe=tla.pipes.VECTOR)
                    elif st == 1:
                        m_ub4_1.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_1.unlock(pipe=tla.pipes.VECTOR)
                    elif st == 2:
                        m_ub4_2.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_2.unlock(pipe=tla.pipes.VECTOR)
                    else:
                        m_ub4_3.unlock(pipe=tla.pipes.VECTOR)
                        m_ub8_3.unlock(pipe=tla.pipes.VECTOR)

                    t_ub_b8_zn = tla.make_tensor(
                        b8_ptr, tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN)
                    )
                    t_l1b_zn = tla.make_tensor(
                        l1b + l1b_slot * l1b_stride,
                        tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN),
                    )
                    if st == 0:
                        m_ub8_0.lock(pipe=tla.pipes.MTE3)
                    elif st == 1:
                        m_ub8_1.lock(pipe=tla.pipes.MTE3)
                    elif st == 2:
                        m_ub8_2.lock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_3.lock(pipe=tla.pipes.MTE3)
                    tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(t_l1b_zn, t_ub_b8_zn)
                    tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=0)
                    if st == 0:
                        m_ub8_0.unlock(pipe=tla.pipes.MTE3)
                    elif st == 1:
                        m_ub8_1.unlock(pipe=tla.pipes.MTE3)
                    elif st == 2:
                        m_ub8_2.unlock(pipe=tla.pipes.MTE3)
                    else:
                        m_ub8_3.unlock(pipe=tla.pipes.MTE3)

        if _tiling.dual:
            if tla.arch.sub_block_idx() == 1:
                for exec_idx_b in tla.range(bidx, exec_total, bnum):
                    local_iter_b = (exec_idx_b - bidx) // bnum
                    is_tail_b = do_split and (exec_idx_b >= full_blocks)
                    logical_blk_b = (
                        (full_blocks + (exec_idx_b - full_blocks) // tail_split_m)
                        if is_tail_b
                        else exec_idx_b
                    )
                    block_col_b = c0
                    if _tiling.swizzle_dir == 1:
                        gs_b = swizzle_m * grid_m
                        gid_b = logical_blk_b // gs_b
                        fn_b = gid_b * swizzle_m
                        rn_b = grid_n - fn_b
                        cgn_b = swizzle_m if rn_b > swizzle_m else rn_b
                        ig_b = logical_blk_b % gs_b
                        block_col_b = fn_b + ig_b % cgn_b
                    else:
                        gs_b = swizzle_m * grid_n
                        gid_b = logical_blk_b // gs_b
                        fm_b = gid_b * swizzle_m
                        rm_b = grid_m - fm_b
                        cgm_b = swizzle_m if rm_b > swizzle_m else rm_b
                        ig_b = logical_blk_b % gs_b
                        rc_b = ig_b // cgm_b
                        block_col_b = (grid_n - c1 - rc_b) if (gid_b % 2 == c1) else rc_b
                    for kk_b in tla.range(c0, k_tiles, c1):
                        step_b = local_iter_b * k_tiles + kk_b
                        st_b = step_b % ub_stages
                        l1b_slot_b = step_b % credits
                        b4_ptr_b = ub_b4 + st_b * fp4_tile_bytes
                        b8_ptr_b = ub_b8 + st_b * fp8_tile_bytes
                        gm_b_t_b = tla.tile_view(
                            gm_b4_zn,
                            tla.make_shape(kn_c0, tn_b4_bytes),
                            tla.make_coord(kk_b * ks + 1, block_col_b),
                        )
                        t_ub_b4_b = tla.make_tensor(
                            b4_ptr_b,
                            tla.make_layout(
                                tla.make_shape(kn_c0, tn_b4_bytes),
                                tla.make_stride(tn_b4_bytes, 1),
                                origin_shape=(
                                    tla.make_shape(gm_b_t_b.origin_shape[0], gm_b_t_b.origin_shape[1])
                                    if _tiling.fixed_b_layout
                                    else tla.make_shape(kn_c0, tn_b4_bytes)
                                ),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.MTE2)
                        elif st_b == 1:
                            m_ub4_1b.lock(pipe=tla.pipes.MTE2)
                        elif st_b == 2:
                            m_ub4_2b.lock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_3b.lock(pipe=tla.pipes.MTE2)
                        tla.copy(t_ub_b4_b, gm_b_t_b)
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.MTE2)
                        elif st_b == 1:
                            m_ub4_1b.unlock(pipe=tla.pipes.MTE2)
                        elif st_b == 2:
                            m_ub4_2b.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_ub4_3b.unlock(pipe=tla.pipes.MTE2)

                        t_v_in_b = tla.make_tensor(
                            b4_ptr_b, tla.make_layout(tla.make_shape(fp4_tile_bytes), tla.make_stride(1))
                        )
                        t_v_out_b = tla.make_tensor(
                            b8_ptr_b, tla.make_layout(tla.make_shape(fp8_tile_bytes), tla.make_stride(1))
                        )
                        if st_b == 0:
                            m_ub4_0b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.lock(pipe=tla.pipes.VECTOR)
                        elif st_b == 1:
                            m_ub4_1b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.lock(pipe=tla.pipes.VECTOR)
                        elif st_b == 2:
                            m_ub4_2b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_2b.lock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_3b.lock(pipe=tla.pipes.VECTOR)
                            m_ub8_3b.lock(pipe=tla.pipes.VECTOR)
                        with tla.vec.func(mode="simd"):
                            mask_9c_b = tla.full(-100, dtype=tla.Int8)
                            if use_unroll2:
                                for p_b in tla.range(n_wide_pairs):
                                    w0_b = tla.tile_view(t_v_in_b, tla.make_shape(256), tla.make_coord(p_b * 2)).load()
                                    w1_b = tla.tile_view(t_v_in_b, tla.make_shape(256), tla.make_coord(p_b * 2 + 1)).load()
                                    hi0_b = tla.bitwise_and(tla.shift_right(w0_b, 2), mask_9c_b)
                                    lo0_b = tla.bitwise_and(tla.shift_right(tla.shift_left(w0_b, 4), 2), mask_9c_b)
                                    hi1_b = tla.bitwise_and(tla.shift_right(w1_b, 2), mask_9c_b)
                                    lo1_b = tla.bitwise_and(tla.shift_right(tla.shift_left(w1_b, 4), 2), mask_9c_b)
                                    o0_b, o1_b = tla.interleave(lo0_b, hi0_b)
                                    o2_b, o3_b = tla.interleave(lo1_b, hi1_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4)).store(o0_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4 + 1)).store(o1_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4 + 2)).store(o2_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(p_b * 4 + 3)).store(o3_b)
                            else:
                                for vi_idx_b in tla.range(n_wide_iters):
                                    w_b = tla.tile_view(t_v_in_b, tla.make_shape(256), tla.make_coord(vi_idx_b)).load()
                                    w_hi_b = tla.bitwise_and(tla.shift_right(w_b, 2), mask_9c_b)
                                    w_lo_b = tla.bitwise_and(tla.shift_right(tla.shift_left(w_b, 4), 2), mask_9c_b)
                                    o0_b, o1_b = tla.interleave(w_lo_b, w_hi_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(vi_idx_b * 2)).store(o0_b)
                                    tla.tile_view(t_v_out_b, tla.make_shape(256), tla.make_coord(vi_idx_b * 2 + 1)).store(o1_b)
                        if st_b == 0:
                            m_ub4_0b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_0b.unlock(pipe=tla.pipes.VECTOR)
                        elif st_b == 1:
                            m_ub4_1b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_1b.unlock(pipe=tla.pipes.VECTOR)
                        elif st_b == 2:
                            m_ub4_2b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_2b.unlock(pipe=tla.pipes.VECTOR)
                        else:
                            m_ub4_3b.unlock(pipe=tla.pipes.VECTOR)
                            m_ub8_3b.unlock(pipe=tla.pipes.VECTOR)

                        t_ub_b8_zn_b = tla.make_tensor(
                            b8_ptr_b, tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN)
                        )
                        t_l1b_zn_b = tla.make_tensor(
                            l1b + l1b_slot_b * l1b_stride + tn * kn,
                            tla.make_layout_with_tag((tn, kn), tla.Int8, tla.arch.zN),
                        )
                        if st_b == 0:
                            m_ub8_0b.lock(pipe=tla.pipes.MTE3)
                        elif st_b == 1:
                            m_ub8_1b.lock(pipe=tla.pipes.MTE3)
                        elif st_b == 2:
                            m_ub8_2b.lock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_3b.lock(pipe=tla.pipes.MTE3)
                        tla.cross_core_wait_flag(l1b_free, tla.pipes.MTE3, aiv_id=1)
                        tla.copy(t_l1b_zn_b, t_ub_b8_zn_b)
                        tla.cross_core_set_flag(l1b_full, tla.pipes.MTE3, aiv_id=1)
                        if st_b == 0:
                            m_ub8_0b.unlock(pipe=tla.pipes.MTE3)
                        elif st_b == 1:
                            m_ub8_1b.unlock(pipe=tla.pipes.MTE3)
                        elif st_b == 2:
                            m_ub8_2b.unlock(pipe=tla.pipes.MTE3)
                        else:
                            m_ub8_3b.unlock(pipe=tla.pipes.MTE3)

    with tla.cube():
        for _ in tla.range(0, credits, 1):
            tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
            if _tiling.dual:
                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=1)

        group_size_c = (swizzle_m * grid_m) if _tiling.swizzle_dir == 1 else (swizzle_m * grid_n)

        if _tiling.cross_preload:
            if bidx < exec_total:
                is_t0 = do_split and (bidx >= full_blocks)
                lblk0 = (full_blocks + (bidx - full_blocks) // tail_split_m) if is_t0 else bidx
                sm0 = ((bidx - full_blocks) % tail_split_m) if is_t0 else c0
                gid0 = lblk0 // group_size_c
                ig0 = lblk0 % group_size_c
                br0 = c0
                col0 = c0
                if _tiling.swizzle_dir == 1:
                    fn0 = gid0 * swizzle_m
                    rn0 = grid_n - fn0
                    cgn0 = swizzle_m if rn0 > swizzle_m else rn0
                    col0 = fn0 + ig0 % cgn0
                    rr0 = ig0 // cgn0
                    br0 = (grid_m - c1 - rr0) if (gid0 % 2 == c1) else rr0
                else:
                    fm0 = gid0 * swizzle_m
                    rm0 = grid_m - fm0
                    cgm0 = swizzle_m if rm0 > swizzle_m else rm0
                    br0 = fm0 + ig0 % cgm0
                    rc0 = ig0 // cgm0
                    col0 = (grid_n - c1 - rc0) if (gid0 % 2 == c1) else rc0
                tm0 = sub_tm if is_t0 else tm
                mc0 = (br0 * tail_split_m + sm0) if is_t0 else br0

                gm_a_p0 = tla.tile_view(gm_a, tla.make_shape(tm0, tk), tla.make_coord(mc0, c0))
                t_l1a_p0 = tla.make_tensor_like(l1a, gm_a_p0, tla.arch.zN)
                m_l1a0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1a_p0, gm_a_p0)
                m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_p0 = tla.tile_view(gm_sa, tla.make_shape(tm0, sk_cache), tla.make_coord(mc0, c0))
                gm_sb_p0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, col0))
                t_l1sa_p0 = tla.make_tensor_like(l1sa, gm_sa_p0, tla.arch.zZMxScale)
                t_l1sb_p0 = tla.make_tensor_like(l1sb, gm_sb_p0, tla.arch.nNMxScale)
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1sa_p0, gm_sa_p0)
                tla.copy(t_l1sb_p0, gm_sb_p0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

        for exec_idx_c in tla.range(bidx, exec_total, bnum):
            local_iter_c = (exec_idx_c - bidx) // bnum
            l0c_slot = local_iter_c % l0c_stages
            is_tail_c = do_split and (exec_idx_c >= full_blocks)
            logical_blk_c = (
                (full_blocks + (exec_idx_c - full_blocks) // tail_split_m)
                if is_tail_c
                else exec_idx_c
            )
            sub_m_idx = ((exec_idx_c - full_blocks) % tail_split_m) if is_tail_c else c0
            gid_c = logical_blk_c // group_size_c
            ig_c = logical_blk_c % group_size_c
            block_row = c0
            block_col = c0
            if _tiling.swizzle_dir == 1:
                fn_c = gid_c * swizzle_m
                rn_c = grid_n - fn_c
                cgn_c = swizzle_m if rn_c > swizzle_m else rn_c
                block_col = fn_c + ig_c % cgn_c
                rr_c = ig_c // cgn_c
                block_row = (grid_m - c1 - rr_c) if (gid_c % 2 == c1) else rr_c
            else:
                fm_c = gid_c * swizzle_m
                rm_c = grid_m - fm_c
                cgm_c = swizzle_m if rm_c > swizzle_m else rm_c
                block_row = fm_c + ig_c % cgm_c
                rc_c = ig_c // cgm_c
                block_col = (grid_n - c1 - rc_c) if (gid_c % 2 == c1) else rc_c

            cur_tm = sub_tm if is_tail_c else tm
            m_tile_coord = (block_row * tail_split_m + sub_m_idx) if is_tail_c else block_row

            has_next_tile = False
            n_col = c0
            n_tm = tm
            n_mc = c0
            if _tiling.cross_preload:
                next_e = exec_idx_c + bnum
                has_next_tile = next_e < exec_total
                n_is_t = do_split and (next_e >= full_blocks)
                n_lblk = (full_blocks + (next_e - full_blocks) // tail_split_m) if n_is_t else next_e
                n_sm = ((next_e - full_blocks) % tail_split_m) if n_is_t else c0
                n_gid = n_lblk // group_size_c
                n_ig = n_lblk % group_size_c
                n_br = c0
                n_col = c0
                if _tiling.swizzle_dir == 1:
                    n_fn = n_gid * swizzle_m
                    n_rn = grid_n - n_fn
                    n_cgn = swizzle_m if n_rn > swizzle_m else n_rn
                    n_col = n_fn + n_ig % n_cgn
                    n_rr = n_ig // n_cgn
                    n_br = (grid_m - c1 - n_rr) if (n_gid % 2 == c1) else n_rr
                else:
                    n_fm = n_gid * swizzle_m
                    n_rm = grid_m - n_fm
                    n_cgm = swizzle_m if n_rm > swizzle_m else n_rm
                    n_br = n_fm + n_ig % n_cgm
                    n_rc = n_ig // n_cgm
                    n_col = (grid_n - c1 - n_rc) if (n_gid % 2 == c1) else n_rc
                n_tm = sub_tm if n_is_t else tm
                n_mc = (n_br * tail_split_m + n_sm) if n_is_t else n_br

            gm_c_t = tla.tile_view(gm_c, tla.make_shape(cur_tm, tn), tla.make_coord(m_tile_coord, block_col))
            t_l0c = tla.make_tensor_like(l0c + l0c_slot * l0c_stride, gm_c_t)
            gm_bias_t = tla.tile_view(gm_bias, tla.make_shape(tn), tla.make_coord(block_col))
            t_l1_bias = tla.make_tensor_like(l1_bias, gm_bias_t, tla.arch.VectorLayout)
            t_l0_bias = tla.make_tensor_like(l0_bias, t_l1_bias, tla.arch.VectorLayout)

            m_bias_l1.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1_bias, gm_bias_t)
            m_bias_l1.unlock(pipe=tla.pipes.MTE2)

            if not _tiling.cross_preload:
                gm_a_p = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, c0))
                t_l1a_p = tla.make_tensor_like(l1a, gm_a_p, tla.arch.zN)
                m_l1a0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1a_p, gm_a_p)
                m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_g0 = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, c0))
                gm_sb_g0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, block_col))
                t_l1sa_g0 = tla.make_tensor_like(l1sa, gm_sa_g0, tla.arch.zZMxScale)
                t_l1sb_g0 = tla.make_tensor_like(l1sb, gm_sb_g0, tla.arch.nNMxScale)
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_l1sa_g0, gm_sa_g0)
                tla.copy(t_l1sb_g0, gm_sb_g0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

            if local_iter_c >= l0c_stages:
                if l0c_slot == c0:
                    tla.wait_flag(f_l0c0_free)
                else:
                    tla.wait_flag(f_l0c1_free)

            m_bias_l1.lock(pipe=tla.pipes.MTE1)
            m_bias_l0.lock(pipe=tla.pipes.MTE1)
            tla.copy(t_l0_bias, t_l1_bias)
            m_bias_l1.unlock(pipe=tla.pipes.MTE1)
            m_bias_l0.unlock(pipe=tla.pipes.MTE1)

            for kk in tla.range(c0, k_tiles, c1):
                a_step = (local_iter_c * k_tiles + kk) if _tiling.cross_preload else kk
                cur = a_step % 2
                l1b_slot_c = (local_iter_c * k_tiles + kk) % credits
                sc_g = kk // scale_k_mult
                sc_sub = kk % scale_k_mult
                sc_step = (local_iter_c * sc_groups + sc_g) if _tiling.cross_preload else sc_g
                sc_slot = sc_step % 2

                if sc_sub == c0:
                    if sc_slot == c0:
                        m_l1sc0.lock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.lock(pipe=tla.pipes.MTE1)
                    if sc_g + c1 < sc_groups:
                        gm_sa_gn = tla.tile_view(
                            gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, sc_g + c1)
                        )
                        gm_sb_gn = tla.tile_view(
                            gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g + c1, block_col)
                        )
                        if sc_slot == c0:
                            t_l1sa_gn = tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn, tla.arch.zZMxScale)
                            t_l1sb_gn = tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn, tla.arch.nNMxScale)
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
                    else:
                        if _tiling.cross_preload and has_next_tile:
                            gm_sa_gn2 = tla.tile_view(gm_sa, tla.make_shape(n_tm, sk_cache), tla.make_coord(n_mc, c0))
                            gm_sb_gn2 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, n_col))
                            if sc_slot == c0:
                                t_l1sa_gn2 = tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn2, tla.arch.zZMxScale)
                                t_l1sb_gn2 = tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn2, tla.arch.nNMxScale)
                                m_l1sc1.lock(pipe=tla.pipes.MTE2)
                                tla.copy(t_l1sa_gn2, gm_sa_gn2)
                                tla.copy(t_l1sb_gn2, gm_sb_gn2)
                                m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                            else:
                                t_l1sa_gn2 = tla.make_tensor_like(l1sa, gm_sa_gn2, tla.arch.zZMxScale)
                                t_l1sb_gn2 = tla.make_tensor_like(l1sb, gm_sb_gn2, tla.arch.nNMxScale)
                                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                                tla.copy(t_l1sa_gn2, gm_sa_gn2)
                                tla.copy(t_l1sb_gn2, gm_sb_gn2)
                                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

                if kk + c1 < k_tiles:
                    gm_a_n = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk + c1))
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
                else:
                    if _tiling.cross_preload and has_next_tile:
                        gm_a_n2 = tla.tile_view(gm_a, tla.make_shape(n_tm, tk), tla.make_coord(n_mc, c0))
                        if cur == c0:
                            t_l1a_n2 = tla.make_tensor_like(l1a + l1a_stride, gm_a_n2, tla.arch.zN)
                            m_l1a1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1a_n2, gm_a_n2)
                            m_l1a1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            t_l1a_n2 = tla.make_tensor_like(l1a, gm_a_n2, tla.arch.zN)
                            m_l1a0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(t_l1a_n2, gm_a_n2)
                            m_l1a0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk))
                gm_b_shape = tla.tile_view(gm_b4_shape, tla.make_shape(tk, tn), tla.make_coord(kk, block_col))
                gm_sa_gc = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, sc_g))
                gm_sb_gc = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g, block_col))
                t_l1a = tla.make_tensor_like(l1a + cur * l1a_stride, gm_a_c, tla.arch.zN)
                t_l1b = (
                    tla.make_tensor(
                        tla.recast_ptr(l1b + l1b_slot_c * l1b_stride, dtype=tla.Float8E4M3FN),
                        tla.make_layout_with_tag((tk, tn), tla.Float8E4M3FN, tla.arch.nZ),
                    )
                    if _tiling.fixed_b_layout
                    else tla.make_tensor_like(
                        tla.recast_ptr(l1b + l1b_slot_c * l1b_stride, dtype=tla.Float8E4M3FN),
                        gm_b_shape,
                        tla.arch.nZ,
                    )
                )
                t_l1sa_blk = tla.make_tensor_like(l1sa + sc_slot * l1sa_stride, gm_sa_gc, tla.arch.zZMxScale)
                t_l1sb_blk = tla.make_tensor_like(l1sb + sc_slot * l1sb_stride, gm_sb_gc, tla.arch.nNMxScale)

                if cur == c0:
                    m_l1a0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1a1.lock(pipe=tla.pipes.MTE1)
                tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=0)
                if _tiling.dual:
                    tla.cross_core_wait_flag(l1b_full, tla.pipes.MTE1, aiv_id=1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = ((local_iter_c * k_tiles + kk) * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(t_l1a, tla.make_shape(cur_tm, l0_tk), tla.make_coord(c0, sub_k))
                    t_l1b_sub = tla.tile_view(t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0))
                    t_l1sa_sub = tla.tile_view(
                        t_l1sa_blk,
                        tla.make_shape(cur_tm, l0_sk),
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
                    is_first = (kk == c0) and (sub_k == c0)
                    is_last = (kk == k_tiles - c1) and (sub_k == n_l0_k - c1)
                    unit_flag = 3 if is_last else 2
                    if is_first:
                        m_bias_l0.lock(pipe=tla.pipes.CUBE)
                        tla.mmad_mx(t_l0c, t_l0a, t_l0b, bias=t_l0_bias, init_c=False, unit_flag=unit_flag)
                        m_bias_l0.unlock(pipe=tla.pipes.CUBE)
                    else:
                        tla.mmad_mx(t_l0c, t_l0a, t_l0b, init_c=False, unit_flag=unit_flag)
                    if l0_slot == c0:
                        m_l0_0.unlock(pipe=tla.pipes.CUBE)
                    else:
                        m_l0_1.unlock(pipe=tla.pipes.CUBE)

                tla.cross_core_set_flag(l1b_free, tla.pipes.MTE1, aiv_id=0)
                if _tiling.dual:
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

            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            if exec_idx_c + l0c_stages * bnum < exec_total:
                if l0c_slot == c0:
                    tla.set_flag(f_l0c0_free)
                else:
                    tla.set_flag(f_l0c1_free)
