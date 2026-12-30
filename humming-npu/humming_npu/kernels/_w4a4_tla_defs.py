"""CATLASS Python TLA kernel definitions for Ascend 950 W4A4 MXFP4 GEMM.

Pure-Cube (`vec = 0`) microscaled FP4 E2M1 x FP4 E2M1 (E8M0 `gs=32`) kernels:
- Consumes offline `nZ` fractal FP4 weights via `GM(nZ) -> L1(nZ)` bulk DMA
  (`REGISTER_GM_TO_L1(nZ, nZ, float4_e2m1x2_t)`), bypassing CANN 9.2.1's
  `npu_format_cast` FP4 FRACTAL_NZ limitation.
- Uses byte-denominated `tla.Int8` L1/L0 buffers with `tla.recast_ptr(..., tla.Float4E2M1)`
  for exact sub-byte FP4 double-buffer slot addressing.
- Pure bidirectional hardware `unit_flag=3` on single-L0C `256x256` tiles (`use_fix_flag=0`)
  and dual-L0C Ping-Pong (`l0c_stages=2`) on smaller tiles (`128x256`, `256x128`).
- Cross-tile MTE2 preload (`cross_preload=1` on Prefill, `0` on single-wave Decode),
  M/N-group L2 swizzle (`swizzle_dir`), compact M-TailSplit (`tail_split_m`),
  static `(N, K)` constexpr folding, and hardware `biasbuf` (C2) 1D FP32 bias fusion.

Kept in a dedicated top-level module so `inspect.getsource` succeeds cleanly for
CATLASS AST lowering across multi-thread and multi-process cold starts.
"""

from __future__ import annotations

from dataclasses import dataclass

import catlass.tla as tla

MX_SCALE_GROUP_NUM = 32


@dataclass(frozen=True)
class W4A4Tiling:
    tm: tla.Constexpr[int] = 256
    tn: tla.Constexpr[int] = 256
    tk: tla.Constexpr[int] = 512
    l0_tk: tla.Constexpr[int] = 256
    swizzle_m: tla.Constexpr[int] = 8
    swizzle_dir: tla.Constexpr[int] = 0
    scale_k_mult: tla.Constexpr[int] = 8
    tail_split_m: tla.Constexpr[int] = 1
    l0c_stages: tla.Constexpr[int] = 1
    cross_preload: tla.Constexpr[int] = 1
    use_fix_flag: tla.Constexpr[int] = 0
    static_n: tla.Constexpr[int] = 0
    static_k: tla.Constexpr[int] = 0


@tla.kernel
def w4a4_mx_matmul_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _t: tla.Constexpr[W4A4Tiling],
) -> None:
    """Pure-Cube W4A4 MXFP4 (no bias): offline nZ weight + Int8-recast DB + bidirectional unit_flag=3."""
    tm = _t.tm
    tn = _t.tn
    tk = _t.tk
    l0_tk = _t.l0_tk
    swizzle_m = _t.swizzle_m
    scale_k_mult = _t.scale_k_mult
    tail_split_m = _t.tail_split_m
    l0c_stages = _t.l0c_stages
    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    sk_cache = sk * scale_k_mult
    sub_tm = tm // tail_split_m

    m = gm_a.origin_shape[0]
    n = _t.static_n if _t.static_n > 0 else gm_b.origin_shape[1]
    k_dim = _t.static_k if _t.static_k > 0 else gm_a.origin_shape[1]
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

    l1a_bytes = tm * tk // 2
    l1b_bytes = tk * tn // 2
    l1sa_stride = tm * sk_cache
    l1sb_stride = sk_cache * tn
    l0a_bytes = tm * l0_tk // 2
    l0b_bytes = l0_tk * tn // 2
    l0c_stride = tm * tn

    l1a = tla.allocate(2 * l1a_bytes, tla.Int8, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(2 * l1b_bytes, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(2 * l1sa_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(2 * l0a_bytes, tla.Int8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_bytes, tla.Int8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(l0c_stages * l0c_stride, tla.Float32, tla.AddressSpace.l0c, 1024)

    m_l1ab0 = tla.mutex("l1ab0", id=0)
    m_l1ab1 = tla.mutex("l1ab1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_l1sc0 = tla.mutex("l1sc0", id=5)
    m_l1sc1 = tla.mutex("l1sc1", id=6)
    f_l0c0 = tla.flag("l0c0", tla.pipes.FIX, tla.pipes.CUBE)
    f_l0c1 = tla.flag("l0c1", tla.pipes.FIX, tla.pipes.CUBE)

    with tla.cube():
        group_size_c = (swizzle_m * grid_m) if _t.swizzle_dir == 1 else (swizzle_m * grid_n)

        if _t.cross_preload:
            if bidx < exec_total:
                is_t0 = do_split and (bidx >= full_blocks)
                lblk0 = (full_blocks + (bidx - full_blocks) // tail_split_m) if is_t0 else bidx
                sm0 = ((bidx - full_blocks) % tail_split_m) if is_t0 else c0
                gid0 = lblk0 // group_size_c
                ig0 = lblk0 % group_size_c
                br0 = c0
                col0 = c0
                if _t.swizzle_dir == 1:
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
                gm_b_p0 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, col0))
                m_l1ab0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_p0, tla.arch.zN), gm_a_p0)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_p0, tla.arch.nZ), gm_b_p0)
                m_l1ab0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_p0 = tla.tile_view(gm_sa, tla.make_shape(tm0, sk_cache), tla.make_coord(mc0, c0))
                gm_sb_p0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, col0))
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(l1sa, gm_sa_p0, tla.arch.zZMxScale), gm_sa_p0)
                tla.copy(tla.make_tensor_like(l1sb, gm_sb_p0, tla.arch.nNMxScale), gm_sb_p0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

        for exec_idx_c in tla.range(bidx, exec_total, bnum):
            local_iter_c = (exec_idx_c - bidx) // bnum
            l0c_slot = local_iter_c % l0c_stages
            is_tail_c = do_split and (exec_idx_c >= full_blocks)
            logical_blk_c = (full_blocks + (exec_idx_c - full_blocks) // tail_split_m) if is_tail_c else exec_idx_c
            sub_m_idx = ((exec_idx_c - full_blocks) % tail_split_m) if is_tail_c else c0
            gid_c = logical_blk_c // group_size_c
            ig_c = logical_blk_c % group_size_c
            block_row = c0
            block_col = c0
            if _t.swizzle_dir == 1:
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
            n_tm = tm
            n_mc = c0
            n_col = c0
            if _t.cross_preload:
                next_e = exec_idx_c + bnum
                has_next_tile = next_e < exec_total
                n_is_t = do_split and (next_e >= full_blocks)
                n_lblk = (full_blocks + (next_e - full_blocks) // tail_split_m) if n_is_t else next_e
                n_sm = ((next_e - full_blocks) % tail_split_m) if n_is_t else c0
                n_gid = n_lblk // group_size_c
                n_ig = n_lblk % group_size_c
                n_br = c0
                if _t.swizzle_dir == 1:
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

            if _t.use_fix_flag or (l0c_stages == 2):
                if local_iter_c >= l0c_stages:
                    if l0c_slot == c0:
                        tla.wait_flag(f_l0c0)
                    else:
                        tla.wait_flag(f_l0c1)

            if not _t.cross_preload:
                gm_a_0 = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, c0))
                gm_b_0 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, block_col))
                m_l1ab0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_0, tla.arch.zN), gm_a_0)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_0, tla.arch.nZ), gm_b_0)
                m_l1ab0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_0 = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, c0))
                gm_sb_0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, block_col))
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(l1sa, gm_sa_0, tla.arch.zZMxScale), gm_sa_0)
                tla.copy(tla.make_tensor_like(l1sb, gm_sb_0, tla.arch.nNMxScale), gm_sb_0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

            for kk in tla.range(c0, k_tiles, c1):
                ab_step = (local_iter_c * k_tiles + kk) if _t.cross_preload else kk
                cur = ab_step % 2
                sc_g = kk // scale_k_mult
                sc_sub = kk % scale_k_mult
                sc_step = (local_iter_c * sc_groups + sc_g) if _t.cross_preload else sc_g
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
                            m_l1sc1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn, tla.arch.zZMxScale), gm_sa_gn)
                            tla.copy(tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn, tla.arch.nNMxScale), gm_sb_gn)
                            m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_l1sc0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(l1sa, gm_sa_gn, tla.arch.zZMxScale), gm_sa_gn)
                            tla.copy(tla.make_tensor_like(l1sb, gm_sb_gn, tla.arch.nNMxScale), gm_sb_gn)
                            m_l1sc0.unlock(pipe=tla.pipes.MTE2)
                    else:
                        if _t.cross_preload and has_next_tile:
                            gm_sa_gn2 = tla.tile_view(
                                gm_sa, tla.make_shape(n_tm, sk_cache), tla.make_coord(n_mc, c0)
                            )
                            gm_sb_gn2 = tla.tile_view(
                                gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, n_col)
                            )
                            if sc_slot == c0:
                                m_l1sc1.lock(pipe=tla.pipes.MTE2)
                                tla.copy(tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn2, tla.arch.zZMxScale), gm_sa_gn2)
                                tla.copy(tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn2, tla.arch.nNMxScale), gm_sb_gn2)
                                m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                            else:
                                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                                tla.copy(tla.make_tensor_like(l1sa, gm_sa_gn2, tla.arch.zZMxScale), gm_sa_gn2)
                                tla.copy(tla.make_tensor_like(l1sb, gm_sb_gn2, tla.arch.nNMxScale), gm_sb_gn2)
                                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

                if kk + c1 < k_tiles:
                    gm_a_n = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk + c1))
                    gm_b_n = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk + c1, block_col))
                    if cur == c0:
                        m_l1ab1.lock(pipe=tla.pipes.MTE2)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a + l1a_bytes, dtype=tla.Float4E2M1), gm_a_n, tla.arch.zN), gm_a_n)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b + l1b_bytes, dtype=tla.Float4E2M1), gm_b_n, tla.arch.nZ), gm_b_n)
                        m_l1ab1.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_l1ab0.lock(pipe=tla.pipes.MTE2)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_n, tla.arch.zN), gm_a_n)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_n, tla.arch.nZ), gm_b_n)
                        m_l1ab0.unlock(pipe=tla.pipes.MTE2)
                else:
                    if _t.cross_preload and has_next_tile:
                        gm_a_n2 = tla.tile_view(gm_a, tla.make_shape(n_tm, tk), tla.make_coord(n_mc, c0))
                        gm_b_n2 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, n_col))
                        if cur == c0:
                            m_l1ab1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a + l1a_bytes, dtype=tla.Float4E2M1), gm_a_n2, tla.arch.zN), gm_a_n2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b + l1b_bytes, dtype=tla.Float4E2M1), gm_b_n2, tla.arch.nZ), gm_b_n2)
                            m_l1ab1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_l1ab0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_n2, tla.arch.zN), gm_a_n2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_n2, tla.arch.nZ), gm_b_n2)
                            m_l1ab0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk))
                gm_b_c = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk, block_col))
                gm_sa_gc = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, sc_g))
                gm_sb_gc = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g, block_col))
                t_l1a = tla.make_tensor_like(
                    tla.recast_ptr(l1a + cur * l1a_bytes, dtype=tla.Float4E2M1), gm_a_c, tla.arch.zN
                )
                t_l1b = tla.make_tensor_like(
                    tla.recast_ptr(l1b + cur * l1b_bytes, dtype=tla.Float4E2M1), gm_b_c, tla.arch.nZ
                )
                t_l1sa_blk = tla.make_tensor_like(l1sa + sc_slot * l1sa_stride, gm_sa_gc, tla.arch.zZMxScale)
                t_l1sb_blk = tla.make_tensor_like(l1sb + sc_slot * l1sb_stride, gm_sb_gc, tla.arch.nNMxScale)

                if cur == c0:
                    m_l1ab0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1ab1.lock(pipe=tla.pipes.MTE1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = ((local_iter_c * k_tiles + kk) * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(t_l1a, tla.make_shape(cur_tm, l0_tk), tla.make_coord(c0, sub_k))
                    t_l1b_sub = tla.tile_view(t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0))
                    t_l1sa_sub = tla.tile_view(
                        t_l1sa_blk, tla.make_shape(cur_tm, l0_sk), tla.make_coord(c0, sc_sub * n_l0_k + sub_k)
                    )
                    t_l1sb_sub = tla.tile_view(
                        t_l1sb_blk, tla.make_shape(l0_sk, tn), tla.make_coord(sc_sub * n_l0_k + sub_k, c0)
                    )
                    t_l0a = tla.make_tensor_like(
                        tla.recast_ptr(l0a + l0_slot * l0a_bytes, dtype=tla.Float4E2M1), t_l1a_sub, tla.arch.zN
                    )
                    t_l0b = tla.make_tensor_like(
                        tla.recast_ptr(l0b + l0_slot * l0b_bytes, dtype=tla.Float4E2M1), t_l1b_sub, tla.arch.nZ
                    )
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
                    unit_flag = 3 if is_last else (2 if init_c else 0)
                    tla.mmad_mx(t_l0c, t_l0a, t_l0b, init_c=init_c, unit_flag=unit_flag)
                    if l0_slot == c0:
                        m_l0_0.unlock(pipe=tla.pipes.CUBE)
                    else:
                        m_l0_1.unlock(pipe=tla.pipes.CUBE)

                if cur == c0:
                    m_l1ab0.unlock(pipe=tla.pipes.MTE1)
                else:
                    m_l1ab1.unlock(pipe=tla.pipes.MTE1)
                if (sc_sub == scale_k_mult - c1) or (kk == k_tiles - c1):
                    if sc_slot == c0:
                        m_l1sc0.unlock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.unlock(pipe=tla.pipes.MTE1)

            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            if _t.use_fix_flag or (l0c_stages == 2):
                if exec_idx_c + l0c_stages * bnum < exec_total:
                    if l0c_slot == c0:
                        tla.set_flag(f_l0c0)
                    else:
                        tla.set_flag(f_l0c1)


@tla.kernel
def w4a4_mx_matmul_bias_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_bias: tla.Tensor,
    gm_c: tla.Tensor,
    _t: tla.Constexpr[W4A4Tiling],
) -> None:
    """Pure-Cube W4A4 MXFP4 with fused hardware C2 (`biasbuf`) 1D FP32 bias addition."""
    tm = _t.tm
    tn = _t.tn
    tk = _t.tk
    l0_tk = _t.l0_tk
    swizzle_m = _t.swizzle_m
    scale_k_mult = _t.scale_k_mult
    tail_split_m = _t.tail_split_m
    l0c_stages = _t.l0c_stages
    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    sk_cache = sk * scale_k_mult
    sub_tm = tm // tail_split_m

    m = gm_a.origin_shape[0]
    n = _t.static_n if _t.static_n > 0 else gm_b.origin_shape[1]
    k_dim = _t.static_k if _t.static_k > 0 else gm_a.origin_shape[1]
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

    l1a_bytes = tm * tk // 2
    l1b_bytes = tk * tn // 2
    l1sa_stride = tm * sk_cache
    l1sb_stride = sk_cache * tn
    l0a_bytes = tm * l0_tk // 2
    l0b_bytes = l0_tk * tn // 2
    l0c_stride = tm * tn

    l1a = tla.allocate(2 * l1a_bytes, tla.Int8, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(2 * l1b_bytes, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(2 * l1sa_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_stride, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1_bias = tla.allocate(tn, tla.Float32, tla.AddressSpace.l1, 512)
    l0_bias = tla.allocate(tn, tla.Float32, tla.AddressSpace.biasbuf, 128)
    l0a = tla.allocate(2 * l0a_bytes, tla.Int8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_bytes, tla.Int8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(l0c_stages * l0c_stride, tla.Float32, tla.AddressSpace.l0c, 1024)

    m_l1ab0 = tla.mutex("l1ab0", id=0)
    m_l1ab1 = tla.mutex("l1ab1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_l1sc0 = tla.mutex("l1sc0", id=5)
    m_l1sc1 = tla.mutex("l1sc1", id=6)
    m_bias_l1 = tla.mutex("bias_l1", id=7)
    m_bias_l0 = tla.mutex("bias_l0", id=8)
    f_l0c0 = tla.flag("l0c0", tla.pipes.FIX, tla.pipes.CUBE)
    f_l0c1 = tla.flag("l0c1", tla.pipes.FIX, tla.pipes.CUBE)

    with tla.cube():
        group_size_c = (swizzle_m * grid_m) if _t.swizzle_dir == 1 else (swizzle_m * grid_n)

        if _t.cross_preload:
            if bidx < exec_total:
                is_t0 = do_split and (bidx >= full_blocks)
                lblk0 = (full_blocks + (bidx - full_blocks) // tail_split_m) if is_t0 else bidx
                sm0 = ((bidx - full_blocks) % tail_split_m) if is_t0 else c0
                gid0 = lblk0 // group_size_c
                ig0 = lblk0 % group_size_c
                br0 = c0
                col0 = c0
                if _t.swizzle_dir == 1:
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
                gm_b_p0 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, col0))
                m_l1ab0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_p0, tla.arch.zN), gm_a_p0)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_p0, tla.arch.nZ), gm_b_p0)
                m_l1ab0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_p0 = tla.tile_view(gm_sa, tla.make_shape(tm0, sk_cache), tla.make_coord(mc0, c0))
                gm_sb_p0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, col0))
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(l1sa, gm_sa_p0, tla.arch.zZMxScale), gm_sa_p0)
                tla.copy(tla.make_tensor_like(l1sb, gm_sb_p0, tla.arch.nNMxScale), gm_sb_p0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

        for exec_idx_c in tla.range(bidx, exec_total, bnum):
            local_iter_c = (exec_idx_c - bidx) // bnum
            l0c_slot = local_iter_c % l0c_stages
            is_tail_c = do_split and (exec_idx_c >= full_blocks)
            logical_blk_c = (full_blocks + (exec_idx_c - full_blocks) // tail_split_m) if is_tail_c else exec_idx_c
            sub_m_idx = ((exec_idx_c - full_blocks) % tail_split_m) if is_tail_c else c0
            gid_c = logical_blk_c // group_size_c
            ig_c = logical_blk_c % group_size_c
            block_row = c0
            block_col = c0
            if _t.swizzle_dir == 1:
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
            n_tm = tm
            n_mc = c0
            n_col = c0
            if _t.cross_preload:
                next_e = exec_idx_c + bnum
                has_next_tile = next_e < exec_total
                n_is_t = do_split and (next_e >= full_blocks)
                n_lblk = (full_blocks + (next_e - full_blocks) // tail_split_m) if n_is_t else next_e
                n_sm = ((next_e - full_blocks) % tail_split_m) if n_is_t else c0
                n_gid = n_lblk // group_size_c
                n_ig = n_lblk % group_size_c
                n_br = c0
                if _t.swizzle_dir == 1:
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

            # Load 1D FP32 bias into L1 -> biasbuf (C2) for this N-column.
            gm_bias_t = tla.tile_view(gm_bias, tla.make_shape(tn), tla.make_coord(block_col))
            t_l1_bias = tla.make_tensor_like(l1_bias, gm_bias_t, tla.arch.VectorLayout)
            t_l0_bias = tla.make_tensor_like(l0_bias, gm_bias_t, tla.arch.VectorLayout)
            m_bias_l1.lock(pipe=tla.pipes.MTE2)
            tla.copy(t_l1_bias, gm_bias_t)
            m_bias_l1.unlock(pipe=tla.pipes.MTE2)
            m_bias_l1.lock(pipe=tla.pipes.MTE1)
            m_bias_l0.lock(pipe=tla.pipes.MTE1)
            tla.copy(t_l0_bias, t_l1_bias)
            m_bias_l0.unlock(pipe=tla.pipes.MTE1)
            m_bias_l1.unlock(pipe=tla.pipes.MTE1)

            if _t.use_fix_flag or (l0c_stages == 2):
                if local_iter_c >= l0c_stages:
                    if l0c_slot == c0:
                        tla.wait_flag(f_l0c0)
                    else:
                        tla.wait_flag(f_l0c1)

            if not _t.cross_preload:
                gm_a_0 = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, c0))
                gm_b_0 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, block_col))
                m_l1ab0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_0, tla.arch.zN), gm_a_0)
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_0, tla.arch.nZ), gm_b_0)
                m_l1ab0.unlock(pipe=tla.pipes.MTE2)

                gm_sa_0 = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, c0))
                gm_sb_0 = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, block_col))
                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                tla.copy(tla.make_tensor_like(l1sa, gm_sa_0, tla.arch.zZMxScale), gm_sa_0)
                tla.copy(tla.make_tensor_like(l1sb, gm_sb_0, tla.arch.nNMxScale), gm_sb_0)
                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

            for kk in tla.range(c0, k_tiles, c1):
                ab_step = (local_iter_c * k_tiles + kk) if _t.cross_preload else kk
                cur = ab_step % 2
                sc_g = kk // scale_k_mult
                sc_sub = kk % scale_k_mult
                sc_step = (local_iter_c * sc_groups + sc_g) if _t.cross_preload else sc_g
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
                            m_l1sc1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn, tla.arch.zZMxScale), gm_sa_gn)
                            tla.copy(tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn, tla.arch.nNMxScale), gm_sb_gn)
                            m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_l1sc0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(l1sa, gm_sa_gn, tla.arch.zZMxScale), gm_sa_gn)
                            tla.copy(tla.make_tensor_like(l1sb, gm_sb_gn, tla.arch.nNMxScale), gm_sb_gn)
                            m_l1sc0.unlock(pipe=tla.pipes.MTE2)
                    else:
                        if _t.cross_preload and has_next_tile:
                            gm_sa_gn2 = tla.tile_view(
                                gm_sa, tla.make_shape(n_tm, sk_cache), tla.make_coord(n_mc, c0)
                            )
                            gm_sb_gn2 = tla.tile_view(
                                gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(c0, n_col)
                            )
                            if sc_slot == c0:
                                m_l1sc1.lock(pipe=tla.pipes.MTE2)
                                tla.copy(tla.make_tensor_like(l1sa + l1sa_stride, gm_sa_gn2, tla.arch.zZMxScale), gm_sa_gn2)
                                tla.copy(tla.make_tensor_like(l1sb + l1sb_stride, gm_sb_gn2, tla.arch.nNMxScale), gm_sb_gn2)
                                m_l1sc1.unlock(pipe=tla.pipes.MTE2)
                            else:
                                m_l1sc0.lock(pipe=tla.pipes.MTE2)
                                tla.copy(tla.make_tensor_like(l1sa, gm_sa_gn2, tla.arch.zZMxScale), gm_sa_gn2)
                                tla.copy(tla.make_tensor_like(l1sb, gm_sb_gn2, tla.arch.nNMxScale), gm_sb_gn2)
                                m_l1sc0.unlock(pipe=tla.pipes.MTE2)

                if kk + c1 < k_tiles:
                    gm_a_n = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk + c1))
                    gm_b_n = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk + c1, block_col))
                    if cur == c0:
                        m_l1ab1.lock(pipe=tla.pipes.MTE2)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a + l1a_bytes, dtype=tla.Float4E2M1), gm_a_n, tla.arch.zN), gm_a_n)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b + l1b_bytes, dtype=tla.Float4E2M1), gm_b_n, tla.arch.nZ), gm_b_n)
                        m_l1ab1.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_l1ab0.lock(pipe=tla.pipes.MTE2)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_n, tla.arch.zN), gm_a_n)
                        tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_n, tla.arch.nZ), gm_b_n)
                        m_l1ab0.unlock(pipe=tla.pipes.MTE2)
                else:
                    if _t.cross_preload and has_next_tile:
                        gm_a_n2 = tla.tile_view(gm_a, tla.make_shape(n_tm, tk), tla.make_coord(n_mc, c0))
                        gm_b_n2 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, n_col))
                        if cur == c0:
                            m_l1ab1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a + l1a_bytes, dtype=tla.Float4E2M1), gm_a_n2, tla.arch.zN), gm_a_n2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b + l1b_bytes, dtype=tla.Float4E2M1), gm_b_n2, tla.arch.nZ), gm_b_n2)
                            m_l1ab1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_l1ab0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a_n2, tla.arch.zN), gm_a_n2)
                            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_n2, tla.arch.nZ), gm_b_n2)
                            m_l1ab0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(cur_tm, tk), tla.make_coord(m_tile_coord, kk))
                gm_b_c = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk, block_col))
                gm_sa_gc = tla.tile_view(gm_sa, tla.make_shape(cur_tm, sk_cache), tla.make_coord(m_tile_coord, sc_g))
                gm_sb_gc = tla.tile_view(gm_sb, tla.make_shape(sk_cache, tn), tla.make_coord(sc_g, block_col))
                t_l1a = tla.make_tensor_like(
                    tla.recast_ptr(l1a + cur * l1a_bytes, dtype=tla.Float4E2M1), gm_a_c, tla.arch.zN
                )
                t_l1b = tla.make_tensor_like(
                    tla.recast_ptr(l1b + cur * l1b_bytes, dtype=tla.Float4E2M1), gm_b_c, tla.arch.nZ
                )
                t_l1sa_blk = tla.make_tensor_like(l1sa + sc_slot * l1sa_stride, gm_sa_gc, tla.arch.zZMxScale)
                t_l1sb_blk = tla.make_tensor_like(l1sb + sc_slot * l1sb_stride, gm_sb_gc, tla.arch.nNMxScale)

                if cur == c0:
                    m_l1ab0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1ab1.lock(pipe=tla.pipes.MTE1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = ((local_iter_c * k_tiles + kk) * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(t_l1a, tla.make_shape(cur_tm, l0_tk), tla.make_coord(c0, sub_k))
                    t_l1b_sub = tla.tile_view(t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0))
                    t_l1sa_sub = tla.tile_view(
                        t_l1sa_blk, tla.make_shape(cur_tm, l0_sk), tla.make_coord(c0, sc_sub * n_l0_k + sub_k)
                    )
                    t_l1sb_sub = tla.tile_view(
                        t_l1sb_blk, tla.make_shape(l0_sk, tn), tla.make_coord(sc_sub * n_l0_k + sub_k, c0)
                    )
                    t_l0a = tla.make_tensor_like(
                        tla.recast_ptr(l0a + l0_slot * l0a_bytes, dtype=tla.Float4E2M1), t_l1a_sub, tla.arch.zN
                    )
                    t_l0b = tla.make_tensor_like(
                        tla.recast_ptr(l0b + l0_slot * l0b_bytes, dtype=tla.Float4E2M1), t_l1b_sub, tla.arch.nZ
                    )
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
                    unit_flag = 3 if is_last else (2 if is_first else 0)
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

                if cur == c0:
                    m_l1ab0.unlock(pipe=tla.pipes.MTE1)
                else:
                    m_l1ab1.unlock(pipe=tla.pipes.MTE1)
                if (sc_sub == scale_k_mult - c1) or (kk == k_tiles - c1):
                    if sc_slot == c0:
                        m_l1sc0.unlock(pipe=tla.pipes.MTE1)
                    else:
                        m_l1sc1.unlock(pipe=tla.pipes.MTE1)

            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            if _t.use_fix_flag or (l0c_stages == 2):
                if exec_idx_c + l0c_stages * bnum < exec_total:
                    if l0c_slot == c0:
                        tla.set_flag(f_l0c0)
                    else:
                        tla.set_flag(f_l0c1)


@dataclass(frozen=True)
class W4A4AL1BalTiling:
    tm: tla.Constexpr[int] = 128
    tn: tla.Constexpr[int] = 256
    tk: tla.Constexpr[int] = 512
    l0_tk: tla.Constexpr[int] = 256
    static_n: tla.Constexpr[int] = 7168
    static_k: tla.Constexpr[int] = 4096


@tla.kernel
def w4a4_al1_bal_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _t: tla.Constexpr[W4A4AL1BalTiling],
) -> None:
    """Balanced On-The-Fly AL1-Full-Load W4A4 MXFP4 kernel for Large-Prefill K<=4096.

    Each AIC core owns a contiguous row-major snake slice `[start_t, end_t)` of `(grid_m * grid_n)`
    tiles (`128x256`, L0C Ping-Pong `2x128KB`), pinning the full `A[row, 0..K]` (`256KB`) +
    `SA[row, 0..K/32]` (`16KB`) in L1 across all N-columns of that row and loading `A` on-the-fly
    inside `kk` on the first tile of each new row (zero 256KB cold-start stall).
    """
    tm = _t.tm
    tn = _t.tn
    tk = _t.tk
    l0_tk = _t.l0_tk
    n = _t.static_n
    k_dim = _t.static_k
    n_l0_k = tk // l0_tk
    sk = tk // MX_SCALE_GROUP_NUM
    l0_sk = l0_tk // MX_SCALE_GROUP_NUM
    k_tiles = k_dim // tk
    total_sk = k_dim // MX_SCALE_GROUP_NUM
    c0 = 0
    c1 = 1

    m = gm_a.origin_shape[0]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n
    bnum = tla.arch.block_num()
    bidx = tla.arch.block_idx()

    base_cnt = total_blocks // bnum
    rem_cnt = total_blocks % bnum
    my_cnt = (base_cnt + c1) if (bidx < rem_cnt) else base_cnt
    start_t = bidx * base_cnt + (bidx if (bidx < rem_cnt) else rem_cnt)

    l1a_chunk_bytes = tm * tk // 2
    l1a_full_bytes = tm * k_dim // 2
    l1b_bytes = tk * tn // 2
    l1sa_chunk = tm * sk
    l1sa_full = tm * total_sk
    l1sb_full = total_sk * tn
    l0a_bytes = tm * l0_tk // 2
    l0b_bytes = l0_tk * tn // 2
    l0c_stride = tm * tn

    l1a = tla.allocate(l1a_full_bytes, tla.Int8, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(l1sa_full, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(2 * l1b_bytes, tla.Int8, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(2 * l1sb_full, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(2 * l0a_bytes, tla.Int8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(2 * l0b_bytes, tla.Int8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(2 * l0c_stride, tla.Float32, tla.AddressSpace.l0c, 1024)

    m_l1b0 = tla.mutex("l1b0", id=0)
    m_l1b1 = tla.mutex("l1b1", id=1)
    m_l0_0 = tla.mutex("l0_0", id=2)
    m_l0_1 = tla.mutex("l0_1", id=3)
    m_l1sb0 = tla.mutex("l1sb0", id=4)
    m_l1sb1 = tla.mutex("l1sb1", id=5)
    f_l0c0 = tla.flag("l0c0", tla.pipes.FIX, tla.pipes.CUBE)
    f_l0c1 = tla.flag("l0c1", tla.pipes.FIX, tla.pipes.CUBE)
    f_a_free = tla.flag("a_free", tla.pipes.MTE1, tla.pipes.MTE2)
    f_a_rdy = tla.flag("a_rdy", tla.pipes.MTE2, tla.pipes.MTE1)

    with tla.cube():
        if my_cnt > c0:
            r0 = start_t // grid_n
            c0_raw = start_t % grid_n
            col0 = (grid_n - c1 - c0_raw) if (r0 % 2 == c1) else c0_raw
            gm_a0 = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(r0, c0))
            gm_sa0 = tla.tile_view(gm_sa, tla.make_shape(tm, sk), tla.make_coord(r0, c0))
            gm_b0 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, col0))
            gm_sb0 = tla.tile_view(gm_sb, tla.make_shape(total_sk, tn), tla.make_coord(c0, col0))
            m_l1b0.lock(pipe=tla.pipes.MTE2)
            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_a0, tla.arch.zN), gm_a0)
            tla.copy(tla.make_tensor_like(l1sa, gm_sa0, tla.arch.zZMxScale), gm_sa0)
            tla.copy(tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b0, tla.arch.nZ), gm_b0)
            m_l1b0.unlock(pipe=tla.pipes.MTE2)
            m_l1sb0.lock(pipe=tla.pipes.MTE2)
            tla.copy(tla.make_tensor_like(l1sb, gm_sb0, tla.arch.nNMxScale), gm_sb0)
            m_l1sb0.unlock(pipe=tla.pipes.MTE2)

        prev_row = -1
        for local_i in tla.range(c0, my_cnt, c1):
            t_id = start_t + local_i
            row_idx = t_id // grid_n
            col_raw = t_id % grid_n
            col = (grid_n - c1 - col_raw) if (row_idx % 2 == c1) else col_raw

            is_new_row = row_idx != prev_row
            if is_new_row and (local_i > c0):
                tla.set_flag(f_a_free)
                tla.wait_flag(f_a_free)
                gm_ar0 = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(row_idx, c0))
                gm_sar0 = tla.tile_view(gm_sa, tla.make_shape(tm, sk), tla.make_coord(row_idx, c0))
                tla.copy(tla.make_tensor_like(tla.recast_ptr(l1a, dtype=tla.Float4E2M1), gm_ar0, tla.arch.zN), gm_ar0)
                tla.copy(tla.make_tensor_like(l1sa, gm_sar0, tla.arch.zZMxScale), gm_sar0)
                tla.set_flag(f_a_rdy)
                tla.wait_flag(f_a_rdy)

            has_next = (local_i + c1) < my_cnt
            nt_id = t_id + c1
            n_row = nt_id // grid_n
            n_col_raw = nt_id % grid_n
            next_col = (grid_n - c1 - n_col_raw) if (n_row % 2 == c1) else n_col_raw

            l0c_slot = local_i % 2
            sb_slot = local_i % 2
            gm_c_t = tla.tile_view(gm_c, tla.make_shape(tm, tn), tla.make_coord(row_idx, col))
            t_l0c = tla.make_tensor_like(l0c + l0c_slot * l0c_stride, gm_c_t)
            if local_i >= 2:
                if l0c_slot == c0:
                    tla.wait_flag(f_l0c0)
                else:
                    tla.wait_flag(f_l0c1)

            if sb_slot == c0:
                m_l1sb0.lock(pipe=tla.pipes.MTE1)
            else:
                m_l1sb1.lock(pipe=tla.pipes.MTE1)
            if has_next:
                gm_sb_n = tla.tile_view(gm_sb, tla.make_shape(total_sk, tn), tla.make_coord(c0, next_col))
                if sb_slot == c0:
                    m_l1sb1.lock(pipe=tla.pipes.MTE2)
                    tla.copy(tla.make_tensor_like(l1sb + l1sb_full, gm_sb_n, tla.arch.nNMxScale), gm_sb_n)
                    m_l1sb1.unlock(pipe=tla.pipes.MTE2)
                else:
                    m_l1sb0.lock(pipe=tla.pipes.MTE2)
                    tla.copy(tla.make_tensor_like(l1sb, gm_sb_n, tla.arch.nNMxScale), gm_sb_n)
                    m_l1sb0.unlock(pipe=tla.pipes.MTE2)

            gm_sb_c = tla.tile_view(gm_sb, tla.make_shape(total_sk, tn), tla.make_coord(c0, col))
            t_l1sb_blk = tla.make_tensor_like(l1sb + sb_slot * l1sb_full, gm_sb_c, tla.arch.nNMxScale)

            for kk in tla.range(c0, k_tiles, c1):
                b_step = local_i * k_tiles + kk
                cur = b_step % 2
                if kk + c1 < k_tiles:
                    gm_b_n = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk + c1, col))
                    if cur == c0:
                        m_l1b1.lock(pipe=tla.pipes.MTE2)
                        if is_new_row:
                            gm_a_n = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(row_idx, kk + c1))
                            gm_sa_n = tla.tile_view(gm_sa, tla.make_shape(tm, sk), tla.make_coord(row_idx, kk + c1))
                            tla.copy(
                                tla.make_tensor_like(
                                    tla.recast_ptr(l1a + (kk + c1) * l1a_chunk_bytes, dtype=tla.Float4E2M1),
                                    gm_a_n,
                                    tla.arch.zN,
                                ),
                                gm_a_n,
                            )
                            tla.copy(tla.make_tensor_like(l1sa + (kk + c1) * l1sa_chunk, gm_sa_n, tla.arch.zZMxScale), gm_sa_n)
                        tla.copy(
                            tla.make_tensor_like(tla.recast_ptr(l1b + l1b_bytes, dtype=tla.Float4E2M1), gm_b_n, tla.arch.nZ),
                            gm_b_n,
                        )
                        m_l1b1.unlock(pipe=tla.pipes.MTE2)
                    else:
                        m_l1b0.lock(pipe=tla.pipes.MTE2)
                        if is_new_row:
                            gm_a_n = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(row_idx, kk + c1))
                            gm_sa_n = tla.tile_view(gm_sa, tla.make_shape(tm, sk), tla.make_coord(row_idx, kk + c1))
                            tla.copy(
                                tla.make_tensor_like(
                                    tla.recast_ptr(l1a + (kk + c1) * l1a_chunk_bytes, dtype=tla.Float4E2M1),
                                    gm_a_n,
                                    tla.arch.zN,
                                ),
                                gm_a_n,
                            )
                            tla.copy(tla.make_tensor_like(l1sa + (kk + c1) * l1sa_chunk, gm_sa_n, tla.arch.zZMxScale), gm_sa_n)
                        tla.copy(
                            tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_n, tla.arch.nZ),
                            gm_b_n,
                        )
                        m_l1b0.unlock(pipe=tla.pipes.MTE2)
                else:
                    if has_next:
                        gm_b_n2 = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(c0, next_col))
                        if cur == c0:
                            m_l1b1.lock(pipe=tla.pipes.MTE2)
                            tla.copy(
                                tla.make_tensor_like(
                                    tla.recast_ptr(l1b + l1b_bytes, dtype=tla.Float4E2M1), gm_b_n2, tla.arch.nZ
                                ),
                                gm_b_n2,
                            )
                            m_l1b1.unlock(pipe=tla.pipes.MTE2)
                        else:
                            m_l1b0.lock(pipe=tla.pipes.MTE2)
                            tla.copy(
                                tla.make_tensor_like(tla.recast_ptr(l1b, dtype=tla.Float4E2M1), gm_b_n2, tla.arch.nZ),
                                gm_b_n2,
                            )
                            m_l1b0.unlock(pipe=tla.pipes.MTE2)

                gm_a_c = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(row_idx, kk))
                gm_sa_c = tla.tile_view(gm_sa, tla.make_shape(tm, sk), tla.make_coord(row_idx, kk))
                gm_b_c = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk, col))
                t_l1a = tla.make_tensor_like(
                    tla.recast_ptr(l1a + kk * l1a_chunk_bytes, dtype=tla.Float4E2M1), gm_a_c, tla.arch.zN
                )
                t_l1sa = tla.make_tensor_like(l1sa + kk * l1sa_chunk, gm_sa_c, tla.arch.zZMxScale)
                t_l1b = tla.make_tensor_like(
                    tla.recast_ptr(l1b + cur * l1b_bytes, dtype=tla.Float4E2M1), gm_b_c, tla.arch.nZ
                )

                if cur == c0:
                    m_l1b0.lock(pipe=tla.pipes.MTE1)
                else:
                    m_l1b1.lock(pipe=tla.pipes.MTE1)

                for sub_k in tla.range(c0, n_l0_k, c1):
                    l0_slot = (b_step * n_l0_k + sub_k) % 2
                    t_l1a_sub = tla.tile_view(t_l1a, tla.make_shape(tm, l0_tk), tla.make_coord(c0, sub_k))
                    t_l1b_sub = tla.tile_view(t_l1b, tla.make_shape(l0_tk, tn), tla.make_coord(sub_k, c0))
                    t_l1sa_sub = tla.tile_view(t_l1sa, tla.make_shape(tm, l0_sk), tla.make_coord(c0, sub_k))
                    t_l1sb_sub = tla.tile_view(
                        t_l1sb_blk, tla.make_shape(l0_sk, tn), tla.make_coord(kk * n_l0_k + sub_k, c0)
                    )
                    t_l0a = tla.make_tensor_like(
                        tla.recast_ptr(l0a + l0_slot * l0a_bytes, dtype=tla.Float4E2M1), t_l1a_sub, tla.arch.zN
                    )
                    t_l0b = tla.make_tensor_like(
                        tla.recast_ptr(l0b + l0_slot * l0b_bytes, dtype=tla.Float4E2M1), t_l1b_sub, tla.arch.nZ
                    )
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

                if cur == c0:
                    m_l1b0.unlock(pipe=tla.pipes.MTE1)
                else:
                    m_l1b1.unlock(pipe=tla.pipes.MTE1)

            if sb_slot == c0:
                m_l1sb0.unlock(pipe=tla.pipes.MTE1)
            else:
                m_l1sb1.unlock(pipe=tla.pipes.MTE1)

            tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
            if local_i + 2 < my_cnt:
                if l0c_slot == c0:
                    tla.set_flag(f_l0c0)
                else:
                    tla.set_flag(f_l0c1)
            prev_row = row_idx
