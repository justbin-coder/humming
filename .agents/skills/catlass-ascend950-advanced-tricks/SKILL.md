---
name: catlass-ascend950-advanced-tricks
description: Battle-tested Ascend 950PR CATLASS Python TLA optimization tricks NOT covered by official catlass-python-* skills or cannbot-knowledge (ShiftW4ToW8_Wide512 + E8M0+6, monotonic 4-credit L1B + 4-stage UB, W4A8 128x256 L0C Ping-Pong + N-group swizzle, unit_flag=3 FIX->CUBE flag + cross-tile preload, zero-pad fixed_b_layout single-wave tn=160, and Direct ACL Fast-Launch with _npu_getCurrentRawStream async queue draining). Use when optimizing quantized GEMM/MoE TLA kernels or reducing Eager Python launch overhead on Ascend 950.
---

# Ascend 950PR CATLASS Python TLA Advanced Optimization Tricks

> **Scope**: All 9 techniques below were discovered, implemented, and bit-exact verified (`rel_l2_vs_aot == 0.000000`) on `Ascend950PR_9579` (`28 AIC / 56 AIV / 128MB L2 / 512KB L1 / 256KB L0C / 256KB UB`, CANN 9.2.1, `ascend-catlass 2.3.0`) and are **NOT yet documented** in `.agents/skills/catlass-python-*` or `cannbot-knowledge/knowledge/ops/catlass-dsl/`.

---

## Trick 1: `ShiftW4ToW8_Wide512` + Offline `E8M0 + 6` (4.76× Vector Speedup over `mx_to`)

**Problem**: `tla.experimental.mx_to` (`convertFp4W4A8Aligned` in `mx_tensor.cpp`) takes **31 bitwise vector ops per 256B FP4** and requires rigid `(128, 64)` tile shapes (`aiv_vec = 74.6%` on `4096³`, `8.97 µs` bottleneck on Decode).

**Mathematical Proof**:
- Every FP4 E2M1 nibble `[S, E1, E0, M0]` (bias=1) mapped into FP8 E4M3FN byte `[S, 0, 0, E1, E0, M0, 0, 0]` (bias=7) equals **exact `val × 2^(-6)`** for ALL 16 bit patterns (including `±0.0` and subnormal `±0.5`!).
- The exact `2^(-6)` factor cancels at **zero runtime cycles** offline by adding `+6` to the unsigned `E8M0` weight scale:
  ```python
  shifted = (weight_scale.view(torch.uint8).to(torch.int16) + 6).clamp_(0, 254).to(torch.uint8)
  ```
- Because the scaling happens inside the MX weight scale before `mmad_mx`, **bias and Fixpipe require zero rescaling**!

**2×-Unrolled Pure-SIMD Kernel Pattern** (9 vector ops per **512B** FP8 output — 35% fewer ops than CANN Blaze's 256B/iter loop, works on ANY multiple of 256B):
```python
with tla.vec.func(mode="simd"):
    mask_9c = tla.full(-100, dtype=tla.Int8)  # 0x9C = 1001_1100 (signed Int8!)
    for p in tla.range(fp4_tile_bytes // 512):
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
```
**Key detail**: Signed `tla.Int8` arithmetic `shift_right(..., 2)` automatically sign-extends bit 7 (the FP4 sign bit) into bit 7 of FP8, then `& -100` (`0x9C`) zeros bits 6, 5, 1, 0!
**Verified Impact**: Micro-bench `aiv_vec`: `2.19 µs → 0.46 µs` (**4.76× faster**, `bit_err = 0`); `4096³` `aiv_vec_ratio`: `74.6% → 19.3%`.

---

## Trick 2: Monotonic Ring Addressing for 4-Credit L1B & 4-Stage UB (`ub_stages=4`)

**Trap**: Using `kk % credits` resets the ring slot at every block boundary and **silently corrupts accuracy** whenever `credits > 2` and `k_tiles % credits != 0` (e.g., `credits=3`, `k_tiles=16`).

**Fix**: Always index multi-stage cross-core L1B and quad-buffered UB via **monotonic per-core step**:
```python
local_iter = (exec_idx - bidx) // bnum
step = local_iter * k_tiles + kk
ub_slot = step % ub_stages      # ub_stages=4, mutex IDs 8..15 (AIV0) & 16..23 (AIV1)
l1b_slot = step % credits       # credits=4, matches CANN Blaze 4-stage L1B
```
Check UB budget: `ub_stages * (tn * kn * 1.5) <= 224 KB` (fits `tn=256, kn=128` at `192 KB <= 256 KB`).

---

## Trick 3: W4A8 Asymmetric-Bandwidth `128×256` L0C Ping-Pong + N-Group Swizzle

**Why `256×128` Stalls on W4A8**:
- Unlike symmetric W8A8 (`A=1B, B=1B`), W4A8 has **2:1 byte asymmetry**: FP8 `A` (`1.0 B/elem`, read by 1 AIC MTE2) vs FP4 `B` (`0.5 B/elem`, read by **2 parallel AIV MTE2s**).
- `tm=256, tn=128` reads `A` `2×` more often than `B`, saturating `aic_mte2 = 92–94%` while leaving AIVs at `19%`!
- **`tm=128, tn=256, tk=256, l0_tk=128` + `l0c_stages=2` (L0C Ping-Pong: `2 × 128KB = 256KB`)**:
  - Cuts `aic_mte2` FP8 activation traffic **in half** (`93.8% → 80.7%`);
  - Keeps **full 2-stage L0C Ping-Pong** (zero Fixpipe stall between tiles);
  - Fits 512KB L1 with `credits=4` (`L1A 64K + L1B 256K + L1SA 32K + L1SB 64K = 416KB < 512KB`);
  - **Flip L2 Swizzle to N-Group (`swizzle_dir=1`, `swizzle_n=4`)**: groups `4` N-columns and sweeps `M` so 28 cores share FP8 `A`-rows across columns instead of over-reusing the 2× smaller FP4 `B`.
- **Verified Impact**: `4096³` → `196.2 µs` (`aic_mac = 95.5%`, `0.975×` vs CANN AOT); `4096×7168×4096` → `334.5 µs` (`aic_mac = 96.0%`, `0.976×` vs CANN AOT).

---

## Trick 4: Streaming `unit_flag=3` Fixpipe via `tla.flag(FIX, CUBE)` + Cross-Tile MTE2 Preload

**Trap**: Wrapping `tla.mmad_mx(..., unit_flag=3)` + `tla.copy(gm_c_t, t_l0c, CopyL0C2DstParams(unit_flag=3))` with `m_l0c.unlock(CUBE); m_l0c.lock(FIX)` emits a full-tile `SET_FLAG(M, FIX) / WAIT_FLAG(M, FIX)` barrier that **completely disables hardware fractal-level `unit_flag=3` streaming**!

**Fix**: Replace `m_l0c` mutex with a unidirectional `FIX -> CUBE` `tla.flag`:
```python
f_l0c0_free = tla.flag("l0c0_free", tla.pipes.FIX, tla.pipes.CUBE)
f_l0c1_free = tla.flag("l0c1_free", tla.pipes.FIX, tla.pipes.CUBE)
# Before K-loop:
if local_iter_c >= l0c_stages:
    tla.wait_flag(f_l0c0_free if l0c_slot == 0 else f_l0c1_free)
# After K-loop (NO M->FIX wait!):
tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
if exec_idx_c + l0c_stages * bnum < exec_total:
    tla.set_flag(f_l0c0_free if l0c_slot == 0 else f_l0c1_free)
```
**Cross-Tile Preload**: Hoist tile 0's `A[0]` and `SA/SB[0]` MTE2 load before the outer loop, track monotonic `a_step = local_iter_c * k_tiles + kk` and `sc_step = local_iter_c * sc_groups + sc_g`, and prefetch the next tile's `A[next, 0]` / `Scale[next, 0]` into `(step + 1) % 2` when `kk == k_tiles - 1` / `sc_g == sc_groups - 1`.
- **Gate with `_tiling.cross_preload=0` on single-wave Decode (`M <= 128`)** so 1-tile-per-core kernels don't pay unused scalar `next_e` index math (`-0.6 µs` saved!).

---

## Trick 5: Zero-Pad `fixed_b_layout` for Single-Wave Unaligned `tn` (e.g. `tn=160` on `N=4096`)

**Problem**: On 28 AIC cores, `N=4096` with `tn=128` takes `32` blocks (2 waves, 24 idle cores in wave 2), while `tn=160` takes **`26` blocks (1 single wave!)** — but `4096 % 160 = 96 != 0`. Naive `make_tensor_like(l1b, gm_b_shape, nZ)` shrinks Cube's `L1B` N-stride to `96` while Vector writes stride `160`, causing `rel_l2 = 0.193`!

**Zero-Pad, Zero-Crop Fix** (works for any `N % 16 == 0`, including 1D bias):
1. In Vector `t_ub_b4`: keep physical stride `tn * 16`, pass clipped `origin_shape=tla.make_shape(gm_b_t.origin_shape[0], gm_b_t.origin_shape[1])`.
2. In Cube `t_l1b`: use **fixed physical layout** `tla.make_layout_with_tag((tk, tn), tla.Float8E4M3FN, tla.arch.nZ)` matching Vector's `L1B` stride `tn`!
3. `gm_c_t` and `gm_bias_t` natively clip GM writes/reads to `N=4096` — **zero offline weight pad, zero runtime pad, zero output crop!**
**Verified Impact**: `16×4096²` `15.65 µs → 8.7 µs` (**1.8× faster**), `256×4096²` `23.6 µs → 19.4 µs` (**0.977× of CANN AOT**), `rel_aot = 0.000000`.

---

## Trick 6: Compact M-TailSplit (`tail_split_m`) Keeping Vector `L1B` Unchanged

When `total_blocks % 28 > 0` and `tail_blocks * tail_split_m <= 28`, split ONLY the tail wave along `M` (`cur_tm = tm // tail_split_m`), leaving `tn` and the entire Vector `GM→UB→L1B` path 100% untouched. Vector simply runs identical `exec_total = full_blocks + tail_blocks * tail_split_m` iterations mapping `logical_blk = full_blocks + (exec_idx - full_blocks) // tail_split_m`.

---

## Trick 7: Direct ACL Fast-Launch + Mandatory `_npu_getCurrentRawStream` Queue Drain (7.5× Eager Speedup)

**Problem**: Standard CATLASS `artifact(*wrapped, block_num=..., stream=stream)` spends `~200–320 µs` in Python (`from_dlpack()`, `mark_layout_dynamic()`, `JitExecutor` payload serialization) on every Eager call!

**Safe Production Pattern**:
1. On first call for `(cache_key, dev_idx, m, n, k, has_bias)`, run `artifact(*wrapped, ...)` once to initialize `artifact._executor`.
2. Capture the compiled flat ABI payload once via `artifact._executor.jit_module.execution_args.generate_launch_payload(wrapped)` into a **thread-local (`threading.local()`)** `ctypes.c_uint64` array and locate each tensor's `(alloc_ptr, aligned_ptr)` offset pair.
3. On subsequent calls, patch only the `data_ptr()` pairs and invoke `acl.rt.launch_kernel_with_host_args(fn_handle, blocks, stream_ptr, dyn_cfg, buf_addr, host_len, [], 0)`.
4. **CRITICAL ASYNC-QUEUE SAFETY RULE**:
   - **NEVER** cache `stream_ptr` or use `torch_npu._C._npu_getCurrentRawStreamNoWait(dev)`! Because `torch_npu` dispatches PyTorch ops asynchronously via a C++ `task_queue`, skipping queue drain causes **silent stream-ordering races (`rel_err = 7.82`!)** with preceding PyTorch ops!
   - **ALWAYS** fetch `stream_ptr = int(torch_npu._C._npu_getCurrentRawStream(dev_idx))` per launch — it drains the C++ `task_queue` in **`~0.11 µs`** (`rel_err = 0.000000`) and is **100% NPUGraph capture-safe**!
   - **ALWAYS** use `threading.local()` for the mutable `ctypes` payload buffer so multi-threaded callers never overwrite each other's pointers!
**Verified Impact**: Eager dispatch collapses from `~205–320 µs` down to `~27 µs` single-call (`~11.5 µs` pipelined), matching CANN C++ AOT Eager!

---

## Trick 8: Static `(N, K)` Constexpr Folding + Full-K `scale_k_mult` Coalescing

- Keep `M` dynamic (so one compiled `.o` serves an entire M-bucket), while passing `static_n=n_eff, static_k=k_eff` in `W4A8Tiling` so `grid_n`, `k_tiles`, and `sc_groups` fold into compile-time constants (eliminating dynamic division/modulo in hot loops).
- Empirically, coalescing **all K-scales (`scale_k_mult = k_tiles` while L1 < 480KB)** beats smaller `scale_k_mult = 2/4` on BOTH Decode and Prefill because 1 wide MTE2 burst beats fragmented bursts and removes inner-loop scale sync overhead.

---

## Trick 9: CATLASS TLA AST Preprocessor Pitfalls (Avoid Compile-Time Errors)

1. **`Constexpr` `if` branches**: Always write `if _tiling.flag:` directly (not `x = _tiling.flag; if x:`), AND **pre-initialize every scalar variable assigned inside an `if` that is read after the `if`** (e.g., `block_col = c0`), because the AST preprocessor validates dynamic-if variable defs before evaluating dataclass constexpr fields.
2. **`origin_shape` type**: `tla.make_layout(..., origin_shape=...)` rejects raw Python tuples from `tensor.origin_shape`; always wrap as `tla.make_shape(t.origin_shape[0], t.origin_shape[1])`.
3. **NPUGraph stream capture**: Never capture `stream = torch.npu.current_stream()` outside `with torch.npu.graph(g):` — always query `current_stream` / `_npu_getCurrentRawStream` **inside** the launch function, otherwise the kernel runs on the default stream and the graph captures zero ops!


---

## Trick 10: Pure-Cube Offline `nZ` FP4 Pre-Packing Bypassing CANN 9.2.1 `npu_format_cast` Gap

**Problem**: On Ascend 950PR CANN 9.2.1, `torch_npu.npu_format_cast(..., 29, customize_dtype=float4_e2m1fn_x2)` fails (`errno 561103` / `aclnnNpuFormatCast not support recovery format`), forcing CANN AOT W4A4 onto ND weight layout. Meanwhile CATLASS 2.3.0 natively registers `REGISTER_GM_TO_L1(nZ, nZ, float4_e2m1x2_t)`.

**1-Line NPU Offline Packer** (bit-exact with `host_nd2nz(w_nk2, "zN")` for `(K, N)` column-major FP4):
```python
# Input: (N, K // 2) uint8/int8 -> pad N to 16, K//2 to 32
n1, k1 = n_pad // 16, hk_pad // 32
w_nz = w_i8.reshape(n1, 16, k1, 32).permute(2, 0, 1, 3).contiguous()
# IMPORTANT: `from_dlpack(..., layout_tag=tla.arch.nZ)` requires a flat 1-D (or 4D) buffer!
w_nz_1d = w_nz.reshape(-1)
```
**Key Benefits**:
1. Works natively with unaligned single-wave `tn=160` on `N=4096` (`4096 % 160 = 96`) with **ZERO offline weight pad, ZERO runtime pad, ZERO output crop** (`rel_aot = 0.000000`).
2. Cuts Decode `16×4096²` latency by `13%` (`5.76 µs → 5.04 µs`, **`2.29×` faster than CANN AOT**; `16×7168×4096` hits `6.37 µs`, **`3.16×` faster than CANN AOT**; `4×7168×4096` hits **`3.47×`**!).

---

## Trick 11: Byte-Denominated `Int8` L1/L0 Buffers + `tla.recast_ptr(..., tla.Float4E2M1)`

For sub-byte `Float4E2M1` tensors in Pure-Cube W4A4 kernels, allocate `L1A/L1B/L0A/L0B` as `tla.Int8` with exact half-element byte strides (`tm * tk // 2`, `tk * tn // 2`, `tm * l0_tk // 2`, `l0_tk * tn // 2`) and wrap every ping-pong slot via `tla.recast_ptr(ptr + slot * bytes, dtype=tla.Float4E2M1)`:
- Eliminates sub-byte pointer offset ambiguity;
- Packs `2 × (256 × 256 / 2) = 64 KB` exact full double-buffered `l0_tk=256` into `64 KB` L0A and L0B (`mte1` drops from `72% → 45%`!).

---

## Trick 12: Pure Bidirectional Hardware `unit_flag=3` on Single-L0C `256×256` (`use_fix_flag=0`)

**Problem**: On `256×256` tiles (`L0C = 256 KB`, only 1 L0C stage fits), even a unidirectional `tla.flag(FIX, CUBE)` forces tile `t+1` to stall until the ENTIRE previous Fixpipe finishes (`+5–10 µs` on Prefill).

**Fix**: Remove `f_l0c_free` entirely on single-L0C tiles (`l0c_stages=1, use_fix_flag=0`) and let hardware bidirectional `unit_flag` synchronize L0C at fractal granularity:
```python
unit_flag = 3 if is_last else (2 if init_c else 0)
tla.mmad_mx(t_l0c, t_l0a, t_l0b, init_c=init_c, unit_flag=unit_flag)
...
tla.copy(gm_c_t, t_l0c, tla.params.CopyL0C2DstParams(unit_flag=3))
```
**Verified Impact**: `4096×1536×7168` (`256×256, ts=2`) drops from `72.5 µs → 67.5 µs` (**`0.985×`** vs CANN AOT); verified with **50/50 randomized stress runs (`max_rel = 0.000000`, zero race)**.

---

## Trick 13: Balanced On-The-Fly `AL1-Full-Load` (`128×256` + L0C Ping-Pong) for `K ≤ 4096` Prefill

When `K ≤ 4096` (`M ≥ 1024, N ≥ 4096`), a full `128 × 4096` FP4 A-row (`256 KB`) + `SA` (`16 KB`) + double-buffered `B` (`128 KB`) + double-buffered `SB` (`64 KB`) fits in `464 KB ≤ 512 KB` L1:
1. **Contiguous Balanced Partition** (`[start_t, end_t)` across `grid_m * grid_n`, snake-ordered along `N`): avoids the `2×` core load imbalance of naive `row_idx = bidx..grid_m` when `grid_m % 28 != 0` (`32 % 28 = 4`!).
2. **On-The-Fly `A` Loading (`is_new_row`)**: on the first tile of each new row, load `A[row, kk+1]` chunk-by-chunk inside the `kk` loop alongside `B` prefetch (eliminating the `~6–8 µs` synchronous 256 KB cold-start `A` stall!).
3. Combined with `2 × 128 KB` L0C Ping-Pong, drops `4096×7168×4096` from `173.4 µs → 168.5 µs` (**`0.970×`** vs AOT) and `4096³` from `103.8 µs → 102.0 µs` (**`0.950×`** vs AOT), `rel_aot = 0.000000`.
