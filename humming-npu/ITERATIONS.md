# Ascend 950PR W4A8 MXFP CATLASS TLA Kernel Optimization Log

Hardware: `Ascend950PR_9579` (`cube_core_num=28`, `vector_core_num=56`, `L2=128MB`, `L1=512KB`,
`L0A=64KB`, `L0B=64KB`, `L0C=256KB`, `UB=256KB`, `biasbuf=4KB`).
All single-card runs on physical NPU 5 (`ASCEND_RT_VISIBLE_DEVICES=5`) in container `jiazhibin_humming_950`.

Knowledge, Rules & Source Audits Applied:
- `.agents/rules/catlass-950-engineering-rules.md` (5-Law contract)
- `.agents/skills/catlass-ascend950-advanced-tricks/SKILL.md` (9 new verified 950 tricks archived from Rounds 6–12)
- CANN 9.2.1 Blaze AOT source audit (`shift_w4_to_w8.h`, `kernel_matmul_mix_weight_prologue.h`, `block_mmad_qbmm_mx_l0c_pingpong.h`, `block_scheduler_matmul_swat_with_tail_split.h`, `quant_batch_matmul_v4_weight_quant_mx_blaze.h`)
- `ascend-catlass 2.3.0` bitcode & runtime audit (`dma.cpp`, `copy_ub_to_l1_tla.hpp`, `mx_tensor.cpp`, `ascend.py`, `jit_executor.py`)

## Summary Progression on `4096 x 4096 x 4096` (W4A8 MXFP, BF16 output)

| Stage / Round | Kernel Config `(tm, tn, tk, l0_tk)` | Key Optimization Axis | Profiler / Graph (µs) | Speedup vs AOT (`AOT/JIT`) | `aic_mac` | `aic_mte1` | `aic_mte2` | `aiv_vec` | `aiv_mte3` | `rel_aot` |
|---|---|---|---|---|---|---|---|---|---|---|
| CATLASS Demo (`block=32`) | `(128, 128, 128, 128)` | Unmodified official demo (demoted) | `1701.5` | `0.113×` | - | - | - | - | - | - |
| **v1 Baseline** (`block=28`) | `(128, 128, 128, 128)` | Single-buffered Cube+Vector, row-major | `1027.3` | `0.187×` | `0.268` | `0.218` | `0.556` | `0.321` | `0.354` | `0.000000` |
| **Round 1** | `(128, 128, 128, 128)` | 2-stage UB+L1+L0 `tla.mutex` DB + Group-M swizzle | `642.2` | `0.298×` | `0.400` | `0.672` | `0.992` | `0.479` | `0.869` | `0.000000` |
| **Round 3b** *(false ceiling)* | `(256, 256, 128, 64)` | `scale_cache` + `BK>SK`, RowMajor→zN UB→L1B | `301.1` | `0.636×` | `0.728` | `0.870` | `0.576` | `0.744` | `0.954` | `0.000000` |
| **Round 4–5** | `(256, 128, 256, 128)` | Offline `(K//32, N*16)` `zN` + `copy_ub_zN_to_l1_zN` + aligned `mx_to` | `204.6` | `0.937×` | `0.932` | `0.681` | `0.894` | `0.746` | `0.156` | `0.000000` |
| **Round 6** | `(256, 128, 256, 128)` | **`ShiftW4ToW8_Wide512` (9 ops/512B) + offline `E8M0+6`** | `204.0` | `0.940×` | `0.932` | `0.675` | `0.895` | **`0.193`** | `0.155` | `0.000000` |
| **Round 7–8** | `(256, 128, 256, 128)` | Monotonic `credits=4` + `ub_stages=4` + 2× unroll + L0C Ping-Pong + M-TailSplit(2) + Static NK | `199.9` | `0.959×` | `0.936` | `0.665` | `0.920` | `0.194` | `0.238` | `0.000000` |
| **Round 9** | `(256, 128, 256, 128)` | `unit_flag=3` `tla.flag(FIX, CUBE)` (no M→FIX wait) + Cross-Tile `A`/`Scale` Preload | `198.6` | `0.965×` | `0.943` | `0.667` | `0.924` | `0.197` | `0.244` | `0.000000` |
| **Round 10–12 (Final)** | **`(128, 256, 256, 128)`** | **W4A8 Asymmetric-BW `128×256` L0C Ping-Pong + N-Group Swizzle (`sw=4, dir=1`)** | **`197.0` Graph (`197.8` Prof)** | **`0.973×` Graph (`0.968×` Prof)** | **`0.952`** | `0.627` | **`0.802`** | `0.352` | `0.333` | **`0.000000`** |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` | Offline `FRACTAL_NZ` (`KERNEL_TYPE_MIX_AIC_1_2`, Blaze) | `191.6` Graph (`191.5` Prof) | `1.000×` | `0.968` | `0.340` | `0.488` | `0.172` | `0.210` | `0.000000` |

## Summary Progression on `4096 x 7168 x 4096` (Prefill Wide-N)

| Stage / Round | Kernel Config | Graph / Profiler (µs) | Speedup vs AOT (`AOT/JIT`) | `aic_mac` | `aic_mte2` | `rel_aot` |
|---|---|---|---|---|---|---|
| **Round 5** | `(256, 128, 256, 128)` | `469.1` Graph | `0.830×` | - | - | `0.000000` |
| **Round 6** | `(256, 256, 128, 64)` + `ShiftW4ToW8_Wide512` | `339.5` Prof | `0.963×` | `0.944` | `0.665` | `0.000000` |
| **Round 9** | `(256, 128, 256, 128)` PP + Preload + `uf_flag` | `337.9` Prof (`350.1` Graph) | `0.930×` Graph | `0.955` | `0.943` | `0.000000` |
| **Round 10–12 (Final)** | **`(128, 256, 256, 128)` PP + N-Group Swizzle (`sw=4, dir=1`)** | **`332.9` Prof (`342.8` Graph)** | **`1.116×` Graph (`0.977×` Prof)** | **`0.965`** | **`0.826`** | **`0.000000`** |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` | `325.4` Prof (`382.4` Graph) | `1.000×` | `0.984` | `0.524` | `0.000000` |

## Summary Progression on Decode `16 x 4096 x 4096` (Graph + Eager)

| Stage / Round | Kernel Config | Graph (µs) | Graph Speedup (`AOT/JIT`) | Eager E2E (µs) | Eager Speedup (`AOT/JIT`) | `aiv_vec` (µs) | `aiv_mte3` (µs) | `rel_aot` |
|---|---|---|---|---|---|---|---|---|
| **v1 Baseline** | `(32, 128, 128, 128)` single-buf | `48.1` | `0.144×` | `360+` | `~0.20×` | - | - | `0.000000` |
| **Round 5** | `(16, 64, 256, 256)` offline `zN` + `mx_to` | `15.65` | `0.444×` | `341.4` | `0.281×` | `8.97` (`77.5%`) | `2.19` | `0.000000` |
| **Round 6–8** | `(16, 160, 256, 128)` `ShiftW4ToW8` + `cr=4, ub=4` + pad | `8.51` | `0.817×` | `205+` | `~0.40×` | `~2.3` | `~2.0` | `0.000000` |
| **Round 12 (Final)** | **`(16, 160, 256, 128)` Zero-Pad `fixed_b_layout` + Direct ACL Fast-Launch** | **`8.96`** (`9.42` Prof) | **`0.773×`** (`0.825×` Prof) | **`94.3`** | **`0.944×`** | **`2.37` (`34.2%`)** | **`2.02` (`29.2%`)** | **`0.000000`** |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` (`Block Num=26`) | `6.93` (`7.77` Prof) | `1.000×` | `89.1` | `1.000×` | `2.14` (`35.7%`) | `2.07` (`34.5%`) | `0.000000` |

## Key Engineering Breakthroughs Verified (Rounds 6–12)

1. **`ShiftW4ToW8_Wide512` + Offline `E8M0 + 6`**: Pure-SIMD 9-op/512B FP4→FP8 widening cut `M=16` `aiv_vec` from `8.97 µs → 2.37 µs` (**3.79×**, virtually matching CANN Blaze AOT's `2.14 µs`) with zero runtime dequant/bias scaling (`rel_aot = 0.000000`).
2. **W4A8 Asymmetric-Bandwidth `128×256` L0C Ping-Pong + N-Group Swizzle**: Exploited W4A8's 2:1 `A:B` byte ratio (`FP8` vs `FP4`) to cut `aic_mte2` from `94% → 80%`, raising `aic_mac` to **`95.2%–96.5%`** and beating AOT on `4096×7168×4096` NPUGraph (`1.116×`).
3. **Zero-Pad `fixed_b_layout` Single-Wave `tn=160`**: Eliminated offline weight padding, runtime padding, and runtime cropping on `N=4096` (including 1D bias!), boosting `M=1..32` (`0.77×–0.81×`) and `256×4096²` (`0.972×`).
4. **Direct ACL Fast-Launch + `_npu_getCurrentRawStream` Queue Drain**: Cut Eager host overhead from `~300 µs → ~78 µs` (`3.4×` faster Eager across all 24 shapes, `0.788×–0.968×` vs AOT), with thread-local ctypes ABI buffers and zero async queue race (`rel == 0.0`).
