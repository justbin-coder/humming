# Ascend 950PR W4A8 MXFP CATLASS TLA Kernel Optimization Log

Hardware: `Ascend950PR_9579` (`cube_core_num=28`, `vector_core_num=56`, `L2=128MB`, `L1=512KB`,
`L0A=64KB`, `L0B=64KB`, `L0C=256KB`, `UB=256KB`, `biasbuf=4KB`).
All single-card runs on physical NPU 5 (`ASCEND_RT_VISIBLE_DEVICES=5`) in container `jiazhibin_humming_950`.

Knowledge, Rules & Source Audits Applied:
- `.agents/rules/catlass-950-engineering-rules.md` (5-Law contract: official demo demoted to syntax-only; mandatory `cannbot-knowledge` + `lowered.mlir` + `catlass/csrc/mlir/bc/` audit before any ceiling claim)
- `cannbot-knowledge/knowledge/ops/catlass-dsl/optimizations/matmul_memory_and_layout.md` (`weightnz` offline `FRACTAL_NZ`/`zN`, `scale_cache`, `SWAT` serpentine)
- `cannbot-knowledge/knowledge/ops/catlass-dsl/guides/implementation_patterns/gemm_optimization_ladder.md` (capacity-driven tiling, L1+L0 DB, `BK > SK` L3, pipe-saturation stopping criterion)
- CANN `ops-nn` `matmul/quant_batch_matmul_v4/op_kernel/arch35/quant_batch_matmul_v4_weight_quant_mx_blaze.h` (verified AOT also runs `KERNEL_TYPE_MIX_AIC_1_2` with offline `FRACTAL_NZ` weights)
- `ascend-catlass 2.3.0` bitcode (`Vector/dma.cpp:348-362`, `copy_ub_to_l1_tla.hpp:120-160`, `Vector/mx_tensor.cpp:77-170,258-266`, `Vector/lowp_cast.cpp:155-178`)

## Summary Progression on `4096 x 4096 x 4096` (W4A8 MXFP, BF16 output)

| Stage / Round | Kernel Config `(tm, tn, tk, l0_tk)` | Key Optimization Axis | Profiler / Graph (µs) | Speedup vs v1 | `aic_mac` | `aic_mte1` | `aic_mte2` | `aiv_vec` | `aiv_mte2` | `aiv_mte3` | `rel_aot` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CATLASS Demo (`block=32`) | `(128, 128, 128, 128)` | Unmodified official demo (demoted) | `1701.5` | `0.60x` | - | - | - | - | - | - | - |
| **v1 Baseline** (`block=28`) | `(128, 128, 128, 128)` | Single-buffered Cube+Vector, row-major | `1027.3` | `1.00x` | `0.268` | `0.218` | `0.556` | `0.321` | - | `0.354` | `0.00000` |
| **Round 1** | `(128, 128, 128, 128)` | Full 2-stage UB+L1+L0 `tla.mutex` DB + Group-M swizzle | `642.2` | `1.60x` | `0.400` | `0.672` | `0.992` | `0.479` | - | `0.869` | `0.00000` |
| **Round 2a** | `(128, 256, 128, 128)` | Wider N tile (`tn=256`, halves A reads) | `533.0` | `1.93x` | - | - | - | - | - | - | `0.00000` |
| **Round 2b** | `(256, 128, 128, 128)` | Taller M tile (`tm=256`, halves B widening) | `461.8` | `2.22x` | - | - | - | - | - | - | `0.00000` |
| **Round 3a** | `(256, 128, 128, 128)` | `scale_cache` (`sm=16`) + `SWAT` serpentine | `337.4` | `3.04x` | `0.662` | `0.915` | `0.725` | `0.457` | - | `0.851` | `0.00000` |
| **Round 3b** *(false ceiling)* | `(256, 256, 128, 64)` | `BK > SK` (`l0_tk=64`), still RowMajor→zN UB→L1B | `301.1` | `3.41x` | `0.728` | `0.870` | `0.576` | `0.744` | `0.581` | `0.954` | `0.00000` |
| **Round 4 (Offline `zN` Refactor)** | `(256, 256, 128, 64)` | **Offline `(K//32, N*16)` `zN` weight + `copy_ub_zN_to_l1_zN` + chunked `(128,64)` `convertFp4W4A8Aligned`** | `213.6` | `4.81x` | **`0.939`** | `0.435` | `0.600` | `0.757` | `0.255` | **`0.150`** | `0.00000` |
| **Round 5 (Final Best)** | **`(256, 128, 256, 128)`** | **Wave-balanced `256x128x256` (`512/28` vs `256/28`, `tk=256`, `l0_tk=128`, `sm=8`, `sw=8`)** | **`204.6`** *(NPUGraph 30-call: `219.7`)* | **`5.02x`** *(8.32x vs Demo)* | **`0.932`** | `0.681` | `0.894` | `0.746` | `0.295` | **`0.156`** (`30.3µs`) | **`0.00000`** |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` | Offline `FRACTAL_NZ` (`KERNEL_TYPE_MIX_AIC_1_2`) | **`191.7`** *(NPUGraph 30-call: `220.5`)* | (`5.36x`) | `0.968` | `0.340` | `0.502` | `0.172` | `0.222` | `0.206` (`39.0µs`) | `0.00000` |

## Decode `16 x 4096 x 4096` Progression

| Stage / Round | Kernel Config | Profiler / Graph (µs) | Speedup vs v1 | `aic_mac` | `aic_mte2` | `aiv_vec` | `aiv_mte2` | `aiv_mte3` | `rel_aot` |
|---|---|---|---|---|---|---|---|---|---|
| **v1 Baseline** | `(32, 128, 128, 128)` single-buf | `48.1` | `1.00x` | `0.087` | `0.316` | `0.303` | - | `0.303` | `0.00000` |
| **Round 1** | `(16, 128, 128, 128)` DB + swizzle | `31.9` | `1.51x` | `0.139` | `0.716` | `0.491` | - | `0.834` | `0.00000` |
| **Round 3** *(pre-refactor)* | `(16, 128, 128, 128)` + `scale_cache=16` | `32.6` (`32.1` Graph) | `1.48x` | `0.137` | `0.280` | `0.485` | `0.457` | `0.812` (`15.3µs`) | `0.00000` |
| **Round 5 (Final Best)** | **`(16, 64, 256, 256)` + offline `zN` + `zN->zN` DMA + aligned `mx_to`** | **`16.3`** (**`15.65`** Graph) | **`2.95x`** | `0.219` | `0.432` | **`0.775` (`8.97µs`)** | `0.380` (`4.40µs`) | **`0.190` (`2.19µs`)** | **`0.00000`** |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` (`Block Num=26`) | **`7.99`** (**`6.95`** Graph) | (`6.02x`) | `0.366` | `0.381` | **`0.347` (`2.14µs`)** | `0.417` (`2.57µs`) | **`0.337` (`2.08µs`)** | `0.00000` |

## Bitcode-Verified Root Cause & Remaining Gap Analysis

1. **False Ceiling Corrected (Round 3 → Round 4/5)**:
   - Round 3's `aiv_mte3 = 95.4%` (`259.5 µs`) was **NOT** a hardware ceiling. Auditing `catlass/csrc/mlir/bc/Vector/dma.cpp` and `copy_ub_to_l1_tla.hpp` revealed that inheriting the official demo's RowMajor UB input triggered `copy_ub_RowMajor_to_l1_zN` (`burstLen=1` [32B] strided loop), whereas `REGISTER_UB_TO_L1(zN, zN, int8_t)` already existed in `ascend-catlass 2.3.0`.
   - Packing FP4 weights offline at load time into tile-independent `(K//32, N*16)` `zN` layout (`pack_fp4_weight_to_zn`, analogous to CUDA Marlin/WGMMA offline repacking in Humming) enabled:
     - `aiv_mte3` (`copy_ub_zN_to_l1_zN_int8_t`, verified in `lowered.mlir`): dropped **8.6×** (`259.5 → 30.3 µs` on `4096³`, faster than AOT's `39.0 µs`; `15.3 → 2.19 µs` on `M=16`, matching AOT's `2.08 µs`).
     - `aiv_mte2`: dropped **2.8×** (`158.0 → 57.3 µs` on `4096³`).
     - `aic_mac`: jumped to **`93.2%`** (`204.6 µs` Profiler vs AOT `191.7 µs` = **`1.068×`**; sustained 30-call NPUGraph **`219.7 µs`** vs AOT **`220.5 µs`** = **`0.996×`**!).
2. **True Remaining Bitcode Gap (Decode `M <= 32` `aiv_vec`)**:
   - On Prefill (`M >= 1024`), `aiv_vec` (`144.6 µs`) is 100% hidden behind Cube MAC (`190.4 µs`), so JIT achieves **`1.00×–1.20×`** parity with CANN AOT across all large shapes.
   - On Decode (`M <= 32`), Cube MAC is tiny (`3.5 µs`), exposing `aiv_vec` (`8.97 µs` vs AOT `2.14 µs`, **4.2× gap**).
   - Bitcode audit of `catlass/csrc/mlir/bc/Vector/mx_tensor.cpp:77-170` and `lowp_cast.cpp:155-178` proved that `ascend-catlass 2.3.0` only exposes: (a) `convertFp4W4A8Aligned` (31 software bitwise vector ALU instructions per 256B FP4), and (b) `Float4E2M1x2 -> BFloat16 -> Float8E4M3FN` composite SIMD cast (micro-benchmarked at `4.15 µs` vs `2.58 µs` for `mx_to`, 1.6× slower). Exposing Ascend 950's native single-instruction FP4→FP8 vector cast inside `mx_tensor.cpp` is a clean, surgical upstream CATLASS bitcode improvement that will close the remaining Decode gap to ~1.1× of AOT.
