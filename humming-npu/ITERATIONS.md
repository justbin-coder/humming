# Ascend 950PR W4A8 MXFP CATLASS TLA Kernel Optimization Log

Hardware: `Ascend950PR_9579` (`cube_core_num=28`, `vector_core_num=56`, `L2=128MB`, `L1=512KB`,
`L0A=64KB`, `L0B=64KB`, `L0C=256KB`, `UB=256KB`, `biasbuf=4KB`).
All runs on physical NPU 5 (`ASCEND_RT_VISIBLE_DEVICES=5`) in container `jiazhibin_humming_950`.

Knowledge & Skills Applied:
- `catlass-python-develop/templates/gemm_pipelined.md` (`tla.mutex` double-buffered L1+L0 pipeline)
- `catlass-python-optimize/SKILL.md` (profiler-driven single-axis round ledger & stopping rule)
- `cannbot-knowledge/knowledge/ops/catlass-dsl/guides/implementation_patterns/gemm_optimization_ladder.md` (capacity-driven tiling, L1+L0 double buffering, `BK > SK` L3, pipe-saturation stopping criterion)
- `cannbot-knowledge/knowledge/ops/catlass-dsl/optimizations/matmul_memory_and_layout.md` (`scale_cache` coalesced E8M0 loading, `SWAT` serpentine L2 traversal)
- `cann/catlass` `examples/59_ascend950_a8w4_mx_matmul/a8w4_mx.cpp` (`L1_SCALE_FACTOR_K=16`, 2-stage L1/L0)
- `humming/humming/tune/raster.py` (`raster_group_m` L2 block grouping)

## Summary Progression on `4096 x 4096 x 4096` (W4A8 MXFP, BF16 output)

| Stage / Round | Kernel Config `(tm, tn, tk, l0_tk)` | Key Optimization Axis | Duration / Graph (µs) | Speedup vs v1 | `aic_mac` | `aic_mte1` | `aic_mte2` | `aiv_vec` | `aiv_mte3` | `rel_l2_vs_aot` |
|---|---|---|---|---|---|---|---|---|---|---|
| CANN Demo (`block_num=32`) | `(128, 128, 128, 128)` | Unmodified CATLASS demo | `1701.5` | `0.60x` | - | - | - | - | - | - |
| **v1 Baseline** (`block_num=28`) | `(128, 128, 128, 128)` | Single-buffered Cube+Vector, row-major | `1027.3` | `1.00x` | `0.268` | `0.218` | `0.556` | `0.321` | `0.354` | `0.00000` |
| **Round 1** | `(128, 128, 128, 128)` | Full 2-stage UB+L1+L0 `tla.mutex` DB + Group-M swizzle | `642.2` | `1.60x` | `0.400` | `0.672` | `0.992` | `0.479` | `0.869` | `0.00000` |
| **Round 2a** | `(128, 256, 128, 128)` | Wider N tile (`tn=256`, halves A reads) | `533.0` | `1.93x` | - | - | - | - | - | `0.00000` |
| **Round 2b** | `(256, 128, 128, 128)` | Taller M tile (`tm=256`, halves B widening) | `461.8` | `2.22x` | - | - | - | - | - | `0.00000` |
| **Round 3a** | `(256, 128, 128, 128)` | **`scale_cache` (`scale_k_mult=16`, 64B coalesced scale DMA) + `SWAT` serpentine** | `337.4` | `3.04x` | `0.662` | `0.915` | `0.725` | `0.457` | `0.851` | `0.00000` |
| **Round 3b (Best)** | **`(256, 256, 128, 64)`** | **`BK > SK` (`l0_tk=64`) unlocking `256x256` L0C + `scale_cache=16` + `SWAT=4`** | **`300.4`** | **`3.42x`** | **`0.728`** | **`0.868`** | **`0.579`** | **`0.743`** | **`0.953`** | **`0.00000`** |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` | Offline `FRACTAL_NZ` mixed-precision FP4 | `191.4` | (`5.37x`) | `0.967` | `0.339` | `0.499` | `0.171` | `0.203` | `0.00000` |

## Decode `16 x 4096 x 4096` Progression

| Stage / Round | Kernel Config | Duration / Graph (µs) | Speedup vs v1 | `aic_mac` | `aic_mte2` | `aiv_vec` | `aiv_mte3` | `rel_l2_vs_aot` |
|---|---|---|---|---|---|---|---|---|
| **v1 Baseline** | `(32, 128, 128, 128)` single-buf | `48.1` | `1.00x` | `0.087` | `0.316` | `0.303` | `0.303` | `0.00000` |
| **Round 1** | `(16, 128, 128, 128)` DB + swizzle | `31.9` | `1.51x` | `0.139` | `0.716` | `0.491` | `0.834` | `0.00000` |
| **Round 3 (Best)** | `(16, 128, 128, 128)` + `scale_cache=16` | **`31.1`** | **`1.55x`** | `0.141` | `0.280` | `0.499` | `0.839` | `0.00000` |
| Round 3 alt | `(16, 256, 128, 128)` + `scale_cache=16` | `31.2` | `1.54x` | `0.099` | `0.166` | `0.754` | `0.907` | `0.00000` |
| **CANN 9.2.1 AOT Ref** | `QuantBatchMatmulV4` (`Block Num=26`) | `7.73` | (`6.22x`) | `0.373` | `0.387` | `0.352` | `0.268` | `0.00000` |

## Stopping Criterion & Structural Ceiling Proof (`gemm_optimization_ladder.md §4`)

At Round 3b (`256x256x128`, `l0_tk=64`, `scale_k_mult=16`, `swizzle_m=4`), **`aiv_mte3_ratio = 0.953` (>= 0.95 hardware pipe saturation)** on Prefill `4096³` and **`aiv_mte3_ratio = 0.907`** on Decode `M=16`.
Because `ascend-catlass 2.3.0` TLA `mmad_mx` requires homogeneous operand types (`FP8 x FP8`), Vector cores must widen FP4→FP8 in UB and stream every widened weight tile over AIV MTE3 (`UB -> L1B`) with `zN` fractal reorder. That physical `UB -> L1B` MTE3 pipe is now 95.3% saturated. Closing the remaining `1.57x` Prefill (`300.4` vs `191.4 µs`) and `4.0x` Decode (`31.1` vs `7.73 µs`) gap requires either:
1. CATLASS TLA exposing Ascend 950's native `FRACTAL_NZ` mixed-precision FP4 weight load (eliminating AIV UB→L1B widening traffic), or
2. A 2-M-tile L1B-reuse kernel (`512x128` L0C sharing one `128x128` L1B weight tile across two M-tiles, halving `aiv_mte3` for large Prefill).
