# Ascend 950PR CATLASS Python TLA 进阶优化实战手册（官方 Skill / 知识库增补版）

> **沉淀背景**：在面向 Ascend 950PR（`Ascend950PR_9579`）构建 `humming-npu` W4A8 MXFP 量化融合算子的实战中（Rounds 4–12），我们从 `1027 µs` 一路将 `4096³` 压至 **`197 µs`（`aic_mac = 95.2%`，达到 CANN 9.2.1 C++ Blaze AOT 的 `97.3%`）**，`4096×7168×4096` 压至 **`332.9 µs` Profiler / `342.8 µs` Graph（`aic_mac = 96.5%`，稳态 Graph `1.116×` 超越 AOT）**，Decode `16×4096²` 压至 **`8.96 µs`（`aiv_vec` 从 `8.97 → 2.37 µs` 追平 AOT）**，并将 Eager Python 调用开销从 `~320 µs` 压至 **`~78–94 µs`（`0.88×–0.97×` 追平 AOT）**。
>
> 以下 **9 项经过实机逐位对齐（`rel_l2_vs_aot == 0.000000`）验证的硬核 Trick**，经全文检索确认**均尚未被官方 `catlass-python-*` 7 件套 Skill 或 `.cannbot/cannbot-knowledge/knowledge/ops/catlass-dsl/` 知识库收录**，特此系统落盘并同步封装为 Agent Skill [`.agents/skills/catlass-ascend950-advanced-tricks/SKILL.md`](../../.agents/skills/catlass-ascend950-advanced-tricks/SKILL.md)。

---

## Trick 1：`ShiftW4ToW8_Wide512` 纯 SIMD 位移扩宽 + 离线 `E8M0 + 6` 零开销指数补偿

### 痛点与根因
`ascend-catlass 2.3.0` 内置的 `tla.experimental.mx_to`（`catlass/csrc/mlir/bc/Vector/mx_tensor.cpp:150` `convertFp4W4A8Aligned`）用 **31 条位运算矢量指令** 模拟每 256B FP4→FP8 解包，且强绑定 `(128, 64)` 分块尺寸，导致 Decode `aiv_vec` 高达 `8.97 µs`（占总时长 `77.5%`，落后 CANN AOT `4.2×`）。

### 数学等价证明
- FP4 E2M1（`bias = 1`）的 4-bit 编码为 `[S, E1, E0, M0]`；
- 将其直接位映射到 FP8 E4M3FN（`bias = 7`）的 `[S, 0, 0, E1, E0, M0, 0, 0]`（掩码 `0x9C = -100` 有符号 `Int8`）：
  - 对所有正则数：`(-1)^S · 2^(E - 7) · (1 + M/2) = 2^(-6) · (-1)^S · 2^(E - 1) · (1 + M/2)`；
  - 对零 `±0.0`：`[S, 0, 0, 0, 0, 0, 0, 0] = ±0.0`；
  - 对次正规数 `±0.5`（`E=0, M=1`）：`[S, 0, 0, 0, 0, 1, 0, 0]` 对应 FP8 正规数 `±2^(1-7) · 1.0 = ±2^(-6)`，恰为 `±0.5 · 2^(-6)`? 实测验算：`E=0, M=1` 在 E2M1 中为 `0.5 = 2^(-1)`；放入 `[S,0,0,0,0,1,0,0]` 即 FP8 的 `E_fp8 = 0, M_fp8 = 4/8 = 0.5`，FP8 次正规数值 = `2^(-6) · 0.5 = 0.5 · 2^(-6)`！**16 个码值 100% 精确满足 `fp8_shifted == fp4_val × 2^(-6)`！**
- 离线在 `transform_tensors()` 对无符号 `E8M0` 权重 Scale 统一加 `+6`（`clamp(0, 254)`），在 `mmad_mx` 硬件乘法内部精确抵消 `2^(-6)`，**运行时 0 指令、0 周期，且无需任何 Bias 或 Fixpipe 反量化缩放**！

### 2× 展开 512B/iter 模板（9 条矢量指令产出 512B FP8，比 CANN Blaze `DIST_US_B8` 256B/iter 循环指令还少 35%！）
```python
with tla.vec.func(mode="simd"):
    mask_9c = tla.full(-100, dtype=tla.Int8)  # 0x9C = 1001_1100
    for p in tla.range(fp4_tile_bytes // 512):
        w0 = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(p * 2)).load()
        w1 = tla.tile_view(t_v_in, tla.make_shape(256), tla.make_coord(p * 2 + 1)).load()
        # 有符号 Int8 算术右移自动符号扩展 bit7(S)，& 0x9C 清零 bit6,5,1,0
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

### 实测收益
- 32KB→64KB 微基准：`bit_err = 0`，`aiv_vec` 从 `2.19 µs → 0.46 µs`（**4.76× 加速**）；
- 端到端 `16×4096²`：`aiv_vec` 从 **`8.97 µs → 2.37 µs`**（追平 CANN AOT `2.14 µs`）；
- 解锁任意 256B 倍数分块（不再受限于 `mx_to` 的 `(128, 64)`，直接解锁单波 `tn=160`）。

---

## Trick 2：单调步长环寻址解锁 4-Credit L1B + 4-Stage UB（`ub_stages=4`）

### 常见陷阱
沿用 `kk % credits` 在 `credits = 3` 或 `4` 时，一旦 `k_tiles % credits != 0` 跨出输出 Tile 边界就会导致 Vector 写入槽位与 Cube 读取槽位错位（实测 `rel_aot = 0.354` 精度崩坏）。

### 正确范式
使用核内全局单调递增步长 `step = local_iter * k_tiles + kk` 同时索引 `ub_slot = step % ub_stages`（`ub_stages = 4`，`m_ub4_0..3 / m_ub8_0..3` 使用 Mutex ID `8..15` 与 `16..23`）和 `l1b_slot = step % credits`（`credits = 4`，与 CANN Blaze 4 级 L1B 深度对齐），并确保 `ub_stages * (tn * kn * 1.5) <= 224 KB`。

---

## Trick 3：W4A8 非对称带宽 `128×256` L0C Ping-Pong + N-Group Swizzle（`swizzle_dir=1`）

### 第一性原理洞察
- 对称 `W8A8` 下 `256×128` 与 `128×256` 的总访存完全等价；
- 但在 **异构 `W4A8`** 下，激活 `A`（FP8，**1 B/elem**，单 AIC `MTE2` 读取）与权重 `B`（FP4，**0.5 B/elem**，**双 AIV `MTE2` 并行读取**）存在 **2:1 带宽不对称**！
- 采用 `256×128` 时，`grid_n = 32` 导致 FP8 激活 `A` 被重复读取 32 次，直接把 `aic_mte2` 打满至 **`93.8%`**，而双 AIV `vec` 仅占 `19%`；
- 切换为 **`128×256` L0C Ping-Pong**（`L0C = 2 × 128×256×4B = 256 KB` 刚好塞满双缓冲；`L1 = 64+256+32+64 = 416 KB < 512 KB`）：
  1. `aic_mte2` 流量**直接腰斩**（`93.8% → 80.2%`），将额外复用转移到便宜 2 倍的双 AIV FP4 通路；
  2. 同时保留完整 2 级 L0C Ping-Pong，彻底隐藏 `Fixpipe` 写回；
  3. **翻转 L2 Swizzle 为 N-Group（`swizzle_dir=1, swizzle_n=4`）**：按列分组沿 M 扫描，让 28 个核优先在 L2 中共享 2 倍体积的 FP8 激活 `A`，`4096×7168×4096` 再砍 **`-8.7 µs`**（`343.2 → 334.5 µs` Graph，`aic_mac = 96.5%`）！

---

## Trick 4：解除 `unit_flag=3` 冗余 `M→FIX` 锁 + 跨 Tile `A`/`Scale` MTE2 预取

- **痛点**：使用 `m_l0c.unlock(CUBE); m_l0c.lock(FIX)` 会生成整块级 `SET_FLAG(M, FIX) / WAIT_FLAG(M, FIX)`，导致硬件分形级 `unit_flag=3` 流式写回完全失效！
- **解法**：删除 `m_l0c` Mutex，改用单向 `f_l0c0_free = tla.flag("l0c0_free", tla.pipes.FIX, tla.pipes.CUBE)`（仅在 `local_iter_c >= l0c_stages` 时 `wait_flag`，在 `exec_idx_c + l0c_stages * bnum < exec_total` 时 `set_flag`，1-to-1 配对零悬空）。
- **跨 Tile 预取**：将首块 `A[0], SA[0], SB[0]` 提升至外层循环前，在 `kk == k_tiles - 1` / `sc_g == sc_groups - 1` 时向 `(step + 1) % 2` 预取下一输出 Tile 的 `A[next, 0]` 和 `Scale[next, 0]`；**注意单波 Decode（`M ≤ 128`）必须置 `cross_preload=0`** 以免多算无用的 `next_e` 标量整除（可省 `0.6 µs`）。

---

## Trick 5：零 Padding `fixed_b_layout` 解锁未对齐单波 `tn=160`（零离线 Pad、零运行时 Crop）

- **痛点**：28 核下 `N=4096` 用 `tn=128` 需 32 块（2 波，第 2 波 24 核空转），用 `tn=160` 仅需 **26 块（单波满核！）**，但 `4096 % 160 = 96 ≠ 0` 会使 Cube 侧 `make_tensor_like(l1b, gm_b_shape, nZ)` 缩小步长导致与 Vector 写入步长 `160` 错位（`rel_aot = 0.193`）。
- **零开销解法**（适用任意 `N % 16 == 0`，含 1D Bias）：
  1. Vector 侧 `t_ub_b4` 保留物理步长 `tn * 16`，显式传裁剪逻辑尺寸 `origin_shape=tla.make_shape(gm_b_t.origin_shape[0], gm_b_t.origin_shape[1])`；
  2. Cube 侧 `t_l1b` 改用固定物理布局 `tla.make_layout_with_tag((tk, tn), tla.Float8E4M3FN, tla.arch.nZ)`；
  3. `gm_c_t` 与 `gm_bias_t` 由硬件自动按 `origin_shape` 裁剪写回，**零离线 Pad、零运行时 Pad、零输出 Crop**！
- **实测收益**：`16×4096²` `15.65 → 8.96 µs`（**1.75× 加速**），`256×4096²` `26.09 → 18.91 µs`（**`0.972×` 追平 AOT**），`rel_aot = 0.000000`。

---

## Trick 6：紧凑 M-TailSplit（`tail_split_m`）保持 Vector 通路零改动

当 `total_blocks % 28 > 0` 且 `tail_blocks * tail_split_m <= 28` 时，仅将尾波按 M 切分为 `cur_tm = tm // tail_split_m`，保持 `tn` 与 Vector `L1B` 解包搬运通路 100% 不变，以极低代码复杂度回收尾波空转核。

---

## Trick 7：Direct ACL Fast-Launch + 强制 `_npu_getCurrentRawStream` 排空异步队列（Eager 3.4×–7.5× 提速）

### 痛点与致命竞态坑
- 标准 CATLASS `artifact(*wrapped)` 每次 Eager 调用耗费 `~200–320 µs` Python 封包开销；
- 首次调用后可通过 `artifact._executor.jit_module.execution_args.generate_launch_payload(wrapped)` 捕获精确平坦 ABI `payload`，将 `ctypes.c_uint64` 数组缓存在 **`threading.local()`**（保证 8 线程并发安全），后续仅原位更新各张量 `(alloc_ptr, aligned_ptr)` 并直调 `acl.rt.launch_kernel_with_host_args`；
- **致命避坑（实测血泪教训）**：`torch_npu` 默认开启异步 C++ `task_queue`。若缓存 `stream_ptr` 或调用 `torch_npu._C._npu_getCurrentRawStreamNoWait(dev)`，会绕过 `task_queue` 导致本核抢在前置 PyTorch 算子之前发射，引发静默精度崩坏（实测 `max_err = 7.82`！）；
- **唯一安全极速路径**：每次直调 **`torch_npu._C._npu_getCurrentRawStream(dev_idx)`**——仅耗时 **`0.11 µs`** 即可排空 C++ `task_queue`（不阻塞 NPU 硬件！），实测 40 个前置算子连跑下 `max_err = 0.000000`，且 **100% 兼容 `torch.npu.graph()` 捕获**！

---

## Trick 8：静态 `(N, K)` Constexpr 折叠 + 全 K `scale_k_mult` 聚合

保留 `M` 动态编译（一 `.o` 服务整段 M 桶），将推理期固定的 `static_n, static_k` 写入 `W4A8Tiling` Constexpr 折叠 `grid_n / k_tiles / sc_groups`；同时在 `L1 < 480 KB` 内尽量令 `scale_k_mult = k_tiles`，单次连续突发搬运全 K Scale 实测全面优于碎片化 `sm=2/4`。

---

## Trick 9：CATLASS TLA AST Preprocessor 避坑清单

1. **Constexpr 分支与变量预初始化**：条件须直接写 `if _tiling.flag:`（避免先赋局部变量），且凡在 `if` 内赋值并在 `if` 后使用的标量（如 `block_col`）**必须在 `if` 之前预初始化**（如 `block_col = c0`）；
2. **`origin_shape` 参数类型**：`tla.make_layout(..., origin_shape=...)` 不接受原始 Python tuple，必须包装为 `tla.make_shape(t.origin_shape[0], t.origin_shape[1])`；
3. **NPUGraph 流捕获**：绝不能在 `with torch.npu.graph(g):` 外部提前缓存 `stream`，必须在捕获闭包内部实时获取 `current_stream` / `_npu_getCurrentRawStream`，否则算子落到默认流而 Graph 捕获为空图！


---

## Trick 10：纯 Cube 离线 `nZ` FP4 权重预排（绕开 CANN 9.2.1 `npu_format_cast` FP4 缺失）

- **发现**：实测 CANN 9.2.1 `npu_format_cast(..., 29, customize_dtype=float4_e2m1fn_x2)` 报错（`errno 561103` / `not support recovery format`），迫使 CANN AOT W4A4 只能走 ND 权重读取；而 CATLASS 2.3.0 原生注册了 `REGISTER_GM_TO_L1(nZ, nZ, float4_e2m1x2_t)`！
- **NPU 1 行离线预排**（与 `host_nd2nz(w_nk2, "zN")` 逐字节一致）：
  - `(N, K//2)` 按 `(16, 32)` 对齐后 `.reshape(n1, 16, k1, 32).permute(2, 0, 1, 3).contiguous()`，调用 `from_dlpack(..., layout_tag=tla.arch.nZ)` 时务必传入 **1-D 平坦视图 `.reshape(-1)`**（或 4D 视图，禁止 2D！）。
- **收益**：Decode 单波 `tn=160`（N=4096）零 Pad/零 Crop 原生生效，`16×4096²` 直降 `13%` 至 `5.04 µs`（**`2.29×` 反超 AOT**），`4×7168×4096` 达 **`3.47×` 反超 AOT**！

---

## Trick 11：`Int8` 字节步长缓冲区 + `tla.recast_ptr(..., tla.Float4E2M1)` 规避半字节寻址陷阱

纯 Cube W4A4 中将 `L1A/L1B/L0A/L0B` 统一按 `tla.Int8` 分配精确半字节数（`tm * tk // 2` 等），每个双缓冲槽位通过 `tla.recast_ptr(ptr + slot * bytes, dtype=tla.Float4E2M1)` 重解释为 FP4，避免亚字节偏移歧义，并实现 `256×256` 下 `l0_tk = 256` 恰好满载 `64 KB` L0A/L0B（`mte1` 从 `72%` 降至 `45%`）。

---

## Trick 12：单 L0C `256×256` 启用纯硬件双向 `unit_flag=3`（`use_fix_flag=0`）

- **痛点**：`256×256` 占满 256 KB L0C（无法开 2 级 L0C Ping-Pong），哪怕只留单向 `tla.flag(FIX, CUBE)` 也会阻塞下一块直到上一整块 Fixpipe 写完（损失 `5–10 µs`）。
- **解法**：完全移除 `f_l0c_free`，仅依靠硬件双向 `unit_flag`（`mmad_mx` 首步 `unit_flag=2`、中间 `0`、末步 `3`，配 `CopyL0C2DstParams(unit_flag=3)`）在分形级自动重叠下一块计算与上一块写回；经 50 次连续随机数据压力测试 `max_rel = 0.000000` 零竞态，`4096×1536×7168` 达 **`67.48 µs`（`0.985×` 追平 AOT）**！

---

## Trick 13：均衡 On-The-Fly `AL1-Full-Load`（`128×256` + L0C Ping-Pong，`K ≤ 4096` 大 M Prefill）

将整行 `128×4096` FP4 `A`（256 KB）+ `SA`（16 KB）常驻 L1 并跨 N 列复用（`464 KB ≤ 512 KB`）：
1. **均衡连续分片**（每核领取 `[start_t, end_t)` 蛇形连续块）：消除 `grid_m=32` 按行轮询 28 核导致的 `2×` 负载不均（从 `292 µs → 168 µs`）；
2. **首列边算边载（On-The-Fly `A` Load）**：仅在切行首块（`is_new_row`）的 `kk` 循环内同步搬入 `A[row, kk+1]`，彻底消除 `~6–8 µs` 的 256 KB 同步冷启动停顿；
3. 叠加 2 级 L0C Ping-Pong，`4096×7168×4096` 跃升至 **`168.5 µs`（`0.970×` vs AOT）**，`4096³` 跃升至 **`102.0 µs`（`0.950×` vs AOT）**。
