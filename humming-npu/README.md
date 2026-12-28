# humming-npu

面向 **Huawei Ascend 950** 的 `vllm-project/humming` 硬件后端插件包，通过 Python `entry_points("humming.backends")` 自动向 `humming` 注册，核心算子基于 **`cann/catlass` Python DSL (`ascend-catlass-dsl`)** 实现。

## 模块结构

- `humming_npu/backend.py`：`NpuHummingBackend` 插件入口实现
- `humming_npu/device.py`：Ascend 950 设备信息与流管理封装
- `humming_npu/cache.py`：借鉴 DeepJIT 的多进程原子分布式磁盘缓存层
- `humming_npu/transform/`：离线权重重排与 Scale 转换
- `humming_npu/kernels/`：Dense / MoE 量化 GEMM 与 `process_input` 算子实现
- `humming_npu/tune/`：Ascend 950 调优启发式（Heuristics）策略
