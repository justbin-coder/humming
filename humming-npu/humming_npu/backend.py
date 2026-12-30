"""Ascend 950 HummingBackend implementation backed by CATLASS Python TLA DSL."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any

import torch
from humming import dtypes
from humming.backends.base import DeviceInfoProtocol, HummingBackend

from humming_npu.device import NpuDeviceInfo, query_npu_device_info
from humming_npu.kernels.w4a4_mxfp4_tla import register_w4a4_npu_custom_ops
from humming_npu.kernels.w4a8_mxfp_tla import dtype_to_id, register_npu_custom_ops
from humming_npu.transform.w4a4_mxfp4 import transform_w4a4_mxfp4_tensors
from humming_npu.transform.w4a8_mxfp import transform_w4a8_mxfp_tensors
from humming_npu.tune.heuristics_950 import get_ascend950_heuristics_config


@torch.compiler.assume_constant_result
def _parse_layer_meta(layer_config: str) -> tuple[int, bool]:
    cfg = json.loads(layer_config)
    c_dtype = dtypes.DataType.from_str(cfg["c_dtype"])
    a_dtype = dtypes.DataType.from_str(cfg["a_dtype"])
    return dtype_to_id(dtypes.torch_dtype_map[c_dtype]), (a_dtype == dtypes.float4e2m1)


@torch.compiler.assume_constant_result
def _parse_tuning_override(tuning_config: str | None) -> tuple[int, int, int, int, int]:
    if not tuning_config:
        return 0, 0, 0, 28, 0
    parsed = json.loads(tuning_config)
    if isinstance(parsed, dict):
        return (
            int(parsed.get("tm", 0)),
            int(parsed.get("tn", 0)),
            int(parsed.get("tk", 0)),
            int(parsed.get("block_num", 28)),
            int(parsed.get("swizzle_m", 0)),
        )
    return 0, 0, 0, 28, 0


class NpuHummingBackend(HummingBackend):
    """Huawei Ascend 950 backend plugin registered via entry_points('humming.backends')."""

    name: str = "ascend"
    device_type: str = "npu"
    priority: int = 10

    def __init__(self) -> None:
        self._device_info_cache: dict[int, NpuDeviceInfo] = {}
        register_npu_custom_ops()
        register_w4a4_npu_custom_ops()

    @classmethod
    def is_available(cls) -> bool:
        return hasattr(torch, "npu") and bool(torch.npu.is_available())

    def get_current_device_index(self) -> int:
        return int(torch.npu.current_device()) if self.is_available() else 0

    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol:
        idx = self._resolve_index(device)
        info = self._device_info_cache.get(idx)
        if info is None:
            info = query_npu_device_info(idx)
            self._device_info_cache[idx] = info
        return info

    @contextmanager
    def device_context(self, device: int | torch.device | None):
        if device is None or not self.is_available():
            yield
            return
        idx = self._resolve_index(device)
        with torch.npu.device(idx):
            yield

    def is_schema_compatible(
        self,
        input_schema: Any,
        weight_schema: Any,
        *,
        param_dtype: torch.dtype | None = None,
        device: int | torch.device | None = None,
    ) -> bool:
        if param_dtype is not None and param_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False

        # Supported Ascend 950 MXFP baselines:
        # 1. W4A4 MXFP4 (MXFP4 weight x MXFP4 activation, E8M0 group_size=32, pure Cube)
        # 2. W4A8 MXFP  (MXFP4 weight x MXFP8 activation, E8M0 group_size=32, ShiftW4ToW8)
        is_mxfp4_weight = (
            weight_schema.b_dtype == dtypes.float4e2m1
            and weight_schema.bs_dtype == dtypes.float8e8m0
            and int(weight_schema.weight_scale_group_size) == 32
            and not weight_schema.has_zero_point
        )
        is_supported_mx_input = (
            input_schema.a_dtype in (dtypes.float4e2m1, dtypes.float8e4m3)
            and int(input_schema.input_scale_group_size) == 32
            and input_schema.input_scale_dtype in (None, dtypes.float8e8m0)
        )
        return is_mxfp4_weight and is_supported_mx_input

    def transform_tensors(
        self,
        layer_config: Any,
        tensors: dict[str, torch.Tensor],
        *,
        already_padded: bool = False,
        allow_inplace: bool = False,
    ) -> dict[str, torch.Tensor]:
        if getattr(layer_config, "a_dtype", None) == dtypes.float4e2m1:
            return transform_w4a4_mxfp4_tensors(
                layer_config,
                tensors,
                already_padded=already_padded,
                allow_inplace=allow_inplace,
            )
        return transform_w4a8_mxfp_tensors(
            layer_config,
            tensors,
            already_padded=already_padded,
            allow_inplace=allow_inplace,
        )

    def get_heuristics_config(
        self,
        layer_config: Any,
        *,
        shape_m: int | None = None,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        gemm_type: Any = "dense",
        device: int | torch.device | None = None,
    ) -> dict[str, Any] | list[Any]:
        info = self.get_device_info(device)
        cube_cores = int(getattr(info, "cube_core_num", 28))
        return get_ascend950_heuristics_config(
            layer_config,
            shape_m=shape_m,
            gemm_type=gemm_type,
            cube_core_num=cube_cores,
        )

    def process_input(
        self,
        inputs: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        quant_mode = kwargs.get("quant_mode", "none")
        if quant_mode == "none":
            return inputs, None, None

        import torch_npu  # noqa: PLC0415

        quant_dtype = kwargs.get("quant_dtype", "float8e4m3")
        group_size = int(kwargs.get("quant_group_size") or 32)
        if quant_dtype == "float8e4m3" and group_size == 32:
            qx, scale = torch_npu.npu_dynamic_mx_quant(
                inputs.contiguous(),
                axis=-1,
                round_mode="rint",
                dst_type=torch.float8_e4m3fn,
                block_size=32,
            )
            return qx, scale, None
        if quant_dtype == "float4e2m1" and group_size == 32:
            qx, scale = torch_npu.npu_dynamic_mx_quant(
                inputs.contiguous(),
                axis=-1,
                round_mode="rint",
                dst_type=torch_npu.float4_e2m1fn_x2,
                block_size=32,
            )
            return qx, scale, None

        raise NotImplementedError(
            f"Unsupported Ascend 950 process_input config: quant_mode={quant_mode}, "
            f"quant_dtype={quant_dtype}, group_size={group_size}"
        )

    def gemm(
        self,
        *,
        layer_config: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        assert weight_scale is not None, "weight_scale is required for Ascend 950 W4A8 MXFP GEMM"
        input_scale = kwargs.get("input_scale")
        assert input_scale is not None, "input_scale is required for Ascend 950 W4A8 MXFP GEMM"

        bias = kwargs.get("bias")
        outputs = kwargs.get("outputs")
        tuning_config = kwargs.get("tuning_config")
        out_dtype_id, is_w4a4 = _parse_layer_meta(layer_config)
        tm, tn, tk, block_num, swizzle_m = _parse_tuning_override(tuning_config)

        op = torch.ops.humming.npu_w4a4_mxfp4_gemm if is_w4a4 else torch.ops.humming.npu_w4a8_mxfp_gemm
        result = op(
            inputs,
            input_scale,
            weight,
            weight_scale,
            bias,
            out_dtype_id,
            tm,
            tn,
            tk,
            block_num,
            swizzle_m,
        )
        if outputs is not None:
            outputs.copy_(result)
            return outputs
        return result

    def _resolve_index(self, device: int | torch.device | None) -> int:
        if device is None:
            return self.get_current_device_index()
        if isinstance(device, int):
            return device
        return device.index if device.index is not None else self.get_current_device_index()
