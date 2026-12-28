from __future__ import annotations

import contextlib
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import torch

from humming.backends.base import DeviceInfoProtocol, HummingBackend

if TYPE_CHECKING:
    from humming.config import GemmType, LayerConfig
    from humming.schema import HummingInputSchema, HummingWeightSchema


class CudaBackend(HummingBackend):
    """Built-in CUDA backend delegating directly to existing Humming CUDA paths."""

    name = "cuda"
    device_type = "cuda"
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        is_hip = getattr(torch.version, "hip", None) is not None
        return torch.cuda.is_available() and not is_hip

    def get_current_device_index(self) -> int:
        return torch.cuda.current_device()

    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol:
        from humming.device import DeviceInfo

        return DeviceInfo(device)

    def device_context(self, device: int | torch.device | None) -> AbstractContextManager[None]:
        if device is None:
            return contextlib.nullcontext()
        return torch.cuda.device(device)

    def check_device(self, layer_config: LayerConfig, device: int | torch.device) -> None:
        from humming.device import DeviceInfo

        actual_sm = DeviceInfo(device).sm_version
        if actual_sm != layer_config.sm_version:
            raise RuntimeError(
                f"LayerConfig targets sm{layer_config.sm_version}, but the input is on sm{actual_sm}; "
                "transform the layer separately for each GPU architecture"
            )

    def is_schema_compatible(
        self,
        input_schema: HummingInputSchema,
        weight_schema: HummingWeightSchema,
        *,
        param_dtype: torch.dtype | None = None,
        device: int | torch.device | None = None,
    ) -> bool:
        from humming.schema.humming import _is_cuda_humming_schema_compatible

        return _is_cuda_humming_schema_compatible(input_schema, weight_schema, param_dtype)

    def transform_tensors(
        self,
        layer_config: LayerConfig,
        tensors: dict[str, torch.Tensor],
        *,
        already_padded: bool = False,
        allow_inplace: bool = False,
    ) -> dict[str, torch.Tensor]:
        from humming.transform import _transform_cuda_humming_tensors

        return _transform_cuda_humming_tensors(
            layer_config,
            tensors,
            already_padded=already_padded,
            allow_inplace=allow_inplace,
        )

    def get_heuristics_config(
        self,
        layer_config: LayerConfig,
        *,
        shape_m: int | None = None,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        gemm_type: str | GemmType | None = "dense",
        device: int | torch.device | None = None,
    ) -> dict[str, Any] | list[Any]:
        from humming.tune import _get_cuda_heuristics_config

        return _get_cuda_heuristics_config(
            layer_config=layer_config,
            shape_m=shape_m,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
            gemm_type=gemm_type,
            device=device,
        )

    def process_input(
        self,
        inputs: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from humming.ops.input import _cuda_process_input

        return _cuda_process_input(inputs=inputs, **kwargs)

    def gemm(
        self,
        *,
        layer_config: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        from humming.ops.gemm import _cuda_humming_gemm

        assert weight_scale is not None, "weight_scale is required for CUDA humming_gemm"
        return _cuda_humming_gemm(
            layer_config=layer_config,
            inputs=inputs,
            weight=weight,
            weight_scale=weight_scale,
            **kwargs,
        )

    def create_locks(self, device: int | torch.device | None = None) -> torch.Tensor | None:
        from humming.ops.launcher import get_stream_k_locks_numel

        target_device = torch.cuda.current_device() if device is None else device
        return torch.zeros(
            (get_stream_k_locks_numel(target_device),),
            dtype=torch.int32,
            device=target_device,
        )
