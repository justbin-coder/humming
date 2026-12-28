from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from humming.config import GemmType, LayerConfig
    from humming.schema import HummingInputSchema, HummingWeightSchema


@runtime_checkable
class DeviceInfoProtocol(Protocol):
    @property
    def index(self) -> int: ...

    @property
    def device_type(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def arch_id(self) -> str: ...

    @property
    def supports_bfloat16(self) -> bool: ...


class HummingBackend(ABC):
    """Minimal contract for in-tree and plugin hardware backends."""

    name: str
    device_type: str
    priority: int = 0

    @classmethod
    def is_available(cls) -> bool:
        """Return True if this backend can execute in the current runtime environment."""
        return False

    @abstractmethod
    def get_current_device_index(self) -> int: ...

    @abstractmethod
    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol: ...

    @abstractmethod
    def device_context(self, device: int | torch.device | None) -> AbstractContextManager[None]: ...

    def is_backend_tensor(self, tensor: torch.Tensor) -> bool:
        return tensor.device.type == self.device_type

    def check_device(self, layer_config: LayerConfig, device: int | torch.device) -> None:
        if layer_config.backend is not None and layer_config.backend != self.name:
            raise RuntimeError(
                f"LayerConfig targets backend {layer_config.backend!r}, "
                f"but the runtime backend is {self.name!r}"
            )
        if isinstance(device, torch.device) and device.type != self.device_type:
            raise RuntimeError(
                f"Backend {self.name!r} expects device type {self.device_type!r}, got {device}"
            )

    @abstractmethod
    def is_schema_compatible(
        self,
        input_schema: HummingInputSchema,
        weight_schema: HummingWeightSchema,
        *,
        param_dtype: torch.dtype | None = None,
        device: int | torch.device | None = None,
    ) -> bool: ...

    @abstractmethod
    def transform_tensors(
        self,
        layer_config: LayerConfig,
        tensors: dict[str, torch.Tensor],
        *,
        already_padded: bool = False,
        allow_inplace: bool = False,
    ) -> dict[str, torch.Tensor]: ...

    @abstractmethod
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
    ) -> dict[str, Any] | list[Any]: ...

    @abstractmethod
    def process_input(
        self,
        inputs: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]: ...

    @abstractmethod
    def gemm(
        self,
        *,
        layer_config: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor: ...

    def create_locks(self, device: int | torch.device | None = None) -> torch.Tensor | None:
        return None
