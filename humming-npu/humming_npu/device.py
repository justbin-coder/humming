"""Ascend 950 DeviceInfo implementation satisfying humming.backends.DeviceInfoProtocol."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NpuDeviceInfo:
    index: int = 0
    device_type: str = "npu"
    name: str = "Ascend950PR"
    arch_id: str = "ascend950"
    supports_bfloat16: bool = True
    cube_core_num: int = 28
    vector_core_num: int = 56
    l2_cache_size: int = 128 * 1024 * 1024


def query_npu_device_info(device: int | torch.device | None = None) -> NpuDeviceInfo:
    """Query live Ascend 950 device properties via torch_npu."""
    has_npu = hasattr(torch, "npu") and bool(torch.npu.is_available())
    if device is None:
        idx = int(torch.npu.current_device()) if has_npu else 0
    elif isinstance(device, int):
        idx = device
    else:
        idx = device.index if device.index is not None else (int(torch.npu.current_device()) if has_npu else 0)

    if not has_npu:
        return NpuDeviceInfo(index=idx)

    name = str(torch.npu.get_device_name(idx))
    cube_cores = 28
    vector_cores = 56
    l2_bytes = 128 * 1024 * 1024
    try:
        props = torch.npu.get_device_properties(idx)
        cube_cores = int(getattr(props, "cube_core_num", cube_cores))
        vector_cores = int(getattr(props, "vector_core_num", vector_cores))
        l2_mb = getattr(props, "L2_cache_size", None)
        if isinstance(l2_mb, (int, float)) and l2_mb > 0:
            l2_bytes = int(l2_mb) * 1024 * 1024 if l2_mb < 1024 * 1024 else int(l2_mb)
    except Exception:
        pass

    arch_id = "ascend950" if "950" in name else name.lower()
    return NpuDeviceInfo(
        index=idx,
        device_type="npu",
        name=name,
        arch_id=arch_id,
        supports_bfloat16=True,
        cube_core_num=cube_cores,
        vector_core_num=vector_cores,
        l2_cache_size=l2_bytes,
    )
