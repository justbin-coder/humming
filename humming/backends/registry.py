from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os

import torch

from humming.backends.base import HummingBackend
from humming.backends.cuda import CudaBackend

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "humming.backends"

# Built-in in-tree backends (lazily imported on demand).
_BUILTIN_BACKEND_SPECS: dict[str, str] = {
    "cuda": "humming.backends.cuda:CudaBackend",
}

_registered_backends: dict[str, type[HummingBackend] | HummingBackend] = {}
_backend_instances: dict[str, HummingBackend] = {}
_device_type_cache: dict[str, HummingBackend] = {}
_discovered = False


def _load_backend_spec(spec: str) -> type[HummingBackend]:
    module_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    backend_cls = getattr(module, attr_name)
    if not isinstance(backend_cls, type) or not issubclass(backend_cls, HummingBackend):
        raise TypeError(f"Backend {spec!r} must be a HummingBackend subclass")
    return backend_cls


def _instantiate(backend_or_cls: type[HummingBackend] | HummingBackend) -> HummingBackend:
    if isinstance(backend_or_cls, HummingBackend):
        return backend_or_cls
    return backend_or_cls()


def _is_entry_available(backend_or_cls: type[HummingBackend] | HummingBackend) -> bool:
    if isinstance(backend_or_cls, HummingBackend):
        return type(backend_or_cls).is_available()
    return backend_or_cls.is_available()


def _get_priority(backend_or_cls: type[HummingBackend] | HummingBackend) -> int:
    return int(getattr(backend_or_cls, "priority", 0))


def _get_device_type(backend_or_cls: type[HummingBackend] | HummingBackend) -> str:
    return str(getattr(backend_or_cls, "device_type", ""))


def _ensure_discovered() -> None:
    global _discovered
    if _discovered:
        return
    _discovered = True

    if "cuda" not in _registered_backends:
        _registered_backends["cuda"] = CudaBackend

    for name, spec in _BUILTIN_BACKEND_SPECS.items():
        if name in _registered_backends:
            continue
        try:
            _registered_backends[name] = _load_backend_spec(spec)
        except Exception as exc:
            logger.debug("Skipping built-in humming backend %r: %s", name, exc)

    try:
        discovered_eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    except Exception as exc:
        logger.debug("Failed to query entry_points(%r): %s", ENTRY_POINT_GROUP, exc)
        return

    for entry_point in discovered_eps:
        if entry_point.name in _registered_backends:
            continue
        try:
            loaded = entry_point.load()
            if isinstance(loaded, type) and issubclass(loaded, HummingBackend):
                _registered_backends[loaded.name] = loaded
            elif isinstance(loaded, HummingBackend):
                _registered_backends[loaded.name] = loaded
            else:
                logger.warning(
                    "Ignoring invalid humming backend entry point %r: expected HummingBackend",
                    entry_point.name,
                )
        except Exception as exc:
            logger.warning("Failed to load humming backend plugin %r: %s", entry_point.name, exc)


def _get_or_create_instance(name: str) -> HummingBackend:
    instance = _backend_instances.get(name)
    if instance is not None:
        return instance
    entry = _registered_backends[name]
    instance = _instantiate(entry)
    _backend_instances[name] = instance
    return instance


def register_backend(backend: type[HummingBackend] | HummingBackend) -> None:
    """Register a backend class or instance programmatically."""
    is_valid_cls = isinstance(backend, type) and issubclass(backend, HummingBackend)
    is_valid_inst = isinstance(backend, HummingBackend)
    if not (is_valid_cls or is_valid_inst):
        raise TypeError("backend must be a HummingBackend subclass or instance")
    name = backend.name
    _registered_backends[name] = backend
    _backend_instances.pop(name, None)
    _device_type_cache.clear()


def unregister_backend(name: str) -> None:
    """Remove a backend from the registry."""
    _registered_backends.pop(name, None)
    _backend_instances.pop(name, None)
    _device_type_cache.clear()


def reset_backend_registry() -> None:
    """Reset discovery state and caches (primarily for tests)."""
    global _discovered
    _registered_backends.clear()
    _backend_instances.clear()
    _device_type_cache.clear()
    _discovered = False


@torch.compiler.assume_constant_result
def _ensure_backend_by_name(name: str) -> str:
    """Ensure backend `name` is discovered/instantiated and return its primitive key for Dynamo."""
    _ensure_discovered()
    if name not in _registered_backends:
        available = sorted(_registered_backends)
        raise ValueError(f"Unknown humming backend {name!r}; registered backends: {available}")
    _get_or_create_instance(name)
    return name


def get_backend_by_name(name: str) -> HummingBackend:
    """Resolve a backend explicitly by its unique name."""
    resolved_name = _ensure_backend_by_name(name)
    return _backend_instances[resolved_name]


def get_default_backend() -> HummingBackend:
    """Resolve the active default backend for the current process."""
    _ensure_discovered()

    env_override = os.environ.get("HUMMING_BACKEND")
    if env_override:
        return get_backend_by_name(env_override.strip())

    available_candidates = [
        (name, entry) for name, entry in _registered_backends.items() if _is_entry_available(entry)
    ]
    if available_candidates:
        best_name, _ = max(
            available_candidates,
            key=lambda item: (_get_priority(item[1]), item[0] != "cuda"),
        )
        return _get_or_create_instance(best_name)

    return _get_or_create_instance("cuda")


@torch.compiler.assume_constant_result
def _resolve_backend_name_for_device_type(device_type: str) -> str:
    """Resolve and cache the highest-priority backend name for `device_type` (Dynamo-safe primitive)."""
    cached = _device_type_cache.get(device_type)
    if cached is not None:
        return cached.name

    _ensure_discovered()

    env_override = os.environ.get("HUMMING_BACKEND")
    if env_override:
        override_backend = get_backend_by_name(env_override.strip())
        if override_backend.device_type == device_type:
            _device_type_cache[device_type] = override_backend
            return override_backend.name

    matching = [
        (name, entry)
        for name, entry in _registered_backends.items()
        if _get_device_type(entry) == device_type
    ]
    if not matching:
        raise ValueError(
            f"No humming backend registered for device type {device_type!r}. "
            f"Registered backends: {sorted(_registered_backends)}"
        )

    available_matching = [(name, entry) for name, entry in matching if _is_entry_available(entry)]
    if available_matching:
        best_name, _ = max(available_matching, key=lambda item: (_get_priority(item[1]), item[0] != "cuda"))
        backend = _get_or_create_instance(best_name)
    elif device_type == "cuda" and "cuda" in _registered_backends:
        backend = _get_or_create_instance("cuda")
    else:
        best_name, _ = max(matching, key=lambda item: (_get_priority(item[1]), item[0] != "cuda"))
        backend = _get_or_create_instance(best_name)
    _device_type_cache[device_type] = backend
    return backend.name


def get_backend_for_device_type(device_type: str) -> HummingBackend:
    """Resolve and cache the highest-priority backend handling `device_type`."""
    backend_name = _resolve_backend_name_for_device_type(device_type)
    return _backend_instances[backend_name]


def get_backend(
    device: int | torch.device | None = None,
    *,
    backend_name: str | None = None,
) -> HummingBackend:
    """Resolve the active backend for `device` (or explicit `backend_name`)."""
    if backend_name is not None:
        return get_backend_by_name(backend_name)
    if isinstance(device, torch.device):
        return get_backend_for_device_type(device.type)
    return get_default_backend()


@torch.compiler.assume_constant_result
def is_builtin_cuda_backend_for_cuda() -> bool:
    """Fast constant-folded check for whether `cuda` tensors use the built-in CudaBackend."""
    return isinstance(get_backend_for_device_type("cuda"), CudaBackend)


def is_builtin_cuda_backend(
    device: int | torch.device | None = None,
    *,
    backend_name: str | None = None,
) -> bool:
    """Return True if the resolved backend is the built-in CudaBackend."""
    return isinstance(get_backend(device, backend_name=backend_name), CudaBackend)
