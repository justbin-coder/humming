from __future__ import annotations

import contextlib
import importlib.metadata
import json
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from humming import dtypes
from humming.backends import (
    ENTRY_POINT_GROUP,
    CudaBackend,
    DeviceInfoProtocol,
    HummingBackend,
    get_backend,
    get_backend_by_name,
    get_default_backend,
    is_builtin_cuda_backend,
    is_builtin_cuda_backend_for_cuda,
    register_backend,
    reset_backend_registry,
    unregister_backend,
)
from humming.config import GemmType, InputQuantizationMode, LayerConfig
from humming.device import DeviceInfo, get_device_index
from humming.forward import humming_forward
from humming.layer import HummingLayer
from humming.ops.utils import get_op_library
from humming.schema import HummingInputSchema, HummingWeightSchema, is_humming_schema_compatible
from humming.transform import prepare_and_transform_humming_tensors, prepare_layer_config
from humming.tune import get_heuristics_config


@dataclass(frozen=True)
class MockDeviceInfo:
    index: int = 0
    device_type: str = "cpu"
    name: str = "MockAccelerator-950"
    arch_id: str = "mock950"
    supports_bfloat16: bool = True


@torch.compiler.assume_constant_result
def _mock_parse_c_dtype(layer_config: str) -> torch.dtype:
    cfg = json.loads(layer_config)
    return dtypes.torch_dtype_map[dtypes.DataType.from_str(cfg["c_dtype"])]


class MockCpuBackend(HummingBackend):
    """Pure-PyTorch CPU mock backend for testing hardware-agnostic dispatch without GPU/NPU."""

    name = "mock_cpu"
    device_type = "cpu"
    priority = 5

    def __init__(self) -> None:
        self.context_enters = 0
        self.transform_calls = 0
        self.heuristics_calls = 0
        self.process_input_calls = 0
        self.gemm_calls = 0

    @classmethod
    def is_available(cls) -> bool:
        return True

    def get_current_device_index(self) -> int:
        return 0

    def get_device_info(self, device: int | torch.device | None = None) -> DeviceInfoProtocol:
        idx = 0
        if isinstance(device, int):
            idx = device
        elif isinstance(device, torch.device) and device.index is not None:
            idx = device.index
        return MockDeviceInfo(index=idx)

    @contextlib.contextmanager
    def device_context(self, device: int | torch.device | None):
        self.context_enters += 1
        yield

    def is_schema_compatible(
        self,
        input_schema: HummingInputSchema,
        weight_schema: HummingWeightSchema,
        *,
        param_dtype: torch.dtype | None = None,
        device: int | torch.device | None = None,
    ) -> bool:
        supported_weights = (dtypes.int8, dtypes.uint8, dtypes.float8e4m3, dtypes.float4e2m1)
        return weight_schema.b_dtype in supported_weights

    def transform_tensors(
        self,
        layer_config: LayerConfig,
        tensors: dict[str, torch.Tensor],
        *,
        already_padded: bool = False,
        allow_inplace: bool = False,
    ) -> dict[str, torch.Tensor]:
        self.transform_calls += 1
        return tensors if allow_inplace else {k: v.clone() for k, v in tensors.items()}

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
        self.heuristics_calls += 1
        cfg = {
            "backend": self.name,
            "tile_m": 64 if (shape_m is None or shape_m >= 64) else 16,
            "tile_n": 128,
            "tile_k": 64,
            "gemm_type": gemm_type.value if isinstance(gemm_type, GemmType) else str(gemm_type),
        }
        return cfg if isinstance(shape_m, int) else [[0, 1024, cfg]]

    def process_input(
        self,
        inputs: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        self.process_input_calls += 1
        quant_mode = kwargs.get("quant_mode", "none")
        if quant_mode == "none":
            return inputs, None, None
        amax = inputs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (amax / 127.0).to(torch.float32)
        quantized = torch.clamp((inputs.float() / scale).round(), -127, 127).to(torch.int8)
        return quantized, None, scale

    def gemm(
        self,
        *,
        layer_config: str,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        self.gemm_calls += 1
        c_dtype = _mock_parse_c_dtype(layer_config)
        input_scale = kwargs.get("input_scale")
        bias = kwargs.get("bias")
        outputs = kwargs.get("outputs")

        act = inputs.float()
        if input_scale is not None:
            act = act * input_scale.float()

        w = weight.float()
        if weight_scale is not None:
            scale = weight_scale.float()
            if scale.ndim == 1:
                scale = scale.unsqueeze(-1)
            w = w * scale

        result = torch.matmul(act, w.t()).to(c_dtype)
        if bias is not None:
            result = result + bias.to(c_dtype)
        if outputs is not None:
            outputs.copy_(result)
            return outputs
        return result


class MockRocmBackend(MockCpuBackend):
    """Simulates a ROCm plugin sharing device_type='cuda' with higher priority than CudaBackend."""

    name = "mock_rocm"
    device_type = "cuda"
    priority = 10
    _available = True

    @classmethod
    def is_available(cls) -> bool:
        return cls._available


@pytest.fixture(autouse=True)
def clean_backend_registry(monkeypatch):
    monkeypatch.delenv("HUMMING_BACKEND", raising=False)
    reset_backend_registry()
    yield
    reset_backend_registry()


def test_entry_points_discovery_and_lazy_loading(monkeypatch):
    calls = 0

    class FakeEntryPoint:
        name = "mock_ep"

        def load(self):
            return MockCpuBackend

    class InvalidEntryPoint:
        name = "broken_ep"

        def load(self):
            return object()

    def fake_entry_points(*, group: str):
        nonlocal calls
        assert group == ENTRY_POINT_GROUP
        calls += 1
        return [FakeEntryPoint(), InvalidEntryPoint()]

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    assert calls == 0  # Lazy: not scanned before first lookup.

    backend = get_backend(torch.device("cpu"))
    assert isinstance(backend, MockCpuBackend)
    assert calls == 1

    # Second lookup hits cache without re-scanning entry_points.
    assert get_backend(torch.device("cpu")) is backend
    assert calls == 1


def test_rocm_priority_disambiguation_and_env_override(monkeypatch):
    # Without ROCm plugin, cuda resolves to built-in CudaBackend.
    assert isinstance(get_backend(torch.device("cuda", 0)), CudaBackend)
    assert is_builtin_cuda_backend_for_cuda() is True

    # Register available higher-priority ROCm backend sharing device_type="cuda".
    MockRocmBackend._available = True
    register_backend(MockRocmBackend)
    assert isinstance(get_backend(torch.device("cuda", 0)), MockRocmBackend)
    assert is_builtin_cuda_backend_for_cuda() is False

    # HUMMING_BACKEND=cuda overrides back to built-in CudaBackend.
    monkeypatch.setenv("HUMMING_BACKEND", "cuda")
    reset_backend_registry()
    register_backend(MockRocmBackend)
    assert isinstance(get_backend(torch.device("cuda", 0)), CudaBackend)
    assert is_builtin_cuda_backend(torch.device("cuda", 0)) is True

    # When ROCm is unavailable and no env override is set, fall back to CudaBackend.
    monkeypatch.delenv("HUMMING_BACKEND", raising=False)
    MockRocmBackend._available = False
    reset_backend_registry()
    register_backend(MockRocmBackend)
    assert isinstance(get_backend(torch.device("cuda", 0)), CudaBackend)

    with pytest.raises(ValueError, match="Unknown humming backend"):
        get_backend_by_name("nonexistent_backend")


def test_device_info_and_layer_config_non_cuda():
    backend = MockCpuBackend()
    register_backend(backend)

    info = DeviceInfo(torch.device("cpu", 0))
    assert isinstance(info, DeviceInfoProtocol)
    assert info.device_type == "cpu"
    assert info.arch_id == "mock950"
    assert info.supports_bfloat16 is True
    assert get_device_index(torch.device("cpu")) == 0
    assert get_default_backend() is backend

    cfg = LayerConfig(
        backend="mock_cpu",
        backend_extra={"soc": "ascend950", "layout": "fractal_nz"},
        shape_n=64,
        shape_k=64,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.int8,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
    )
    assert cfg.sm_version is None
    assert cfg.backend == "mock_cpu"
    assert cfg.get_backend_extra() == {"soc": "ascend950", "layout": "fractal_nz"}

    # Must remain hashable (used in lru_cache / set) and JSON round-trip safe.
    assert isinstance(hash(cfg), int)
    parsed = json.loads(cfg.to_str())
    assert parsed["backend"] == "mock_cpu"
    assert json.loads(parsed["backend_extra"]) == {"layout": "fractal_nz", "soc": "ascend950"}

    # All CUDA-only properties safely return False without querying CUDA/current_device.
    assert cfg.is_umma_supported is False
    assert cfg.use_ldmatrix_dequant is False
    assert cfg.use_raw_weight is False
    assert cfg.use_flat_weight is False
    assert cfg.use_native_dequant is False
    assert cfg.mxmma_supported is False
    assert cfg.use_block_scaled_mma is False
    assert cfg.should_apply_bs_on_c is True

    # Device validation works for matching device and rejects wrong device type.
    cfg.check_device(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="LayerConfig targets backend|expects device type"):
        cfg.check_device(torch.device("meta"))


def test_schema_compatibility_and_device_context():
    backend = MockCpuBackend()
    register_backend(backend)

    in_schema = HummingInputSchema(a_dtype=dtypes.float16)
    w_supported = HummingWeightSchema(b_dtype=dtypes.float4e2m1, bs_dtype=dtypes.float8e8m0)
    w_unsupported = HummingWeightSchema(b_dtype=dtypes.int2, bs_dtype=dtypes.float16)

    assert is_humming_schema_compatible(in_schema, w_supported, device=torch.device("cpu")) is True
    assert is_humming_schema_compatible(in_schema, w_unsupported, device=torch.device("cpu")) is False
    assert in_schema.is_compatible_with(w_supported, device=torch.device("cpu")) is True

    # BaseInputSchema.convert_humming enters backend.device_context instead of torch.cuda.device.
    assert backend.context_enters == 0
    in_schema.convert_humming(
        tensors={},
        shape_n_stacks=[64],
        shape_k_stacks=[64],
        param_dtype=torch.float16,
        device=torch.device("cpu"),
    )
    assert backend.context_enters == 1


def test_end_to_end_dense_w8a16_and_w8a8_forward():
    backend = MockCpuBackend()
    register_backend(backend)
    torch.manual_seed(42)

    shape_m, shape_n, shape_k = 8, 32, 64
    weight_int8 = torch.randint(-16, 16, (shape_n, shape_k), dtype=torch.int8)
    weight_scale = torch.rand(shape_n, dtype=torch.float16) * 0.05 + 0.01
    bias = torch.randn(shape_n, dtype=torch.float16)
    inputs = torch.randn(shape_m, shape_k, dtype=torch.float16)

    # Case 1: W8A16 (no input quantization)
    weight_schema = HummingWeightSchema(b_dtype=dtypes.int8, bs_dtype=dtypes.float16)
    config, transformed = prepare_and_transform_humming_tensors(
        {"weight": weight_int8, "weight_scale": weight_scale, "bias": bias},
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=weight_schema,
        has_bias=True,
        torch_dtype=torch.float16,
        device=torch.device("cpu"),
    )
    assert config.backend == "mock_cpu"
    assert backend.transform_calls == 1

    heuristics = get_heuristics_config(config, shape_m=shape_m, device=torch.device("cpu"))
    assert heuristics["backend"] == "mock_cpu"
    assert backend.heuristics_calls == 1

    out = humming_forward(config, inputs, **transformed)
    expected = (inputs.float() @ (weight_int8.float() * weight_scale.float().unsqueeze(-1)).t()).half() + bias
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
    assert backend.gemm_calls == 1
    assert backend.process_input_calls == 0

    # Case 2: W8A8 (triggers may_process_input -> ops.process_input -> backend.process_input)
    input_schema = HummingInputSchema(
        a_dtype=dtypes.int8,
        input_quant_mode=InputQuantizationMode.DynamicToken,
    )
    config_w8a8 = prepare_layer_config(
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=weight_schema,
        input_schema=input_schema,
        has_bias=True,
        torch_dtype=torch.float16,
        device=torch.device("cpu"),
    )
    out_w8a8 = humming_forward(config_w8a8, inputs, **transformed)
    assert out_w8a8.shape == (shape_m, shape_n)
    assert out_w8a8.dtype == torch.float16
    assert backend.process_input_calls == 1
    assert backend.gemm_calls == 2


def test_humming_layer_non_cuda_lifecycle():
    backend = MockCpuBackend()
    register_backend(backend)

    layer = HummingLayer(
        shape_n=32,
        shape_k=64,
        weight_config={"quant_method": "humming", "dtype": "int8", "scale_dtype": "float16"},
        torch_dtype=torch.float16,
    )
    assert layer.locks is None
    layer.weight = torch.nn.Parameter(torch.randint(-8, 8, (32, 64), dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.ones(32, dtype=torch.float16) * 0.1, requires_grad=False)
    layer.transform()
    assert layer.humming_config is not None
    assert layer.humming_config.backend == "mock_cpu"

    x = torch.randn(4, 64, dtype=torch.float16)
    y = layer(x)
    assert y.shape == (4, 32)
    assert y.dtype == torch.float16


def test_fake_tensor_and_torch_compile_and_op_library():
    backend = MockCpuBackend()
    register_backend(backend)

    # 1. Shared torch.library.Library exposure for custom device keys (e.g. PrivateUse1).
    lib = get_op_library("humming")
    assert isinstance(lib, torch.library.Library)
    assert get_op_library("humming") is lib

    weight_schema = HummingWeightSchema(b_dtype=dtypes.int8, bs_dtype=dtypes.float16)
    config = prepare_layer_config(
        shape_n=32,
        shape_k=64,
        weight_schema=weight_schema,
        torch_dtype=torch.float16,
        device=torch.device("cpu"),
    )

    # 2. FakeTensor meta inference must not touch torch.cuda.device.
    with FakeTensorMode():
        fake_x = torch.empty((4, 64), dtype=torch.float16, device="cpu")
        fake_w = torch.empty((32, 64), dtype=torch.int8, device="cpu")
        fake_s = torch.empty((32,), dtype=torch.float16, device="cpu")
        fake_out = humming_forward(config, fake_x, fake_w, fake_s)
        assert fake_out.shape == (4, 32)
        assert fake_out.dtype == torch.float16

    # 3. Full-graph capture under torch.compile(fullgraph=True) using eager backend (no C++ compiler needed).
    from packaging.version import Version

    from humming import ops

    cfg_str = config.to_str()

    def compiled_gemm_and_input(x, w, s):
        qx, _, q_scale = ops.process_input(x, quant_mode="dynamic_token", quant_dtype="int8")
        return ops.humming_gemm(
            layer_config=cfg_str,
            inputs=qx,
            weight=w,
            weight_scale=s,
            input_scale=q_scale,
        )

    x = torch.randn(4, 64, dtype=torch.float16)
    w = torch.randint(-8, 8, (32, 64), dtype=torch.int8)
    s = torch.ones(32, dtype=torch.float16) * 0.1

    compiled_ops = torch.compile(compiled_gemm_and_input, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled_ops(x, w, s), compiled_gemm_and_input(x, w, s))

    # Full humming_forward with LayerConfig constant folding requires PyTorch >= 2.11 Dynamo support.
    if Version(torch.__version__.split("+")[0]) >= Version("2.11"):

        def fn(x_in, w_in, s_in):
            return humming_forward(config, x_in, w_in, s_in)

        compiled_fwd = torch.compile(fn, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled_fwd(x, w, s), fn(x, w, s))

    unregister_backend("mock_cpu")


def test_cuda_layer_config_backward_compatibility(monkeypatch):
    """Verify CUDA LayerConfig behavior and C++ codegen remain 100% unchanged."""
    from types import SimpleNamespace

    from humming.device import current_device

    fake_cuda_dev = SimpleNamespace(
        index=0,
        name="NVIDIA H100",
        is_ppu=False,
        sm_major=9,
        sm_minor=0,
        sm_version=90,
    )
    monkeypatch.setattr(current_device, "_value", fake_cuda_dev)
    monkeypatch.setitem(DeviceInfo._instances, 0, current_device)

    cuda_cfg = LayerConfig(
        sm_version=90,
        shape_n=128,
        shape_k=128,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
    )
    assert cuda_cfg.backend is None
    assert cuda_cfg.backend_extra is None
    assert cuda_cfg.sm_version == 90
    cuda_cfg.check_device(0)

    # C++ codegen must ignore optional None/str backend fields completely.
    cpp_str = cuda_cfg.to_cpp_str()
    assert "kBackend" not in cpp_str
    assert "kSmVersion = 90u;" in cpp_str
    assert "HUMMING_BACKEND" not in cuda_cfg.to_macro_cpp_str()
    assert "BACKEND" not in cuda_cfg.to_extern_cpp_str()

    # Mismatched SM version still raises the exact upstream RuntimeError.
    wrong_sm_cfg = LayerConfig(
        sm_version=80,
        shape_n=128,
        shape_k=128,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.int4,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float16,
        weight_scale_group_size=128,
    )
    with pytest.raises(RuntimeError, match="LayerConfig targets sm80, but the input is on sm90"):
        wrong_sm_cfg.check_device(0)
