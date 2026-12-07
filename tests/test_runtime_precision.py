"""Mixed-precision choice: native bf16 only on compute capability >= 8 (not on a T4)."""

from types import SimpleNamespace

import pytest
import torch

from extqa.training.run_logger import RunLogger
from extqa.utils.runtime import native_bf16_supported, resolve_precision

CUDA = torch.device("cuda")


def fake_gpu(monkeypatch, capability: tuple[int, int], name: str = "Fake GPU") -> None:
    """Pretend a GPU with this compute capability is present (CPU-only test machine)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    # The T4 case that caused the bug: PyTorch claims bf16 works there (it is only emulated).
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *args, **kwargs: True)
    properties = SimpleNamespace(
        name=name, total_memory=15 * 1024**3, major=capability[0], minor=capability[1]
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: properties)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


def test_t4_gets_fp16_with_grad_scaler_even_though_pytorch_reports_bf16(monkeypatch):
    fake_gpu(monkeypatch, (7, 5), "Tesla T4")
    assert torch.cuda.is_bf16_supported() is True  # the misleading answer
    assert native_bf16_supported(CUDA) is False
    assert resolve_precision("auto", CUDA) == (torch.float16, True)


@pytest.mark.parametrize(
    "capability, name", [((8, 9), "NVIDIA L4"), ((8, 0), "A100"), ((9, 0), "H100")]
)
def test_ampere_and_newer_get_bf16_without_scaler(monkeypatch, capability, name):
    fake_gpu(monkeypatch, capability, name)
    assert native_bf16_supported(CUDA) is True
    assert resolve_precision("auto", CUDA) == (torch.bfloat16, False)


def test_explicit_choices_are_honoured(monkeypatch):
    fake_gpu(monkeypatch, (7, 5))
    assert resolve_precision("bf16", CUDA) == (torch.bfloat16, False)  # user knows best
    assert resolve_precision("fp16", CUDA) == (torch.float16, True)
    assert resolve_precision("fp32", CUDA) == (None, False)
    with pytest.raises(ValueError):
        resolve_precision("fp8", CUDA)


def test_cpu_never_uses_autocast_precision():
    assert resolve_precision("auto", torch.device("cpu")) == (None, False)
    assert resolve_precision("fp16", torch.device("cpu")) == (None, False)
    assert native_bf16_supported(None) is False  # no GPU in the test environment


@pytest.mark.parametrize("capability, expected", [((7, 5), False), ((8, 9), True)])
def test_run_json_gpu_info_reports_native_bf16(monkeypatch, capability, expected):
    fake_gpu(monkeypatch, capability, "Fake")
    info = RunLogger._gpu_info()
    assert info["bf16_supported"] is expected
    assert info["compute_capability"] == f"{capability[0]}.{capability[1]}"
