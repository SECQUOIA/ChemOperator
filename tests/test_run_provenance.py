"""Unit tests for structured run-manifest provenance fields (#52)."""

from __future__ import annotations

import platform
from pathlib import Path
from types import SimpleNamespace

import pytest

from chem_operator._experiments import device as device_module
from chem_operator.experiments import hardware_metadata


def test_hardware_metadata_includes_system_ram_and_cpu_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    meta = hardware_metadata("cpu")
    assert isinstance(meta["total_ram_bytes"], int)
    assert meta["total_ram_bytes"] > 0
    assert isinstance(meta["available_ram_bytes"], int)
    assert 0 <= meta["available_ram_bytes"] <= meta["total_ram_bytes"]
    assert meta["logical_cpu_count"] is None or meta["logical_cpu_count"] > 0
    assert isinstance(meta["cpu_model"], str) and len(meta["cpu_model"]) > 0
    assert meta["processor"] == meta["cpu_model"]

    # Architecture-only or empty platform.processor() on Linux falls back to /proc/cpuinfo
    fake_cpuinfo = tmp_path / "cpuinfo"
    fake_cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: AMD EPYC 7763 64-Core Processor\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "processor", lambda: "x86_64")
    orig_path = device_module.Path

    def _patched_path(p: str | Path) -> Path:
        return fake_cpuinfo if str(p) == "/proc/cpuinfo" else orig_path(p)

    monkeypatch.setattr(device_module, "Path", _patched_path)
    meta_linux = hardware_metadata("cpu")
    assert meta_linux["cpu_model"] == "AMD EPYC 7763 64-Core Processor"
    assert meta_linux["processor"] == "AMD EPYC 7763 64-Core Processor"
    assert meta_linux["device_name"] == "AMD EPYC 7763 64-Core Processor"

    # Empty processor + missing cpuinfo + empty machine falls back explicitly to "unavailable"
    missing_cpuinfo = tmp_path / "no_cpuinfo"
    monkeypatch.setattr(platform, "processor", lambda: "")
    monkeypatch.setattr(platform, "machine", lambda: "")
    monkeypatch.setattr(
        device_module,
        "Path",
        lambda p: missing_cpuinfo if str(p) == "/proc/cpuinfo" else orig_path(p),
    )
    meta_unavailable = hardware_metadata("cpu")
    assert meta_unavailable["cpu_model"] == "unavailable"
    assert meta_unavailable["device_name"] == "CPU"


@pytest.mark.parametrize("machine,processor,model", [
    ("arm64", "arm", "Apple M3"),
    ("x86_64", "i386", "Intel Core i7"),
])
def test_macos_cpu_model_uses_sysctl(monkeypatch, machine, processor, model):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(platform, "processor", lambda: processor)
    monkeypatch.setattr(
        device_module.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=model + "\n"),
    )
    assert device_module._cpu_model_name() == model


@pytest.mark.parametrize("failure", ["missing", "timeout", "nonzero", "empty"])
def test_macos_cpu_model_falls_back_when_sysctl_fails(monkeypatch, failure):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(platform, "processor", lambda: "arm")

    def sysctl(*args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError("sysctl")
        if failure == "timeout":
            raise device_module.subprocess.TimeoutExpired("sysctl", 2)
        return SimpleNamespace(returncode=1 if failure == "nonzero" else 0, stdout="")

    monkeypatch.setattr(device_module.subprocess, "run", sysctl)
    assert device_module._cpu_model_name() == "arm"
