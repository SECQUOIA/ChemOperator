"""Worker-local device, precision, seeding, and hardware helpers."""

from __future__ import annotations

import os
import platform
import random
import time
from collections.abc import Callable
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch


def resolve_device(requested: str | torch.device) -> torch.device:
    """Resolve a device in the calling worker without changing global state."""
    value = str(requested).lower()
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this worker.")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {index} was requested, but this worker exposes "
                f"{torch.cuda.device_count()} device(s)."
            )
        return torch.device("cuda", index)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable in this worker.")
    return device


def resolve_dtype(value: str | torch.dtype) -> torch.dtype:
    """Resolve a supported floating-point precision without setting defaults."""
    if isinstance(value, torch.dtype):
        dtype = value
    else:
        name = value.lower().removeprefix("torch.")
        aliases = {
            "float16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float": torch.float32,
            "float64": torch.float64,
            "double": torch.float64,
        }
        try:
            dtype = aliases[name]
        except KeyError as exc:
            raise ValueError(f"Unsupported floating-point dtype {value!r}.") from exc
    if not dtype.is_floating_point:
        raise ValueError("Experiment dtype must be floating point.")
    return dtype


def seed_worker(seed: int) -> None:
    """Seed libraries in the current worker without selecting a default device."""
    if seed < 0:
        raise ValueError("seed cannot be negative.")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize_device(device: str | torch.device) -> None:
    """Block until queued asynchronous kernels on ``device`` finish."""
    resolved = torch.device(device)
    if resolved.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(resolved)
    elif resolved.type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


class ForwardTimer:
    """Accumulate synchronized model-call time, excluding input/output handling."""

    def __init__(self, device: str | torch.device):
        self.device = device
        self.seconds = 0.0

    def __call__(self, forward: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        synchronize_device(self.device)
        started = time.perf_counter()
        result = forward(*args, **kwargs)
        synchronize_device(self.device)
        self.seconds += time.perf_counter() - started
        return result


def _cpu_model_name() -> str:
    """Return a human-readable CPU model string across Linux, macOS, and Windows."""
    machine = platform.machine().strip()
    processor = platform.processor().strip()
    if processor and processor != machine:
        return processor
    if platform.system() == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    key, sep, value = line.partition(":")
                    if not sep:
                        continue
                    key_norm = key.strip().lower()
                    if key_norm in ("model name", "hardware", "processor"):
                        candidate = value.strip()
                        if candidate and not candidate.isdigit():
                            return candidate
            except OSError:
                pass
    elif platform.system() == "Darwin":
        try:
            completed = subprocess.run(
                ("sysctl", "-n", "machdep.cpu.brand_string"),
                check=False,
                capture_output=True,
                text=True,
                timeout=2,
            )
            candidate = completed.stdout.strip()
            if completed.returncode == 0 and candidate:
                return candidate
        except (OSError, subprocess.SubprocessError):
            pass
    return processor or machine or "unavailable"


def hardware_metadata(device: str | torch.device) -> dict[str, Any]:
    """Describe the hardware visible to the current process."""
    resolved = resolve_device(device)
    vm = psutil.virtual_memory()
    cpu_model = _cpu_model_name()
    metadata: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": cpu_model,
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "total_ram_bytes": int(vm.total),
        "available_ram_bytes": int(vm.available),
        "device_type": resolved.type,
    }
    if resolved.type == "cuda":
        index = 0 if resolved.index is None else resolved.index
        properties = torch.cuda.get_device_properties(index)
        metadata.update(
            {
                "device_index": index,
                "device_name": properties.name,
                "device_memory_bytes": properties.total_memory,
                "cuda_version": torch.version.cuda,
            }
        )
    elif resolved.type == "mps":
        metadata["device_name"] = "Apple Metal Performance Shaders"
    else:
        metadata["device_name"] = cpu_model if cpu_model != "unavailable" else "CPU"
    return metadata
