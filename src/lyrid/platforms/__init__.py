"""Platform adapter factory and hardware/device utilities."""

from __future__ import annotations

import sys

from .base import PlatformAdapter, PlatformCapabilities

_ADAPTER: PlatformAdapter | None = None


def get_platform_adapter() -> PlatformAdapter:
    """Return the singleton PlatformAdapter for the active operating system."""
    global _ADAPTER
    if _ADAPTER is None:
        if sys.platform == "win32":
            from .win import WindowsPlatformAdapter

            _ADAPTER = WindowsPlatformAdapter()
        elif sys.platform == "darwin":
            from .macos import MacOSPlatformAdapter

            _ADAPTER = MacOSPlatformAdapter()
        else:
            from .linux import LinuxPlatformAdapter

            _ADAPTER = LinuxPlatformAdapter()
    return _ADAPTER


from .device import (  # noqa: E402
    CUDA_INSTALL_HINT,
    DEFAULT_DEVICE,
    DEVICE_CHOICES,
    CudaStatus,
    probe_cuda_status,
    register_cuda_dll_dirs,
    resolve_sherpa_provider,
    resolve_whisper_runtime,
    validate_device,
)

__all__ = [
    "CUDA_INSTALL_HINT",
    "DEFAULT_DEVICE",
    "DEVICE_CHOICES",
    "CudaStatus",
    "PlatformAdapter",
    "PlatformCapabilities",
    "get_platform_adapter",
    "probe_cuda_status",
    "register_cuda_dll_dirs",
    "resolve_sherpa_provider",
    "resolve_whisper_runtime",
    "validate_device",
]
