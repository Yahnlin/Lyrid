"""Abstract platform adapter protocol and capability declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlatformCapabilities:
    """Declares what OS-level features are supported on the current host."""

    os_name: str
    display_server: str
    supports_system_loopback: bool
    supports_process_loopback: bool
    supports_click_through_overlay: bool
    supports_native_asr: bool = False


class PlatformAdapter(ABC):
    """OS-specific adapter isolating audio capture, overlay flags, and GPU runtime loading."""

    name: str = "generic"

    @abstractmethod
    def capabilities(self) -> PlatformCapabilities:
        """Return the host platform's supported capability matrix."""

    def register_gpu_runtime_dirs(self, extra_dirs: tuple[Path, ...] = ()) -> list[Path]:
        """Register local GPU runtime libraries (DLLs/.so) before backend probing."""
        return []

    def cuda_shared_lib_names(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return (cublas_candidates, cudnn_candidates) shared library names."""
        return ((), ())

    def cuda_install_hint(self) -> str:
        """Return user-facing instructions to enable GPU acceleration."""
        return "uv sync --extra cuda"
