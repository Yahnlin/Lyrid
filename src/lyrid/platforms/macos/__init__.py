"""macOS platform adapter skeleton (future Core Audio Process Tap, NSWindow, SpeechAnalyzer)."""

from __future__ import annotations

from ..base import PlatformAdapter, PlatformCapabilities


class MacOSPlatformAdapter(PlatformAdapter):
    """macOS adapter (Apple Silicon & Intel)."""

    name = "macos"

    def capabilities(self) -> PlatformCapabilities:
        return PlatformCapabilities(
            os_name="macos",
            display_server="quartz",
            supports_system_loopback=True,
            supports_process_loopback=True,
            supports_click_through_overlay=True,
            supports_native_asr=True,
        )

    def cuda_install_hint(self) -> str:
        return "macOS 不支持 NVIDIA CUDA，请使用 CPU / 后续 Metal(MLX) 或系统原生 Speech 引擎。"
