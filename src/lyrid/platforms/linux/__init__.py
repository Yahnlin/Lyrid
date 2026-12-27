"""Linux platform adapter (display server detection, CUDA .so preloading, future PipeWire)."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

from ..base import PlatformAdapter, PlatformCapabilities

_PRELOADED_LIBS: list[object] = []
_PRELOADED_PATHS: set[str] = set()


class LinuxPlatformAdapter(PlatformAdapter):
    """Linux X11 / Wayland adapter."""

    name = "linux"

    def _detect_display_server(self) -> str:
        session_type = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
        if session_type in ("wayland", "x11"):
            return session_type
        if os.environ.get("WAYLAND_DISPLAY"):
            return "wayland"
        if os.environ.get("DISPLAY"):
            return "x11"
        return "unknown"

    def capabilities(self) -> PlatformCapabilities:
        display = self._detect_display_server()
        return PlatformCapabilities(
            os_name="linux",
            display_server=display,
            supports_system_loopback=True,
            supports_process_loopback=True,
            supports_click_through_overlay=(display == "x11"),
            supports_native_asr=False,
        )

    def cuda_shared_lib_names(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return (
            ("libcublas.so.12",),
            ("libcudnn_ops.so.9", "libcudnn_ops_infer.so.8"),
        )

    def register_gpu_runtime_dirs(self, extra_dirs: tuple[Path, ...] = ()) -> list[Path]:
        """Preload NVIDIA shared libraries via RTLD_GLOBAL on Linux."""
        if not sys.platform.startswith("linux"):
            return []

        lib_dirs: list[Path] = [d for d in extra_dirs if d.is_dir()]
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            for root_str in spec.submodule_search_locations:
                root = Path(root_str)
                if not root.is_dir():
                    continue
                for sub in root.iterdir():
                    lib_dir = sub / "lib"
                    if lib_dir.is_dir():
                        lib_dirs.append(lib_dir)

        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        loaded_dirs: list[Path] = []
        for lib_dir in lib_dirs:
            found_any = False
            for pattern in ("libcublas*.so*", "libcudnn*.so*"):
                for so_file in sorted(lib_dir.glob(pattern)):
                    resolved = str(so_file.resolve())
                    if resolved in _PRELOADED_PATHS or not so_file.is_file():
                        continue
                    try:
                        _PRELOADED_LIBS.append(ctypes.CDLL(resolved, mode=rtld_global))
                        _PRELOADED_PATHS.add(resolved)
                        found_any = True
                    except OSError:
                        pass
            if found_any:
                loaded_dirs.append(lib_dir)
        return loaded_dirs
