"""Windows platform adapter (CUDA DLL dir registration, future WASAPI & Win32 overlay)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from ..base import PlatformAdapter, PlatformCapabilities

# Keep Windows DLL directory handles alive for the lifetime of the process.
_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_DLL_DIRS: set[str] = set()


class WindowsPlatformAdapter(PlatformAdapter):
    """Windows 10/11 adapter."""

    name = "windows"

    def capabilities(self) -> PlatformCapabilities:
        return PlatformCapabilities(
            os_name="windows",
            display_server="win32",
            supports_system_loopback=True,
            supports_process_loopback=True,
            supports_click_through_overlay=True,
            supports_native_asr=False,
        )

    def cuda_shared_lib_names(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return (
            ("cublas64_12.dll",),
            ("cudnn_ops64_9.dll", "cudnn_ops_infer64_8.dll"),
        )

    def register_gpu_runtime_dirs(self, extra_dirs: tuple[Path, ...] = ()) -> list[Path]:
        """Register pip-installed nvidia-* bin folders, runtime dirs, and CUDA_PATH\\bin."""
        if sys.platform != "win32":
            return []

        candidates: list[Path] = []

        # 1. Explicit extra runtime directories (e.g. <data_dir>/runtime/cuda)
        for directory in extra_dirs:
            if directory.is_dir():
                candidates.append(directory)

        # 2. Pip/uv-installed nvidia-* wheels inside the active environment
        nvidia_roots: list[Path] = []
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            nvidia_roots.extend(Path(p) for p in spec.submodule_search_locations)
        venv_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        if venv_nvidia.is_dir():
            nvidia_roots.append(venv_nvidia)

        seen_roots: set[str] = set()
        for root in nvidia_roots:
            key = str(root.resolve()).lower()
            if key in seen_roots or not root.is_dir():
                continue
            seen_roots.add(key)
            for sub in root.iterdir():
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    candidates.append(bin_dir)

        # 3. System CUDA_PATH if present
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            cuda_bin = Path(cuda_path) / "bin"
            if cuda_bin.is_dir():
                candidates.append(cuda_bin)

        added: list[Path] = []
        current_path = os.environ.get("PATH", "")
        path_entries = [p.lower() for p in current_path.split(os.pathsep) if p]

        for bin_dir in candidates:
            resolved = str(bin_dir.resolve())
            norm = resolved.lower()
            if norm not in _REGISTERED_DLL_DIRS:
                add_dll_dir = getattr(os, "add_dll_directory", None)
                if callable(add_dll_dir):
                    try:
                        _DLL_DIR_HANDLES.append(add_dll_dir(resolved))
                    except OSError:
                        pass
                _REGISTERED_DLL_DIRS.add(norm)
                added.append(Path(resolved))
            if norm not in path_entries:
                current_path = f"{resolved}{os.pathsep}{current_path}"
                path_entries.insert(0, norm)

        if added:
            os.environ["PATH"] = current_path

        return added
