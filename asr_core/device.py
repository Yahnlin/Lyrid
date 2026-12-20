"""Runtime device probing, CUDA DLL registration, and GPU/CPU resolution hooks."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import ctranslate2
import onnxruntime

DEVICE_CHOICES: tuple[str, ...] = ("auto", "cuda", "cpu")
DEFAULT_DEVICE: str = "auto"

CUDA_INSTALL_HINT: str = (
    "uv pip install --python .venv\\Scripts\\python.exe "
    "nvidia-cublas-cu12 nvidia-cudnn-cu12"
)

# Keep Windows DLL directory handles alive for the lifetime of the process.
_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_DLL_DIRS: set[str] = set()


@dataclass(frozen=True)
class CudaStatus:
    """Snapshot of local GPU hardware and runtime library availability."""

    gpu_count: int
    cublas_available: bool
    cudnn_available: bool
    whisper_cuda_ready: bool
    sherpa_cuda_ready: bool
    missing_libs: tuple[str, ...]
    reason: str
    install_hint: str = CUDA_INSTALL_HINT


def register_cuda_dll_dirs() -> list[Path]:
    """Register pip-installed NVIDIA CUDA/cuDNN or CUDA_PATH bin folders on Windows.

    Safe to call multiple times; no-op on non-Windows platforms.
    """
    if sys.platform != "win32":
        return []

    candidates: list[Path] = []

    # 1. Pip-installed nvidia-* wheels inside the active environment (site-packages/nvidia/*/bin)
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

    # 2. System CUDA_PATH if present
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


def _can_load_shared_lib(names: tuple[str, ...]) -> bool:
    for name in names:
        try:
            if sys.platform == "win32":
                ctypes.WinDLL(name)
            else:
                ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def probe_cuda_status() -> CudaStatus:
    """Detect whether CUDA GPU acceleration is available for Whisper and Sherpa."""
    register_cuda_dll_dirs()

    try:
        gpu_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        gpu_count = 0

    if sys.platform == "win32":
        cublas_names = ("cublas64_12.dll",)
        cudnn_names = ("cudnn_ops64_9.dll", "cudnn_ops_infer64_8.dll")
    else:
        cublas_names = ("libcublas.so.12",)
        cudnn_names = ("libcudnn_ops.so.9", "libcudnn_ops_infer.so.8")

    cublas_ok = _can_load_shared_lib(cublas_names) if gpu_count > 0 else False
    cudnn_ok = _can_load_shared_lib(cudnn_names) if gpu_count > 0 else False

    missing: list[str] = []
    if gpu_count > 0:
        if not cublas_ok:
            missing.append(cublas_names[0])
        if not cudnn_ok:
            missing.append(cudnn_names[0])

    whisper_ready = gpu_count > 0 and cublas_ok and cudnn_ok
    providers = onnxruntime.get_available_providers()
    sherpa_ready = gpu_count > 0 and ("CUDAExecutionProvider" in providers)

    if gpu_count == 0:
        reason = "未检测到可用的 CUDA GPU"
    elif whisper_ready:
        reason = f"CUDA GPU 已就绪（检测到 {gpu_count} 张卡）"
    else:
        reason = f"检测到 {gpu_count} 张 CUDA GPU，但缺少运行库: {', '.join(missing)}"

    return CudaStatus(
        gpu_count=gpu_count,
        cublas_available=cublas_ok,
        cudnn_available=cudnn_ok,
        whisper_cuda_ready=whisper_ready,
        sherpa_cuda_ready=sherpa_ready,
        missing_libs=tuple(missing),
        reason=reason,
    )


def _pick_default_cuda_compute_type() -> str:
    try:
        supported = set(ctranslate2.get_supported_compute_types("cuda"))
    except Exception:
        return "float16"
    for preferred in ("float16", "int8_float16", "bfloat16", "float32"):
        if preferred in supported:
            return preferred
    return "float16"


def validate_device(raw: str) -> str:
    value = raw.strip().lower()
    if value not in DEVICE_CHOICES:
        raise ValueError(
            f"不支持的设备选项: {raw}。可选值: {', '.join(DEVICE_CHOICES)}"
        )
    return value


def resolve_whisper_runtime(
    requested_device: str = DEFAULT_DEVICE,
    compute_type: str | None = None,
) -> tuple[str, str, str | None]:
    """Resolve (actual_device, actual_compute_type, optional_notice) for Whisper."""
    req = validate_device(requested_device)

    if req == "cpu":
        return "cpu", compute_type or "int8", None

    status = probe_cuda_status()
    if status.whisper_cuda_ready:
        return "cuda", compute_type or _pick_default_cuda_compute_type(), None

    if req == "cuda":
        raise RuntimeError(
            f"无法启用 Whisper GPU 加速：{status.reason}。\n"
            f"请在项目根目录执行以下命令安装 CUDA 运行库：\n  {status.install_hint}"
        )

    # req == "auto": graceful fallback to CPU
    notice: str | None = None
    if status.gpu_count > 0:
        notice = (
            f"{status.reason}，Whisper 自动回退 CPU"
            f"（如需开启 GPU 加速请运行: {status.install_hint}）"
        )
    return "cpu", compute_type or "int8", notice


def resolve_sherpa_provider(
    requested_device: str = DEFAULT_DEVICE,
) -> tuple[str, str | None]:
    """Resolve (provider, optional_notice) for sherpa-onnx models."""
    req = validate_device(requested_device)
    if req == "cpu":
        return "cpu", None

    status = probe_cuda_status()
    if status.sherpa_cuda_ready:
        return "cuda", None

    if req == "cuda":
        return "cpu", "当前 sherpa-onnx 为 CPU 构建，该模型继续使用 CPU 推理。"
    return "cpu", None
