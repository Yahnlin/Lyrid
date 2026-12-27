"""Cross-platform GPU/CUDA probing and runtime resolution hooks."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

import ctranslate2
import onnxruntime

from . import get_platform_adapter

DEVICE_CHOICES: tuple[str, ...] = ("auto", "cuda", "cpu")
DEFAULT_DEVICE: str = "auto"

CUDA_INSTALL_HINT: str = "uv sync --extra cuda"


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


def register_cuda_dll_dirs(extra_dirs: tuple[Path, ...] = ()) -> list[Path]:
    """Register local NVIDIA CUDA/cuDNN runtime directories via the active platform adapter."""
    return get_platform_adapter().register_gpu_runtime_dirs(extra_dirs=extra_dirs)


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


def probe_cuda_status(extra_dirs: tuple[Path, ...] = ()) -> CudaStatus:
    """Detect whether CUDA GPU acceleration is available for Whisper and Sherpa."""
    adapter = get_platform_adapter()
    adapter.register_gpu_runtime_dirs(extra_dirs=extra_dirs)

    try:
        gpu_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        gpu_count = 0

    cublas_names, cudnn_names = adapter.cuda_shared_lib_names()
    cublas_ok = _can_load_shared_lib(cublas_names) if (gpu_count > 0 and cublas_names) else False
    cudnn_ok = _can_load_shared_lib(cudnn_names) if (gpu_count > 0 and cudnn_names) else False

    missing: list[str] = []
    if gpu_count > 0:
        if cublas_names and not cublas_ok:
            missing.append(cublas_names[0])
        if cudnn_names and not cudnn_ok:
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
        install_hint=adapter.cuda_install_hint(),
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
