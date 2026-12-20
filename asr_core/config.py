"""Configuration, model registry, and path resolution for local ASR models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .device import DEFAULT_DEVICE, DEVICE_CHOICES, validate_device

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

DEFAULT_MODEL: str = "qwen3"
DEFAULT_THREADS: int = 6
DEFAULT_BEAM_SIZE: int = 5
DEFAULT_CUDA_BATCH_SIZE: int = 8

MODEL_NAMES: tuple[str, ...] = (
    "qwen3",
    "funasr",
    "whisper-turbo",
    "whisper-v3",
)
SHERPA_MODELS: frozenset[str] = frozenset({"qwen3", "funasr"})
WHISPER_MODELS: frozenset[str] = frozenset({"whisper-turbo", "whisper-v3"})


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata describing a locally deployed ASR model."""

    key: str
    display_name: str
    backend: str  # "sherpa" or "whisper"
    rel_dir: str
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3": ModelSpec(
        key="qwen3",
        display_name="Qwen3-ASR-0.6B (int8)",
        backend="sherpa",
        rel_dir="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        description="中文 / 纯英 / 中英混合主力（ONNX int8）",
    ),
    "funasr": ModelSpec(
        key="funasr",
        display_name="Fun-ASR-Nano (int8)",
        backend="sherpa",
        rel_dir="sherpa-onnx-funasr-nano-int8-2025-12-30",
        description="中文 / 中英混合对照（ONNX int8）",
    ),
    "whisper-turbo": ModelSpec(
        key="whisper-turbo",
        display_name="Whisper large-v3-turbo (int8)",
        backend="whisper",
        rel_dir="whisper/large-v3-turbo",
        description="纯英文主力（faster-whisper）",
    ),
    "whisper-v3": ModelSpec(
        key="whisper-v3",
        display_name="Whisper large-v3 (int8)",
        backend="whisper",
        rel_dir="whisper/large-v3",
        description="复杂嘈杂英文高精度兜底（faster-whisper）",
    ),
}


@dataclass(frozen=True)
class VadConfig:
    """Silero VAD segmentation parameters to avoid long-audio OOM."""

    threshold: float = 0.5
    min_silence_duration: float = 0.5
    min_speech_duration: float = 0.25
    max_speech_duration: float = 25.0
    sample_rate: int = 16000
    buffer_size_in_seconds: float = 60.0
    rel_model_path: str = "vad/silero_vad.onnx"


@dataclass(frozen=True)
class TranscribeOptions:
    """User-configurable options shared between CLI and future PySide6 Toolbar."""

    models: tuple[str, ...] = (DEFAULT_MODEL,)
    threads: int = DEFAULT_THREADS
    device: str = DEFAULT_DEVICE
    compute_type: str | None = None
    beam_size: int = DEFAULT_BEAM_SIZE
    batch_size: int | None = None
    include_timestamps: bool = True
    prompt: str | None = None
    vad: VadConfig = field(default_factory=VadConfig)
    models_dir: Path | None = None

    def __post_init__(self) -> None:
        validate_device(self.device)
        if self.threads < 1:
            raise ValueError("threads 必须大于等于 1。")
        if self.beam_size < 1:
            raise ValueError("beam_size 必须大于等于 1。")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size 必须大于等于 1。")


def resolve_models_dir(models_dir: Path | None = None) -> Path:
    """Return the models root directory, defaulting to <project_root>/models."""
    if models_dir is None:
        return MODELS_DIR
    return Path(models_dir).resolve()


def parse_model_list(raw: str | Iterable[str]) -> tuple[str, ...]:
    """Parse and validate a comma-separated string or iterable of model keys."""
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    else:
        items = [str(part).strip().lower() for part in raw if str(part).strip()]

    if not items:
        raise ValueError("至少需要指定一个模型名称。")

    deduped: list[str] = []
    seen: set[str] = set()
    invalid: list[str] = []
    for item in items:
        if item not in MODEL_SPECS:
            invalid.append(item)
        elif item not in seen:
            seen.add(item)
            deduped.append(item)

    if invalid:
        valid_str = ", ".join(MODEL_NAMES)
        raise ValueError(f"不支持的模型: {', '.join(invalid)}。可选值: {valid_str}")

    return tuple(deduped)
