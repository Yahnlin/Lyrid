"""Lazy-loading, thread-safe model manager for sherpa-onnx and faster-whisper."""

from __future__ import annotations

import gc
import inspect
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import faster_whisper
import sherpa_onnx

from .config import MODEL_SPECS, VadConfig, resolve_models_dir
from .device import (
    DEFAULT_DEVICE,
    resolve_sherpa_provider,
    resolve_whisper_runtime,
)

StatusCallback = Callable[[str], None]


@dataclass(frozen=True)
class LoadedModel:
    """A loaded model instance paired with its resolved runtime metadata."""

    model_name: str
    backend: str
    threads: int
    device: str
    compute_type: str
    instance: Any


class ModelManager:
    """Manages loading, caching, and explicit unloading of ASR models.

    CLI runs create a manager for the process lifetime; future PySide6 Toolbar
    can keep a long-lived manager to reuse warm models across jobs and call
    unload() / unload_all() to free RAM on demand.
    """

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir: Path = resolve_models_dir(models_dir)
        self._lock = threading.Lock()
        self._cache: dict[str, LoadedModel] = {}

    def get_vad_model_path(self, vad_config: VadConfig | None = None) -> Path:
        cfg = vad_config or VadConfig()
        return self.models_dir / cfg.rel_model_path

    def check_model_files(self, model_name: str) -> list[Path]:
        """Return a list of missing required files/directories for model_name."""
        if model_name not in MODEL_SPECS:
            raise ValueError(f"未知模型: {model_name}")

        spec = MODEL_SPECS[model_name]
        model_dir = self.models_dir / spec.rel_dir
        required: list[Path]

        if model_name == "qwen3":
            required = [
                model_dir / "conv_frontend.onnx",
                model_dir / "encoder.int8.onnx",
                model_dir / "decoder.int8.onnx",
                model_dir / "tokenizer",
                self.get_vad_model_path(),
            ]
        elif model_name == "funasr":
            required = [
                model_dir / "encoder_adaptor.int8.onnx",
                model_dir / "llm.int8.onnx",
                model_dir / "embedding.int8.onnx",
                model_dir / "Qwen3-0.6B",
                self.get_vad_model_path(),
            ]
        else:
            required = [
                model_dir / "model.bin",
                model_dir / "config.json",
                model_dir / "tokenizer.json",
            ]

        return [p for p in required if not p.exists()]

    def loaded_models(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def unload(self, model_name: str) -> bool:
        with self._lock:
            removed = self._cache.pop(model_name, None) is not None
        if removed:
            gc.collect()
        return removed

    def unload_all(self) -> None:
        with self._lock:
            had_any = bool(self._cache)
            self._cache.clear()
        if had_any:
            gc.collect()

    def get_model(
        self,
        model_name: str,
        threads: int,
        device: str = DEFAULT_DEVICE,
        compute_type: str | None = None,
        on_status: StatusCallback | None = None,
    ) -> Any:
        """Return a cached model instance or load it on demand."""
        return self.get_model_entry(
            model_name=model_name,
            threads=threads,
            device=device,
            compute_type=compute_type,
            on_status=on_status,
        ).instance

    def get_model_entry(
        self,
        model_name: str,
        threads: int,
        device: str = DEFAULT_DEVICE,
        compute_type: str | None = None,
        on_status: StatusCallback | None = None,
    ) -> LoadedModel:
        """Return a cached LoadedModel (with resolved device/compute_type) or load it."""
        if model_name not in MODEL_SPECS:
            raise ValueError(f"未知模型: {model_name}")

        spec = MODEL_SPECS[model_name]
        if spec.backend == "whisper":
            actual_device, actual_compute, notice = resolve_whisper_runtime(
                requested_device=device,
                compute_type=compute_type,
            )
        else:
            actual_device, notice = resolve_sherpa_provider(requested_device=device)
            actual_compute = "int8"

        with self._lock:
            entry = self._cache.get(model_name)
            if (
                entry is not None
                and entry.threads == threads
                and entry.device == actual_device
                and entry.compute_type == actual_compute
            ):
                return entry
            if entry is not None:
                del self._cache[model_name]
                gc.collect()

        missing = self.check_model_files(model_name)
        if missing:
            missing_str = "\n  - ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"模型 '{model_name}' 缺少必要文件:\n  - {missing_str}"
            )

        if notice and on_status:
            on_status(notice)

        if on_status:
            on_status(
                f"正在加载模型 {spec.display_name} "
                f"(device={actual_device}, compute={actual_compute}, threads={threads})..."
            )

        t0 = time.perf_counter()
        instance = self._load_model(
            model_name=model_name,
            threads=threads,
            device=actual_device,
            compute_type=actual_compute,
        )
        load_sec = time.perf_counter() - t0

        loaded = LoadedModel(
            model_name=model_name,
            backend=spec.backend,
            threads=threads,
            device=actual_device,
            compute_type=actual_compute,
            instance=instance,
        )
        with self._lock:
            self._cache[model_name] = loaded

        if on_status:
            on_status(f"模型 {spec.display_name} 加载完成 ({load_sec:.2f}s)")
        return loaded

    def _load_model(
        self,
        model_name: str,
        threads: int,
        device: str,
        compute_type: str,
    ) -> Any:
        spec = MODEL_SPECS[model_name]
        model_dir = self.models_dir / spec.rel_dir

        if model_name == "qwen3":
            factory = sherpa_onnx.OfflineRecognizer.from_qwen3_asr
            kwargs = _filter_kwargs(
                factory,
                {
                    "conv_frontend": str(model_dir / "conv_frontend.onnx"),
                    "encoder": str(model_dir / "encoder.int8.onnx"),
                    "decoder": str(model_dir / "decoder.int8.onnx"),
                    "tokenizer": str(model_dir / "tokenizer"),
                    "num_threads": threads,
                    "provider": device,
                },
            )
            return factory(**kwargs)

        if model_name == "funasr":
            factory = sherpa_onnx.OfflineRecognizer.from_funasr_nano
            kwargs = _filter_kwargs(
                factory,
                {
                    "encoder_adaptor": str(model_dir / "encoder_adaptor.int8.onnx"),
                    "llm": str(model_dir / "llm.int8.onnx"),
                    "embedding": str(model_dir / "embedding.int8.onnx"),
                    "tokenizer": str(model_dir / "Qwen3-0.6B"),
                    "num_threads": threads,
                    "provider": device,
                },
            )
            return factory(**kwargs)

        if spec.backend == "whisper":
            return faster_whisper.WhisperModel(
                str(model_dir),
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                local_files_only=True,
            )

        raise ValueError(f"不支持的模型后端: {spec.backend}")


def _filter_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against a callable's signature for forward/backward safety."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}
