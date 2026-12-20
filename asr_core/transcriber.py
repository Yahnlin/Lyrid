"""Transcription orchestrator with streaming callbacks, cancel support, and RTF stats."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import faster_whisper
import numpy as np

from .audio import (
    TranscriptionCancelled,
    decode_audio_ffmpeg,
    iter_vad_segments,
)
from .config import (
    DEFAULT_CUDA_BATCH_SIZE,
    MODEL_SPECS,
    TranscribeOptions,
    parse_model_list,
)
from .models import ModelManager


@dataclass(frozen=True)
class TranscriptSegment:
    """A single recognized text segment with start/end timestamps in seconds."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Summary of one (media_file, model) transcription run."""

    input_path: Path
    output_path: Path
    model_name: str
    audio_duration: float
    elapsed_seconds: float
    rtf: float
    segment_count: int
    device: str = "cpu"
    cancelled: bool = False


@dataclass
class TranscriptionCallbacks:
    """Optional hooks for CLI printing or PySide6 QThread signal emission."""

    on_status: Callable[[str], None] | None = None
    on_segment: Callable[[TranscriptSegment, str], None] | None = None
    on_progress: Callable[[float, float], None] | None = None
    on_done: Callable[[TranscriptionResult], None] | None = None


def format_timestamp(seconds: float) -> str:
    """Format seconds as [HH:MM:SS]."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"


def format_segment_line(segment: TranscriptSegment, include_timestamps: bool) -> str:
    """Format a recognized segment as a single output line."""
    text = segment.text.strip()
    if include_timestamps:
        return f"{format_timestamp(segment.start)} {text}"
    return text


def build_output_path(input_path: Path, model_name: str) -> Path:
    """Return <input_dir>/<stem>_<model_name>.txt."""
    input_path = Path(input_path).resolve()
    return input_path.parent / f"{input_path.stem}_{model_name}.txt"


def transcribe_file(
    media_path: Path,
    options: TranscribeOptions,
    manager: ModelManager | None = None,
    callbacks: TranscriptionCallbacks | None = None,
    cancel_event: threading.Event | None = None,
) -> list[TranscriptionResult]:
    """Transcribe a single media file with one or more models.

    Audio is decoded once via FFmpeg pipe to 16kHz mono float32 PCM in memory
    (no temporary WAV files) and reused across all selected models.
    """
    media_path = Path(media_path).resolve()
    if not media_path.is_file():
        raise FileNotFoundError(f"找不到输入文件: {media_path}")

    models = parse_model_list(options.models)
    cb = callbacks or TranscriptionCallbacks()
    own_manager = manager is None
    mgr = manager or ModelManager(models_dir=options.models_dir)

    results: list[TranscriptionResult] = []
    cached_samples: np.ndarray | None = None
    cached_duration: float = 0.0

    try:
        if cancel_event is not None and cancel_event.is_set():
            return results

        if cb.on_status:
            cb.on_status(f"正在解码音频: {media_path.name}")
        t_dec = time.perf_counter()
        cached_samples, cached_duration = decode_audio_ffmpeg(
            media_path,
            sample_rate=options.vad.sample_rate,
            cancel_event=cancel_event,
        )
        dec_sec = time.perf_counter() - t_dec
        if cb.on_status:
            cb.on_status(
                f"解码完成: 时长 {cached_duration:.2f}s (解码耗时 {dec_sec:.2f}s)"
            )

        for model_name in models:
            if cancel_event is not None and cancel_event.is_set():
                break

            spec = MODEL_SPECS[model_name]
            if spec.backend == "sherpa":
                res = _run_sherpa_model(
                    media_path=media_path,
                    model_name=model_name,
                    samples=cached_samples,
                    audio_duration=cached_duration,
                    options=options,
                    manager=mgr,
                    callbacks=cb,
                    cancel_event=cancel_event,
                )
            else:
                res = _run_whisper_model(
                    media_path=media_path,
                    model_name=model_name,
                    samples=cached_samples,
                    audio_duration=cached_duration,
                    options=options,
                    manager=mgr,
                    callbacks=cb,
                    cancel_event=cancel_event,
                )

            results.append(res)
            if cb.on_done:
                cb.on_done(res)
            if res.cancelled:
                break
    except TranscriptionCancelled:
        if cb.on_status:
            cb.on_status(f"任务已取消: {media_path.name}")
    finally:
        # Explicitly drop decoded audio reference as soon as this file completes.
        cached_samples = None
        if own_manager:
            mgr.unload_all()

    return results


def transcribe_files(
    media_paths: Iterable[Path],
    options: TranscribeOptions,
    manager: ModelManager | None = None,
    callbacks: TranscriptionCallbacks | None = None,
    cancel_event: threading.Event | None = None,
) -> list[TranscriptionResult]:
    """Transcribe multiple media files sequentially, reusing loaded models."""
    own_manager = manager is None
    mgr = manager or ModelManager(models_dir=options.models_dir)
    all_results: list[TranscriptionResult] = []

    try:
        for path in media_paths:
            if cancel_event is not None and cancel_event.is_set():
                break
            file_results = transcribe_file(
                media_path=Path(path),
                options=options,
                manager=mgr,
                callbacks=callbacks,
                cancel_event=cancel_event,
            )
            all_results.extend(file_results)
            if any(r.cancelled for r in file_results):
                break
    finally:
        if own_manager:
            mgr.unload_all()

    return all_results


def _run_sherpa_model(
    media_path: Path,
    model_name: str,
    samples: np.ndarray,
    audio_duration: float,
    options: TranscribeOptions,
    manager: ModelManager,
    callbacks: TranscriptionCallbacks,
    cancel_event: threading.Event | None,
) -> TranscriptionResult:
    entry = manager.get_model_entry(
        model_name,
        threads=options.threads,
        device=options.device,
        compute_type=options.compute_type,
        on_status=callbacks.on_status,
    )
    recognizer = entry.instance
    output_path = build_output_path(media_path, model_name)
    vad_model_path = manager.get_vad_model_path(options.vad)

    if callbacks.on_status:
        callbacks.on_status(
            f"开始转写 [{model_name} | {entry.device}] -> {output_path.name}"
        )

    t0 = time.perf_counter()
    segment_count = 0
    cancelled = False

    with output_path.open("w", encoding="utf-8", newline="\n") as out_file:
        try:
            for vad_seg in iter_vad_segments(
                samples=samples,
                vad_model_path=vad_model_path,
                vad_config=options.vad,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                stream = recognizer.create_stream()
                stream.accept_waveform(options.vad.sample_rate, vad_seg.samples)
                recognizer.decode_stream(stream)
                text = (stream.result.text or "").strip()

                if text:
                    seg = TranscriptSegment(
                        start=vad_seg.start,
                        end=vad_seg.end,
                        text=text,
                    )
                    line = format_segment_line(seg, options.include_timestamps)
                    out_file.write(line + "\n")
                    out_file.flush()
                    segment_count += 1
                    if callbacks.on_segment:
                        callbacks.on_segment(seg, line)

                if callbacks.on_progress and audio_duration > 0:
                    callbacks.on_progress(
                        min(vad_seg.end, audio_duration),
                        audio_duration,
                    )
        except TranscriptionCancelled:
            cancelled = True

    elapsed = time.perf_counter() - t0
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0

    if not cancelled and callbacks.on_progress and audio_duration > 0:
        callbacks.on_progress(audio_duration, audio_duration)

    return TranscriptionResult(
        input_path=media_path,
        output_path=output_path,
        model_name=model_name,
        audio_duration=audio_duration,
        elapsed_seconds=elapsed,
        rtf=rtf,
        segment_count=segment_count,
        device=entry.device,
        cancelled=cancelled,
    )


def _run_whisper_model(
    media_path: Path,
    model_name: str,
    samples: np.ndarray,
    audio_duration: float,
    options: TranscribeOptions,
    manager: ModelManager,
    callbacks: TranscriptionCallbacks,
    cancel_event: threading.Event | None,
) -> TranscriptionResult:
    entry = manager.get_model_entry(
        model_name,
        threads=options.threads,
        device=options.device,
        compute_type=options.compute_type,
        on_status=callbacks.on_status,
    )
    model = entry.instance
    output_path = build_output_path(media_path, model_name)

    effective_batch_size = (
        options.batch_size
        if options.batch_size is not None
        else (DEFAULT_CUDA_BATCH_SIZE if entry.device == "cuda" else 1)
    )

    if callbacks.on_status:
        batch_info = f", batch={effective_batch_size}" if effective_batch_size > 1 else ""
        callbacks.on_status(
            f"开始转写 [{model_name} | {entry.device}/{entry.compute_type}{batch_info}] "
            f"-> {output_path.name}"
        )

    t0 = time.perf_counter()
    segment_count = 0
    cancelled = False

    if len(samples) == 0:
        with output_path.open("w", encoding="utf-8", newline="\n"):
            pass
        return TranscriptionResult(
            input_path=media_path,
            output_path=output_path,
            model_name=model_name,
            audio_duration=0.0,
            elapsed_seconds=time.perf_counter() - t0,
            rtf=0.0,
            segment_count=0,
            device=entry.device,
            cancelled=False,
        )

    transcribe_kwargs: dict[str, object] = {
        "vad_filter": True,
        "beam_size": options.beam_size,
    }
    if options.prompt:
        transcribe_kwargs["initial_prompt"] = options.prompt

    if effective_batch_size > 1:
        pipeline = faster_whisper.BatchedInferencePipeline(model=model)
        segments_iter, info = pipeline.transcribe(
            samples,
            batch_size=effective_batch_size,
            **transcribe_kwargs,
        )
    else:
        segments_iter, info = model.transcribe(samples, **transcribe_kwargs)

    info_duration = getattr(info, "duration", 0.0) or 0.0
    if info_duration > 0:
        audio_duration = float(info_duration)

    with output_path.open("w", encoding="utf-8", newline="\n") as out_file:
        for raw_seg in segments_iter:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            text = (raw_seg.text or "").strip()
            if text:
                seg = TranscriptSegment(
                    start=float(raw_seg.start),
                    end=float(raw_seg.end),
                    text=text,
                )
                line = format_segment_line(seg, options.include_timestamps)
                out_file.write(line + "\n")
                out_file.flush()
                segment_count += 1
                if callbacks.on_segment:
                    callbacks.on_segment(seg, line)

            if callbacks.on_progress and audio_duration > 0:
                callbacks.on_progress(
                    min(float(raw_seg.end), audio_duration),
                    audio_duration,
                )

    elapsed = time.perf_counter() - t0
    rtf = elapsed / audio_duration if audio_duration > 0 else 0.0

    if not cancelled and callbacks.on_progress and audio_duration > 0:
        callbacks.on_progress(audio_duration, audio_duration)

    return TranscriptionResult(
        input_path=media_path,
        output_path=output_path,
        model_name=model_name,
        audio_duration=audio_duration,
        elapsed_seconds=elapsed,
        rtf=rtf,
        segment_count=segment_count,
        device=entry.device,
        cancelled=cancelled,
    )
