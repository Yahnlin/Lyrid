"""FFmpeg pipe audio decoding and Silero VAD speech segmentation."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import sherpa_onnx

from .config import VadConfig
from .paths import get_runtime_dir


@dataclass(frozen=True)
class SpeechSegment:
    """A single speech segment extracted by VAD."""

    start: float
    end: float
    samples: np.ndarray


class TranscriptionCancelled(Exception):
    """Raised internally when a cancel_event is triggered during processing."""


def ensure_ffmpeg() -> str:
    """Locate ffmpeg in local runtime/ first, then fall back to system PATH."""
    exe_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    runtime_candidates = (
        get_runtime_dir() / "ffmpeg" / "bin" / exe_name,
        get_runtime_dir() / "ffmpeg" / exe_name,
    )
    for candidate in runtime_candidates:
        if candidate.is_file():
            return str(candidate)

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "未在本地 runtime/ 或系统 PATH 中找到 ffmpeg，请先安装 FFmpeg 并确保可在命令行调用。"
        )
    return ffmpeg_path


def decode_audio_ffmpeg(
    media_path: Path,
    sample_rate: int = 16000,
    cancel_event: threading.Event | None = None,
) -> tuple[np.ndarray, float]:
    """Decode any media file to 16kHz mono float32 PCM in memory via FFmpeg pipe.

    No temporary WAV file is created. Supports cancellation via cancel_event.
    """
    media_path = Path(media_path)
    if not media_path.is_file():
        raise FileNotFoundError(f"输入文件不存在: {media_path}")

    ffmpeg_exe = ensure_ffmpeg()
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]

    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )

    chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            data = proc.stderr.read(4096)
            if not data:
                break
            stderr_chunks.append(data)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    try:
        assert proc.stdout is not None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise TranscriptionCancelled("音频解码已取消。")

            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            chunks.append(chunk)

        return_code = proc.wait()
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        stderr_thread.join(timeout=5)
        if proc.stderr is not None:
            proc.stderr.close()

    if return_code != 0:
        err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg 解码失败 (exit={return_code}): {err_msg or media_path}"
        )

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32), 0.0

    # Ensure alignment to 4-byte float32 boundary.
    usable_len = (len(raw_bytes) // 4) * 4
    if usable_len == 0:
        return np.zeros(0, dtype=np.float32), 0.0

    samples = np.frombuffer(raw_bytes[:usable_len], dtype=np.float32).copy()
    duration = len(samples) / float(sample_rate)
    return samples, duration


def iter_vad_segments(
    samples: np.ndarray,
    vad_model_path: Path,
    vad_config: VadConfig,
    cancel_event: threading.Event | None = None,
) -> Iterator[SpeechSegment]:
    """Yield speech segments from a 16kHz mono float32 waveform using Silero VAD."""
    if len(samples) == 0:
        return

    vad_model_path = Path(vad_model_path)
    if not vad_model_path.is_file():
        raise FileNotFoundError(f"Silero VAD 模型文件不存在: {vad_model_path}")

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(vad_model_path)
    cfg.silero_vad.threshold = vad_config.threshold
    cfg.silero_vad.min_silence_duration = vad_config.min_silence_duration
    cfg.silero_vad.min_speech_duration = vad_config.min_speech_duration
    cfg.silero_vad.max_speech_duration = vad_config.max_speech_duration
    cfg.sample_rate = vad_config.sample_rate
    cfg.num_threads = 1
    cfg.provider = "cpu"

    if not cfg.validate():
        raise ValueError(f"Silero VAD 配置校验失败: {vad_model_path}")

    vad = sherpa_onnx.VoiceActivityDetector(
        cfg,
        buffer_size_in_seconds=vad_config.buffer_size_in_seconds,
    )

    window_size = cfg.silero_vad.window_size
    sample_rate = float(vad_config.sample_rate)
    total_samples = len(samples)

    def _drain_ready() -> Iterator[SpeechSegment]:
        while not vad.empty():
            if cancel_event is not None and cancel_event.is_set():
                raise TranscriptionCancelled("VAD 切分已取消。")
            seg = vad.front
            start_sec = seg.start / sample_rate
            # Copy before pop() because vad.front returns a reference invalidated on pop.
            seg_samples = np.array(seg.samples, dtype=np.float32, copy=True)
            end_sec = start_sec + len(seg_samples) / sample_rate
            vad.pop()
            yield SpeechSegment(start=start_sec, end=end_sec, samples=seg_samples)

    for offset in range(0, total_samples, window_size):
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled("VAD 切分已取消。")
        chunk = samples[offset : offset + window_size]
        vad.accept_waveform(chunk)
        yield from _drain_ready()

    vad.flush()
    yield from _drain_ready()
