"""Unified Lyrid CLI entry point."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

from lyrid.core import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_MODEL,
    DEFAULT_THREADS,
    MODEL_NAMES,
    MODEL_SPECS,
    ModelManager,
    TranscribeOptions,
    TranscriptionCallbacks,
    TranscriptionResult,
    TranscriptSegment,
    parse_model_list,
    transcribe_files,
)
from lyrid.platforms import (
    DEFAULT_DEVICE,
    DEVICE_CHOICES,
    get_platform_adapter,
    probe_cuda_status,
)


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lyrid",
        description="Lyrid 本地多模型音视频转文字工具（输出 UTF-8 .txt 到原文件同级目录）",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="一个或多个待转写的本地音视频文件路径（mp4/mkv/mp3/m4a/wav/ts/flv 等）",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"模型选择，支持逗号分隔多模型（如 qwen3,funasr）。"
            f"默认: {DEFAULT_MODEL}；可选: {', '.join(MODEL_NAMES)}"
        ),
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"CPU 推理线程数（默认: {DEFAULT_THREADS}）",
    )
    parser.add_argument(
        "-d",
        "--device",
        choices=DEVICE_CHOICES,
        default=DEFAULT_DEVICE,
        help=f"推理设备选择：auto（优先 GPU，缺库自动回退 CPU）/ cuda / cpu（默认: {DEFAULT_DEVICE}）",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="可选，覆盖 Whisper 计算精度（如 float16 / int8_float16 / int8）",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=DEFAULT_BEAM_SIZE,
        help=f"Whisper 束搜索宽度，1 为贪心最快（默认: {DEFAULT_BEAM_SIZE}）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Whisper 批量推理大小（>1 自动启用 BatchedInferencePipeline；默认 CUDA=8 / CPU=1）",
    )
    parser.add_argument(
        "--no-ts",
        action="store_true",
        help="关闭 [HH:MM:SS] 时间戳，仅输出纯文本",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="可选提示词（仅对 Whisper 模型生效，透传给 initial_prompt）",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="可选，覆盖默认 models/ 目录路径",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="列出可用模型、平台能力及本地文件就绪状态后退出",
    )
    return parser


def _print_models(models_dir: Path | None) -> int:
    mgr = ModelManager(models_dir=models_dir)
    caps = get_platform_adapter().capabilities()
    cuda_status = probe_cuda_status()
    print(f"平台环境  : {caps.os_name} ({caps.display_server})", flush=True)
    print(f"模型根目录: {mgr.models_dir}", flush=True)
    print(f"GPU 状态  : {cuda_status.reason}", flush=True)
    if cuda_status.gpu_count > 0 and not cuda_status.whisper_cuda_ready:
        print(f"启用提示  : {cuda_status.install_hint}", flush=True)
    for key in MODEL_NAMES:
        spec = MODEL_SPECS[key]
        missing = mgr.check_model_files(key)
        status = "就绪" if not missing else f"缺失 {len(missing)} 项"
        print(
            f"  - {key:<14} [{status}]  {spec.display_name} — {spec.description}",
            flush=True,
        )
        for m in missing:
            print(f"      缺少: {m}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        return _print_models(args.models_dir)

    if not args.files:
        parser.error("请至少传入一个音视频文件，或使用 --list-models 查看模型状态。")

    if args.threads < 1:
        parser.error("--threads 必须大于等于 1。")
    if args.beam_size < 1:
        parser.error("--beam-size 必须大于等于 1。")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size 必须大于等于 1。")

    try:
        selected_models = parse_model_list(args.model)
    except ValueError as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 1

    input_paths: list[Path] = []
    for raw_file in args.files:
        path = Path(raw_file).expanduser().resolve()
        if not path.is_file():
            print(f"[错误] 输入文件不存在: {path}", file=sys.stderr, flush=True)
            return 1
        input_paths.append(path)

    cancel_event = threading.Event()

    def _handle_sigint(_signum: int, _frame: object) -> None:
        if not cancel_event.is_set():
            cancel_event.set()
            print("\n[提示] 收到中断信号，正在停止当前任务...", file=sys.stderr, flush=True)

    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_sigint)

    def _on_status(msg: str) -> None:
        print(f"[INFO] {msg}", flush=True)

    def _on_segment(_seg: TranscriptSegment, line: str) -> None:
        print(line, flush=True)

    def _on_done(res: TranscriptionResult) -> None:
        tag = "已取消" if res.cancelled else "完成"
        if res.segment_count == 0 and not res.cancelled:
            print(f"[INFO] [{res.model_name}] 未检测到有效语音片段。", flush=True)
        print(
            f"[{tag}] 模型={res.model_name} | 设备={res.device} | 片段={res.segment_count} | "
            f"音频={res.audio_duration:.2f}s | 耗时={res.elapsed_seconds:.2f}s | "
            f"RTF={res.rtf:.3f}\n"
            f"       输出: {res.output_path}",
            flush=True,
        )

    callbacks = TranscriptionCallbacks(
        on_status=_on_status,
        on_segment=_on_segment,
        on_done=_on_done,
    )
    options = TranscribeOptions(
        models=selected_models,
        threads=args.threads,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        batch_size=args.batch_size,
        include_timestamps=not args.no_ts,
        prompt=args.prompt,
        models_dir=args.models_dir,
    )

    try:
        results = transcribe_files(
            media_paths=input_paths,
            options=options,
            callbacks=callbacks,
            cancel_event=cancel_event,
        )
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_sigint)

    if cancel_event.is_set() or any(r.cancelled for r in results):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
