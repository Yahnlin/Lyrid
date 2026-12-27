# Lyrid

Cross-platform modular speech recognition (ASR), multi-channel desktop lyrics overlay, realtime translation, and offline media transcription tool.

## Architecture

```text
src/lyrid/
├── cli.py                 # Unified CLI entrypoint (`lyrid` / `python -m lyrid`)
├── core/                  # Pure cross-platform engine (L0–L3)
│   ├── paths.py           # Portable / OS-standard writable data dirs & frozen-app support
│   ├── config.py          # Model registry, VAD config, transcription options
│   ├── audio.py           # FFmpeg pipe decoding, Silero VAD segmentation & AudioSource base
│   ├── models.py          # Thread-safe shared ModelManager (cache / lazy load / unload)
│   ├── transcriber.py     # Transcription orchestration, callbacks, cancellation & RTF stats
│   ├── assets/            # L0 zero-binary asset manifest (`catalog.json`) & model manager
│   ├── engines/           # L1 pluggable ASR engine interfaces (offline / streaming / cloud)
│   ├── translators/       # L3 pluggable translation interfaces (OpenAI-compatible / Ollama / DeepL)
│   └── exporters/         # L3 subtitle & text exporters (TXT / SRT / VTT / ASS)
├── platforms/             # OS-specific adapters isolated from core logic
│   ├── base.py            # PlatformAdapter protocol & capability flags
│   ├── device.py          # Cross-platform GPU / CUDA probing & runtime selection
│   ├── win/               # Windows adapter (CUDA DLL dir registration, future WASAPI & Win32 overlay)
│   ├── macos/             # macOS adapter skeleton (future Core Audio Tap, NSWindow, SpeechAnalyzer)
│   └── linux/             # Linux adapter skeleton (future PipeWire, X11/Wayland, CUDA .so loading)
└── ui/                    # L4 PySide6 Toolbar & floating desktop lyrics windows
```

## Quick Start (`uv`)

```powershell
# Sync virtual environment and dependencies
uv sync

# Optional: enable NVIDIA CUDA runtime libs on Windows/Linux
uv sync --extra cuda

# List local models and GPU readiness
uv run lyrid --list-models

# Transcribe local media (outputs <stem>_<model>.txt alongside the input file)
uv run lyrid "path/to/video.mp4"
uv run lyrid -m qwen3,funasr "path/to/meeting.mkv"
```
