"""Allow running Lyrid via `python -m lyrid`."""

from lyrid.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
