"""Allow launching Lyrid UI via `python -m lyrid.ui`."""

from lyrid.ui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
