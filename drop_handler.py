#!/usr/bin/env python3
"""
drop_handler.py — Thin Drag-and-Drop Entrypoint for Estagiaúdio.
Delegates implementation to estagiaudio.desktop.drop_handler while preserving
existing Windows Desktop shortcuts.
"""

import sys
from pathlib import Path

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estagiaudio.desktop.drop_handler import main

__all__ = ["main"]

if __name__ == "__main__":
    sys.exit(main())
