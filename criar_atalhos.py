#!/usr/bin/env python3
"""
criar_atalhos.py — Thin Shortcut Creator Entrypoint for Estagiaúdio.
Delegates implementation to estagiaudio.desktop.shortcuts.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estagiaudio.desktop.shortcuts import (
    create_shortcut,
    get_desktop_paths,
    get_startup_path,
    main,
)

__all__ = [
    "create_shortcut",
    "get_desktop_paths",
    "get_startup_path",
    "main",
]

if __name__ == "__main__":
    main()
