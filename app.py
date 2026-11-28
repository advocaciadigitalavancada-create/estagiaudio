#!/usr/bin/env python3
"""
app.py — Thin Desktop Launcher Entrypoint for Estagiaúdio.
Delegates implementation to estagiaudio.desktop.launcher while preserving
direct CLI/batch execution and compatibility re-exports.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estagiaudio.desktop.launcher import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    get_server_config,
    main,
    open_browser_delayed,
    print_banner,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "get_server_config",
    "main",
    "open_browser_delayed",
    "print_banner",
]

if __name__ == "__main__":
    main()
