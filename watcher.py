#!/usr/bin/env python3
"""
watcher.py — Thin Folder Watcher Entrypoint for Estagiaúdio.
Delegates implementation to estagiaudio.desktop.watcher while preserving
existing .bat/.lnk invocations and symbol exports.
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

from estagiaudio.desktop.watcher import (
    DONE_DIR,
    ERROR_DIR,
    LOCK_FILE,
    OUTPUT_DIR,
    WATCH_DIR,
    acquire_single_instance_lock,
    is_pid_running,
    notify_windows,
    run_watcher,
    wait_for_file_ready,
)

__all__ = [
    "DONE_DIR",
    "ERROR_DIR",
    "LOCK_FILE",
    "OUTPUT_DIR",
    "WATCH_DIR",
    "acquire_single_instance_lock",
    "is_pid_running",
    "notify_windows",
    "run_watcher",
    "wait_for_file_ready",
]

if __name__ == "__main__":
    run_watcher()
