"""
estagiaudio.desktop
~~~~~~~~~~~~~~~~~~~
Windows desktop automations: Uvicorn launcher, folder watcher,
drag-and-drop handler, and shortcut generator.
"""

from estagiaudio.desktop.launcher import get_server_config, open_browser_delayed, print_banner
from estagiaudio.desktop.watcher import acquire_single_instance_lock, run_watcher, wait_for_file_ready

__all__ = [
    "acquire_single_instance_lock",
    "get_server_config",
    "open_browser_delayed",
    "print_banner",
    "run_watcher",
    "wait_for_file_ready",
]
