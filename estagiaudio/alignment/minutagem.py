"""
estagiaudio.alignment.minutagem
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Timestamp and interval formatting utilities for Estagiaúdio.
Enforces standard [HH:MM:SS - HH:MM:SS] minutagem representations.
"""

import math
from typing import Union


def format_seconds_to_hhmmss(seconds: Union[int, float]) -> str:
    """
    Formats a duration in seconds into a zero-padded HH:MM:SS string.

    Args:
        seconds: Float or int duration in seconds. Negative values are clamped to 0.

    Returns:
        String in 'HH:MM:SS' format.
    """
    total_seconds = int(max(0, math.floor(float(seconds) + 0.5)))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_interval(start_sec: Union[int, float], end_sec: Union[int, float]) -> str:
    """
    Formats start and end seconds into standard minutagem interval [HH:MM:SS - HH:MM:SS].

    Args:
        start_sec: Start time in seconds.
        end_sec: End time in seconds.

    Returns:
        Formatted interval string, e.g. '[00:01:14 - 00:01:36]'.
    """
    start_fmt = format_seconds_to_hhmmss(start_sec)
    end_fmt = format_seconds_to_hhmmss(end_sec)
    return f"[{start_fmt} - {end_fmt}]"
