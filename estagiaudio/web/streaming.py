"""
estagiaudio.web.streaming
~~~~~~~~~~~~~~~~~~~~~~~~~
HTTP 206 Partial Content (Byte-Range) media streaming helper.
"""

import re
from pathlib import Path
from typing import Optional

from fastapi import Response
from fastapi.responses import FileResponse

from estagiaudio.constants import MEDIA_MIME_TYPES


def build_audio_stream_response(file_path: Path, range_header: Optional[str]) -> Response:
    """Builds a 200, 206 Partial Content, or 416 Range Not Satisfiable response."""
    file_size = file_path.stat().st_size
    media_type = MEDIA_MIME_TYPES.get(file_path.suffix.lower(), "application/octet-stream")

    if not range_header:
        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )

    range_match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not range_match:
        return Response(
            status_code=416,
            content="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    start_str, end_str = range_match.groups()

    if start_str and end_str:
        start = int(start_str)
        end = int(end_str)
    elif start_str and not end_str:
        start = int(start_str)
        end = file_size - 1
    elif not start_str and end_str:
        suffix = int(end_str)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        return Response(
            status_code=416,
            content="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    if start < 0 or start >= file_size or end < start or end >= file_size:
        return Response(
            status_code=416,
            content="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}", "Accept-Ranges": "bytes"},
        )

    chunk_length = end - start + 1
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_data = f.read(chunk_length)

    return Response(
        content=chunk_data,
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(len(chunk_data)),
        },
    )
