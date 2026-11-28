"""
estagiaudio.whatsapp.parser
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Parser for exported WhatsApp chat logs (.txt), attachment detection,
and safe ZIP extraction for client-exported WhatsApp archives.
"""

import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

AUDIO_EXT = (".opus", ".m4a", ".mp3", ".ogg", ".wav", ".aac")
VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".webm")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif")

# Covers the 3 main WhatsApp export formats:
#   1) [DD/MM/AAAA, HH:MM:SS] Remetente: msg
#   2) D/M/AA, H:MM - Remetente: msg
#   3) DD/MM/AAAA HH:MM - Remetente: msg
_PATTERNS = [
    (
        re.compile(r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.*?):\s(.*)$"),
        re.compile(r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.*)$"),
    ),
    (
        re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}(?::\d{2})?)\s+-\s+(.*?):\s(.*)$"),
        re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}(?::\d{2})?)\s+-\s+(.*)$"),
    ),
    (
        re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4})\s+(\d{1,2}:\d{2}(?::\d{2})?)\s+-\s+(.*?):\s(.*)$"),
        re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4})\s+(\d{1,2}:\d{2}(?::\d{2})?)\s+-\s+(.*)$"),
    ),
]

_AUDIO_PATTERN = "|".join(re.escape(e[1:]) for e in AUDIO_EXT)
_IMAGE_PATTERN = "|".join(re.escape(e[1:]) for e in IMAGE_EXT)
_VIDEO_PATTERN = "|".join(re.escape(e[1:]) for e in VIDEO_EXT)
_ALL_EXT = f"{_AUDIO_PATTERN}|{_IMAGE_PATTERN}|{_VIDEO_PATTERN}|pdf|vcf|doc|docx"

_RE_ATTACH = re.compile(
    r"(?:"
    r"<anexado:\s*(.+?)>"
    r"|"
    r"([\w\-\.\s]+?\.(?:" + _ALL_EXT + r"))\s+\(arquivo anexado\)"
    r"|"
    r"([\w\-\.\s]+?\.(?:" + _ALL_EXT + r"))\s+\(archivo adjunto\)"
    r")",
    re.IGNORECASE,
)


def _clean_whatsapp_line(raw_line: str) -> str:
    """Strips invisible Unicode directional marks and BOM added by WhatsApp exports."""
    return raw_line.replace("\u200e", "").replace("\u200f", "").replace("\ufeff", "").strip()


def _normalizar_data_hora(date_str: str, time_str: str) -> Tuple[str, str]:
    """Normalizes date to DD/MM/YYYY and time to HH:MM:SS."""
    partes = date_str.split("/")
    if len(partes) == 3:
        d, m, a = partes
        if len(a) == 2:
            a = "20" + a
        date_str = f"{int(d):02d}/{int(m):02d}/{a}"
    t_partes = time_str.split(":")
    if len(t_partes) == 2:
        h, mn = t_partes
        time_str = f"{int(h):02d}:{int(mn):02d}:00"
    elif len(t_partes) == 3:
        h, mn, s = t_partes
        time_str = f"{int(h):02d}:{int(mn):02d}:{int(s):02d}"
    return date_str, time_str


def _match_line(line: str) -> Optional[Tuple[str, str, str, str]]:
    """Matches a cleaned line against WhatsApp message patterns, returning (date, time, sender, content)."""
    for pat_sender, pat_system in _PATTERNS:
        m = pat_sender.match(line)
        if m:
            date, time_str, sender, content = m.groups()
            date, time_str = _normalizar_data_hora(date, time_str)
            return date, time_str, sender.strip(), content
        s = pat_system.match(line)
        if s:
            date, time_str, content = s.groups()
            date, time_str = _normalizar_data_hora(date, time_str)
            return date, time_str, "SISTEMA", content
    return None


def parse_chat(chat_path: Path | str) -> List[Dict[str, str]]:
    """
    Parses an exported WhatsApp .txt file into an ordered list of message dicts
    with keys: 'date', 'time', 'sender', 'content'.
    """
    messages: List[Dict[str, str]] = []
    current_msg: Optional[Dict[str, str]] = None

    with open(chat_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = _clean_whatsapp_line(raw_line)
            if not line:
                continue

            matched = _match_line(line)
            if matched:
                if current_msg:
                    messages.append(current_msg)
                date, time_str, sender, content = matched
                current_msg = {
                    "date": date,
                    "time": time_str,
                    "sender": sender,
                    "content": content,
                }
            elif current_msg:
                current_msg["content"] += "\n" + line

    if current_msg:
        messages.append(current_msg)

    return messages


def extrair_nome_anexo(content: str) -> Optional[str]:
    """Returns the attached filename referenced inside a WhatsApp message, or None."""
    m = _RE_ATTACH.search(content)
    if not m:
        return None
    return (m.group(1) or m.group(2) or m.group(3) or "").strip()


def encontrar_chat_txt(pasta_path: Path) -> Optional[Path]:
    """
    Finds the exported WhatsApp .txt file inside pasta_path, prioritizing '_chat.txt'
    and ignoring hidden files and cache_transcricoes/.
    """
    if not pasta_path.is_dir():
        return None

    candidato_br = pasta_path / "_chat.txt"
    if candidato_br.is_file():
        return candidato_br

    txt_candidates = sorted(
        p
        for p in pasta_path.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".txt"
        and not p.name.startswith(".")
    )
    for p in txt_candidates:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                for _ in range(25):
                    line = f.readline()
                    if not line:
                        break
                    cleaned = _clean_whatsapp_line(line)
                    if cleaned and _match_line(cleaned):
                        return p
        except OSError:
            continue

    return txt_candidates[0] if txt_candidates else None


def resolver_raiz_chat(pasta: Path) -> Optional[Tuple[Path, Path]]:
    """
    Resolves (chat_dir, chat_txt_path) either directly in pasta or inside a
    single nested subfolder (common when extracting client-provided .zip files).
    """
    direct_txt = encontrar_chat_txt(pasta)
    if direct_txt is not None:
        return pasta, direct_txt

    subdirs = [
        d
        for d in sorted(pasta.iterdir())
        if d.is_dir() and d.name not in {"cache_transcricoes", "__MACOSX"} and not d.name.startswith(".")
    ]
    for sub in subdirs:
        sub_txt = encontrar_chat_txt(sub)
        if sub_txt is not None:
            return sub, sub_txt

    return None


def is_whatsapp_zip(zip_path: Path) -> bool:
    """
    Inspects a .zip archive without extracting it to determine whether it contains
    an exported WhatsApp chat (.txt matching WhatsApp message patterns or _chat.txt).
    """
    if not zip_path.is_file() or zip_path.suffix.lower() != ".zip":
        return False

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm_name = info.filename.replace("\\", "/")
                parts = [p for p in norm_name.split("/") if p]
                if not parts or parts[0] == "__MACOSX" or len(parts) > 3:
                    continue
                filename = parts[-1]
                if filename.startswith(".") or not filename.lower().endswith(".txt"):
                    continue
                if filename.lower() == "_chat.txt":
                    return True
                try:
                    with zf.open(info, "r") as member:
                        sample = member.read(8192).decode("utf-8", errors="replace")
                    for raw_line in sample.splitlines()[:30]:
                        cleaned = _clean_whatsapp_line(raw_line)
                        if cleaned and _match_line(cleaned):
                            return True
                except Exception:
                    continue
    except (zipfile.BadZipFile, OSError):
        return False

    return False


def extract_zip_safely(zip_path: Path, dest_dir: Path) -> Path:
    """
    Extracts a .zip archive into dest_dir while rejecting path-traversal (Zip Slip) entries.
    """
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_name = info.filename
            member_path = Path(member_name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Entrada insegura detectada no arquivo ZIP: {member_name}")
            target_path = (dest_root / member_path).resolve()
            if not target_path.is_relative_to(dest_root):
                raise ValueError(f"Tentativa de path traversal no ZIP: {member_name}")

        zf.extractall(dest_root)

    return dest_root
