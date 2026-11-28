"""
estagiaudio.whatsapp.pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Orchestrates WhatsApp Ata generation from .zip archives or extracted folders:
ZIP extraction / chat discovery -> chat parsing -> audio transcription (cached) ->
DOCX export (Estagiaúdio visual standard) -> optional verification report.
"""

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from estagiaudio.whatsapp.docx_ata_exporter import export_ata_docx
from estagiaudio.whatsapp.pdf_ata_exporter import export_ata_pdf
from estagiaudio.whatsapp.parser import (
    AUDIO_EXT,
    encontrar_chat_txt,
    extract_zip_safely,
    extrair_nome_anexo,
    is_whatsapp_zip,
    parse_chat,
    resolver_raiz_chat,
)
from estagiaudio.whatsapp.transcriber import WhatsAppAudioTranscriber
from estagiaudio.whatsapp.verifier import verificar_pasta_ata


def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_ata_name(raw_name: str) -> str:
    """Normalizes a folder or .zip stem into a clean client/conversation label."""
    name = Path(raw_name).stem if raw_name.lower().endswith(".zip") else raw_name
    for prefix in ("WhatsApp Chat - ", "Conversa do WhatsApp com "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.strip() or "Conversa_WhatsApp"


def _save_with_fallback(
    export_fn,
    messages,
    transcriptions_map,
    metadata,
    target_path: Path,
    verbose: bool = False,
) -> Path:
    try:
        return export_fn(messages, transcriptions_map, metadata, target_path)
    except (PermissionError, OSError):
        fallback_path = target_path.with_name(f"{target_path.stem} (novo){target_path.suffix}")
        res = export_fn(messages, transcriptions_map, metadata, fallback_path)
        if verbose:
            print(f"   [AVISO] '{target_path.name}' estava em uso. Salvo como: {fallback_path.name}")
        return res


def _process_resolved_chat(
    chat_dir: Path,
    chat_txt: Path,
    cache_dir: Path,
    source_name: str,
    clean_name: str,
    output_dir: Path,
    source_sha256: str,
    engine: str,
    model_size: str,
    language: str,
    device: str,
    verify: bool,
    verify_percent: int,
    api_key: Optional[str],
    verbose: bool,
    formats: Optional[List[str]] = None,
) -> List[Path]:
    if verbose:
        print(f"\n[WhatsApp] Lendo histórico: {chat_txt.name} ({source_name})")

    messages = parse_chat(chat_txt)
    if verbose:
        print(f"[WhatsApp] {len(messages)} mensagens encontradas.")

    # Collect unique referenced audio files present on disk
    audio_paths: List[Path] = []
    seen_names = set()
    for msg in messages:
        anexo = extrair_nome_anexo(msg.get("content", ""))
        if anexo and Path(anexo).suffix.lower() in AUDIO_EXT:
            if anexo not in seen_names:
                seen_names.add(anexo)
                audio_candidate = chat_dir / anexo
                if audio_candidate.is_file():
                    audio_paths.append(audio_candidate)
                elif verbose:
                    print(f"   [AVISO] Áudio referenciado não encontrado: {anexo}")

    transcriptions_map = {}
    if audio_paths:
        if verbose:
            print(f"[WhatsApp] Transcrevendo {len(audio_paths)} áudio(s) com motor '{engine}'...")
        transcriber = WhatsAppAudioTranscriber(
            engine=engine,
            model_size=model_size,
            language=language,
            device=device,
            api_key=api_key,
            verbose=verbose,
        )
        transcriptions_map = transcriber.transcribe_batch(audio_paths, cache_dir=cache_dir)
    elif verbose:
        print("[WhatsApp] Nenhum áudio encontrado para transcrever.")

    engine_label = (
        "Gemini API (models/gemini-flash-latest)"
        if engine == "gemini"
        else f"faster-whisper ({model_size}, Offline)"
    )
    metadata = {
        "source_name": source_name,
        "audio_count": len(transcriptions_map),
        "engine_label": engine_label,
        "source_sha256": source_sha256,
    }

    target_formats = [f.lower() for f in (formats or ["docx", "pdf"])]
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    if "docx" in target_formats:
        out_docx = output_dir / f"ATA_{clean_name}.docx"
        saved_paths.append(
            _save_with_fallback(export_ata_docx, messages, transcriptions_map, metadata, out_docx, verbose=verbose)
        )

    if "pdf" in target_formats:
        out_pdf = output_dir / f"ATA_{clean_name}.pdf"
        saved_paths.append(
            _save_with_fallback(export_ata_pdf, messages, transcriptions_map, metadata, out_pdf, verbose=verbose)
        )

    nomes = ", ".join(p.name for p in saved_paths)
    print(f"[OK] Ata de WhatsApp gerada: {nomes} ({len(messages)} mensagens, {len(transcriptions_map)} áudios)")

    if verify:
        verificar_pasta_ata(
            pasta_conversa=chat_dir,
            output_dir=output_dir,
            porcentagem=verify_percent,
            api_key=api_key,
            pasta_nome=clean_name,
            cache_dir=cache_dir,
            verbose=verbose,
        )

    return saved_paths


def process_whatsapp_input(
    input_path: Path,
    output_dir: Path,
    engine: str = "whisper",
    model_size: str = "base",
    language: str = "pt",
    device: str = "cpu",
    verify: bool = False,
    verify_percent: int = 25,
    api_key: Optional[str] = None,
    verbose: bool = False,
    formats: Optional[List[str]] = None,
) -> List[Path]:
    """
    Processes a WhatsApp .zip archive, a single conversation folder, or a parent
    directory containing multiple conversation folders / .zip archives.
    Returns list of generated output Paths (.docx / .pdf).
    """
    generated: List[Path] = []
    target = Path(input_path)
    target_formats = formats or ["docx", "pdf"]

    if not target.exists():
        print(f"[ERRO] Caminho não encontrado: {target}", file=sys.stderr)
        return generated

    if target.is_file():
        if target.suffix.lower() != ".zip":
            print(f"[ERRO] Arquivo '{target.name}' não é um .zip de WhatsApp.", file=sys.stderr)
            return generated

        clean_name = clean_ata_name(target.name)
        sha256 = compute_sha256(target)
        cache_dir = output_dir / ".whatsapp_cache" / clean_name
        temp_dir = Path(tempfile.mkdtemp(prefix="estagiaudio_wa_zip_"))

        try:
            extract_zip_safely(target, temp_dir)
            resolved = resolver_raiz_chat(temp_dir)
            if not resolved:
                print(f"[ERRO] Nenhum arquivo de conversa (.txt) encontrado dentro de '{target.name}'.", file=sys.stderr)
                return generated

            chat_dir, chat_txt = resolved
            generated.extend(
                _process_resolved_chat(
                    chat_dir=chat_dir,
                    chat_txt=chat_txt,
                    cache_dir=cache_dir,
                    source_name=target.name,
                    clean_name=clean_name,
                    output_dir=output_dir,
                    source_sha256=sha256,
                    engine=engine,
                    model_size=model_size,
                    language=language,
                    device=device,
                    verify=verify,
                    verify_percent=verify_percent,
                    api_key=api_key,
                    verbose=verbose,
                    formats=target_formats,
                )
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        return generated

    # Directory mode: check if directory itself contains a chat .txt
    direct_txt = encontrar_chat_txt(target)
    if direct_txt is not None:
        clean_name = clean_ata_name(target.name)
        generated.extend(
            _process_resolved_chat(
                chat_dir=target,
                chat_txt=direct_txt,
                cache_dir=target / "cache_transcricoes",
                source_name=target.name,
                clean_name=clean_name,
                output_dir=output_dir,
                source_sha256=compute_sha256(direct_txt),
                engine=engine,
                model_size=model_size,
                language=language,
                device=device,
                verify=verify,
                verify_percent=verify_percent,
                api_key=api_key,
                verbose=verbose,
                formats=target_formats,
            )
        )
        return generated

    # Batch directory mode: scan child folders and .zip files
    children = sorted(target.iterdir())
    for child in children:
        if child.is_file() and child.suffix.lower() == ".zip" and is_whatsapp_zip(child):
            generated.extend(
                process_whatsapp_input(
                    input_path=child,
                    output_dir=output_dir,
                    engine=engine,
                    model_size=model_size,
                    language=language,
                    device=device,
                    verify=verify,
                    verify_percent=verify_percent,
                    api_key=api_key,
                    verbose=verbose,
                    formats=target_formats,
                )
            )
        elif child.is_dir() and child.name not in {"00_RESULTADOS_ATAS", "cache_transcricoes", ".whatsapp_cache"}:
            sub_resolved = resolver_raiz_chat(child)
            if sub_resolved:
                chat_dir, chat_txt = sub_resolved
                clean_name = clean_ata_name(child.name)
                generated.extend(
                    _process_resolved_chat(
                        chat_dir=chat_dir,
                        chat_txt=chat_txt,
                        cache_dir=chat_dir / "cache_transcricoes",
                        source_name=child.name,
                        clean_name=clean_name,
                        output_dir=output_dir,
                        source_sha256=compute_sha256(chat_txt),
                        engine=engine,
                        model_size=model_size,
                        language=language,
                        device=device,
                        verify=verify,
                        verify_percent=verify_percent,
                        api_key=api_key,
                        verbose=verbose,
                        formats=target_formats,
                    )
                )

    return generated
