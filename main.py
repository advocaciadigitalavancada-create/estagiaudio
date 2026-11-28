#!/usr/bin/env python3
"""
main.py — Standalone CLI Entrypoint for Estagiaúdio.
Performs 100% offline batch or single-file transcription, speaker diarization,
minutagem formatting, and document exporting (.docx, .pdf, .txt, .json).
"""

import argparse
import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estagiaudio.alignment.aligner import build_transcription_result
from estagiaudio.audio.converter import convert_to_wav, ingest_media
from estagiaudio.audio.probe import probe_media
from estagiaudio.diarization.cluster import OfflineDiarizer
from estagiaudio.export.docx_exporter import export_docx
from estagiaudio.export.json_exporter import export_json
from estagiaudio.export.pdf_exporter import export_pdf
from estagiaudio.export.txt_exporter import export_txt
from estagiaudio.models import TranscriptionMetadata, TranscriptionResult
from estagiaudio.transcription.engine import FasterWhisperTranscriber
from estagiaudio.transcription.timestamp import extract_all_word_timestamps
from estagiaudio.whatsapp.parser import is_whatsapp_zip
from estagiaudio.whatsapp.pipeline import process_whatsapp_input

SUPPORTED_MEDIA_EXTS = {".opus", ".ogg", ".mp3", ".wav", ".m4a", ".aac", ".mp4", ".mkv", ".webm"}


def create_cli_parser() -> argparse.ArgumentParser:
    """Configures CLI argument parser with all required options."""
    parser = argparse.ArgumentParser(
        prog="estagiaudio",
        description="Estagiaúdio — Transcrição, Diarização de Locutores e Minutagem 100% Offline",
    )

    parser.add_argument(
        "positional_input",
        nargs="?",
        default=None,
        help="Caminho para arquivo de mídia ou diretório de arquivos (posicional opcional).",
    )
    parser.add_argument(
        "-i", "--input",
        default=None,
        help="Caminho para arquivo de mídia ou diretório de arquivos.",
    )
    parser.add_argument(
        "-m", "--model",
        default="base",
        choices=["tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v1", "large-v2", "large-v3", "large"],
        help="Tamanho do modelo Whisper (padrão: base).",
    )
    parser.add_argument(
        "-s", "--speakers",
        type=int,
        default=None,
        help="Número fixo de locutores (omita ou 0 para detecção automática).",
    )
    parser.add_argument(
        "-l", "--language",
        default="pt",
        help="Código do idioma falado (padrão: pt, use 'auto' para detecção).",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="./output",
        help="Diretório de destino para exportação de documentos (padrão: ./output).",
    )
    parser.add_argument(
        "-f", "--format",
        default="all",
        choices=["all", "docx", "pdf", "txt", "json"],
        help="Formatos de exportação desejados (padrão: all).",
    )
    parser.add_argument(
        "-d", "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Dispositivo de computação para inferência STT (padrão: cpu).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Ativar saída detalhada no console.",
    )
    parser.add_argument(
        "--whatsapp",
        action="store_true",
        help="Processa pasta ou arquivo .zip exportado do WhatsApp gerando Ata DOCX.",
    )
    parser.add_argument(
        "--engine",
        default="whisper",
        choices=["whisper", "gemini"],
        help="Motor de transcrição para áudios no modo WhatsApp (padrão: whisper).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Executa auditoria de literalidade nos áudios da Ata (requer GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--verify-percent",
        type=int,
        default=25,
        help="Percentual de áudios de maior risco para auditoria (padrão: 25).",
    )

    orig_parse_args = parser.parse_args
    def parse_args_validated(args=None, namespace=None):
        res = orig_parse_args(args=args, namespace=namespace)
        if not (res.input or res.positional_input):
            parser.error("É necessário especificar um arquivo ou diretório de entrada.")
        return res
    parser.parse_args = parse_args_validated

    return parser


def process_file(
    file_path: Path,
    model_size: str,
    speakers: Optional[int],
    language: str,
    output_dir: Path,
    formats: List[str],
    device: str,
    verbose: bool,
) -> bool:
    """
    Processes a single audio or video media file through the full Estagiaúdio pipeline.
    """
    if verbose:
        print(f"\n[1/5] Ingestão & Conversão de Áudio: {file_path.name}")

    job_id = str(uuid.uuid4())
    temp_dir = Path(tempfile.gettempdir()) / "estagiaudio_cli" / job_id
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Ingestion
        try:
            ingestion = ingest_media(file_path, output_dir=temp_dir, job_id=job_id)
            wav_path = Path(ingestion.wav_path)
            meta_probe = ingestion.metadata
            formatted_dur = ingestion.formatted_duration
        except Exception:
            wav_path = temp_dir / f"{file_path.stem}_norm.wav"
            convert_to_wav(file_path, wav_path)
            meta_probe = probe_media(file_path)
            dur_secs = meta_probe.duration_seconds
            formatted_dur = f"{int(dur_secs//3600):02d}:{int((dur_secs%3600)//60):02d}:{int(dur_secs%60):02d}"

        if verbose:
            print(f"[2/5] Transcrição Whisper ({model_size}) no dispositivo {device}...")

        # STT
        transcriber = FasterWhisperTranscriber(model_size=model_size, device=device)
        lang_arg = None if language in ["auto", None] else language
        words, raw_text, stt_meta = transcriber.transcribe(wav_path, language=lang_arg, word_timestamps=True)

        if verbose:
            spk_mode = f"fixo ({speakers})" if speakers and speakers > 0 else "automático"
            print(f"[3/5] Diarização offline de locutores (modo {spk_mode})...")

        # Diarization
        diarizer = OfflineDiarizer()
        spk_count = speakers if (speakers and speakers > 0) else None
        diar_segments = diarizer.diarize(wav_path, num_speakers=spk_count)

        if verbose:
            print("[4/5] Alinhamento temporal e formatação de minutagem...")

        # Alignment
        transcription_meta = TranscriptionMetadata(
            filename=file_path.name,
            duration_seconds=meta_probe.duration_seconds,
            formatted_duration=formatted_dur,
            language=getattr(stt_meta, "language", language) or language,
            model_size=model_size,
            speakers_detected=len(set(s.speaker for s in diar_segments)) if diar_segments else 1,
            transcribed_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            source_sha256=getattr(ingestion, "source_sha256", "") if 'ingestion' in locals() else "",
            file_size_bytes=meta_probe.file_size_bytes if hasattr(meta_probe, "file_size_bytes") else file_path.stat().st_size,
            word_count=len(words),
        )

        result = build_transcription_result(
            job_id=job_id,
            metadata=transcription_meta,
            words=words,
            speaker_segments=diar_segments,
            raw_text=raw_text,
        )

        if verbose:
            print(f"[5/5] Exportação de documentos para: {output_dir}")

        # Exports
        output_dir.mkdir(parents=True, exist_ok=True)
        base_name = file_path.stem

        expanded_formats: List[str] = []
        for fmt in formats:
            if fmt == "all":
                for sub_fmt in ("docx", "pdf", "txt", "json"):
                    if sub_fmt not in expanded_formats:
                        expanded_formats.append(sub_fmt)
            elif fmt not in expanded_formats:
                expanded_formats.append(fmt)

        for fmt in expanded_formats:
            out_file = output_dir / f"{base_name}.{fmt}"
            try:
                if fmt == "docx":
                    export_docx(result, out_file)
                elif fmt == "pdf":
                    export_pdf(result, out_file)
                elif fmt == "txt":
                    export_txt(result, out_file)
                elif fmt == "json":
                    export_json(result, out_file)
                if verbose:
                    print(f"  [OK] Gerado: {out_file.name}")
            except (PermissionError, OSError) as e:
                # Se o arquivo estiver aberto no Acrobat/Word ou travado pelo OneDrive, salva com sufixo
                fallback_file = output_dir / f"{base_name} (novo).{fmt}"
                try:
                    if fmt == "docx":
                        export_docx(result, fallback_file)
                    elif fmt == "pdf":
                        export_pdf(result, fallback_file)
                    elif fmt == "txt":
                        export_txt(result, fallback_file)
                    elif fmt == "json":
                        export_json(result, fallback_file)
                    if verbose:
                        print(f"  [AVISO] '{out_file.name}' estava aberto em outro aplicativo. Salvo como: {fallback_file.name}")
                except Exception as inner_e:
                    print(f"  [AVISO] Falha ao gravar '{out_file.name}' (arquivo em uso): {inner_e}", file=sys.stderr)

        print(f"\n[OK] Concluido com sucesso: {file_path.name} -> {len(result.dialogue)} blocos de fala, {len(result.speakers)} locutores.")
        return True

    except Exception as exc:
        print(f"\n[ERRO] Falha ao processar '{file_path.name}': {exc}", file=sys.stderr)
        return False
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def main(args_list: Optional[List[str]] = None) -> int:
    """Main CLI execution handler."""
    parser = create_cli_parser()
    try:
        args = parser.parse_args(args_list)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    raw_inputs = []
    if args.input:
        raw_inputs.extend(args.input if isinstance(args.input, list) else [args.input])
    if args.positional_input:
        raw_inputs.extend(args.positional_input if isinstance(args.positional_input, list) else [args.positional_input])

    if not raw_inputs:
        print("[ERRO] É necessário especificar um ou mais arquivos ou diretórios de entrada com -i/--input ou argumentos posicionais.", file=sys.stderr)
        return 1

    # Resolve target files and WhatsApp archives/folders
    files_to_process: List[Path] = []
    whatsapp_inputs: List[Path] = []
    for item in raw_inputs:
        input_path = Path(item)
        if not input_path.exists():
            print(f"[AVISO] O caminho '{item}' não existe. Ignorando.", file=sys.stderr)
            continue
        if args.whatsapp or (input_path.is_file() and input_path.suffix.lower() == ".zip" and is_whatsapp_zip(input_path)):
            if input_path not in whatsapp_inputs:
                whatsapp_inputs.append(input_path)
            continue
        if input_path.is_file():
            if input_path.suffix.lower() not in SUPPORTED_MEDIA_EXTS:
                print(f"[AVISO] Formato '{input_path.suffix}' não suportado para '{input_path.name}'.", file=sys.stderr)
                continue
            if input_path not in files_to_process:
                files_to_process.append(input_path)
        elif input_path.is_dir():
            scanning_concluidos = input_path.name.lower() == "concluidos"
            for child in sorted(input_path.rglob("*")):
                if not scanning_concluidos and "concluidos" in [p.lower() for p in child.parts]:
                    continue
                if child.is_file() and child.suffix.lower() in SUPPORTED_MEDIA_EXTS:
                    if child not in files_to_process:
                        files_to_process.append(child)

    if not files_to_process and not whatsapp_inputs:
        print("[ERRO] Nenhum arquivo de mídia compatível encontrado para transcrição.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    whatsapp_docs: List[Path] = []
    whatsapp_failed = False

    if whatsapp_inputs:
        if args.format == "docx":
            whatsapp_formats = ["docx"]
        elif args.format == "pdf":
            whatsapp_formats = ["pdf"]
        else:
            whatsapp_formats = ["docx", "pdf"]

        print("=" * 70)
        print(" ESTAGIAUDIO - Geracao de Ata de WhatsApp")
        print(f" Entradas WhatsApp: {len(whatsapp_inputs)} | Motor: {args.engine} | Modelo: {args.model}")
        print(f" Formatos: {', '.join(whatsapp_formats)} -> {output_dir.resolve()}")
        print("=" * 70)

        for w_input in whatsapp_inputs:
            docs = process_whatsapp_input(
                input_path=w_input,
                output_dir=output_dir,
                engine=args.engine,
                model_size=args.model,
                language=args.language,
                device=args.device,
                verify=args.verify,
                verify_percent=args.verify_percent,
                verbose=args.verbose,
                formats=whatsapp_formats,
            )
            if not docs:
                whatsapp_failed = True
            whatsapp_docs.extend(docs)

    if not files_to_process:
        if whatsapp_docs and not whatsapp_failed:
            print(f"\n[SUCESSO] {len(whatsapp_docs)} Ata(s) de WhatsApp gerada(s) com sucesso!")
            return 0
        print("[ERRO] Nenhuma Ata de WhatsApp pôde ser gerada.", file=sys.stderr)
        return 1

    # Resolve export formats
    if args.format == "all":
        target_formats = ["docx", "pdf", "txt", "json"]
    else:
        target_formats = [args.format]

    print("=" * 70)
    print(" ESTAGIAUDIO - Transcricao & Minutagem Offline")
    print(f" Arquivos a processar: {len(files_to_process)}")
    print(f" Modelo Whisper: {args.model} | Idioma: {args.language} | Dispositivo: {args.device}")
    print(f" Formatos de saida: {', '.join(target_formats)} -> {output_dir.resolve()}")
    print("=" * 70)

    success_count = 0
    for f in files_to_process:
        ok = process_file(
            file_path=f,
            model_size=args.model,
            speakers=args.speakers,
            language=args.language,
            output_dir=output_dir,
            formats=target_formats,
            device=args.device,
            verbose=args.verbose,
        )
        if ok:
            success_count += 1

    if success_count == len(files_to_process) and not whatsapp_failed:
        print(f"\n[SUCESSO] Todos os {success_count} arquivos foram processados com sucesso!")
        return 0
    else:
        print(f"\n[AVISO] Processamento concluido com falhas: {success_count}/{len(files_to_process)} concluidos.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
