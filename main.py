#!/usr/bin/env python3
"""
main.py — Standalone CLI Entrypoint for Estagiaúdio.
Performs 100% offline batch or single-file transcription, speaker diarization,
minutagem formatting, and document exporting (.docx, .pdf, .txt, .json).
"""

import argparse
import sys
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

from estagiaudio.constants import SUPPORTED_MEDIA_EXTS
from estagiaudio.export.dispatcher import expand_export_formats
from estagiaudio.pipeline import process_and_export_file
from estagiaudio.whatsapp.parser import is_whatsapp_zip
from estagiaudio.whatsapp.pipeline import process_whatsapp_input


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
    return process_and_export_file(
        file_path=file_path,
        model_size=model_size,
        speakers=speakers,
        language=language,
        output_dir=output_dir,
        formats=formats,
        device=device,
        verbose=verbose,
    )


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
    target_formats = expand_export_formats([args.format])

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
