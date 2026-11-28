"""
estagiaudio.whatsapp.transcriber
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Audio transcription with persistent per-file cache for WhatsApp conversations.
Defaults to 100% offline Faster-Whisper; optionally supports Gemini API.
Also includes cache recovery from previously generated .docx atas.
"""

import concurrent.futures
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from estagiaudio.audio.converter import convert_to_wav
from estagiaudio.transcription.engine import FasterWhisperTranscriber


class WhatsAppAudioTranscriber:
    """
    Transcribes WhatsApp audio attachments using either offline Faster-Whisper
    (default) or Gemini API, caching results in cache_dir/<audio_filename>.txt.
    """

    def __init__(
        self,
        engine: str = "whisper",
        model_size: str = "base",
        language: str = "pt",
        device: str = "cpu",
        api_key: Optional[str] = None,
        verbose: bool = False,
    ):
        if engine not in {"whisper", "gemini"}:
            raise ValueError(f"Motor de transcrição inválido: '{engine}'. Use 'whisper' ou 'gemini'.")

        self.engine = engine
        self.model_size = model_size
        self.language = language
        self.device = device
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.verbose = verbose
        self._whisper_transcriber: Optional[FasterWhisperTranscriber] = None
        self._gemini_client = None

    def _get_whisper(self) -> FasterWhisperTranscriber:
        if self._whisper_transcriber is None:
            self._whisper_transcriber = FasterWhisperTranscriber(
                model_size=self.model_size,
                device=self.device,
            )
        return self._whisper_transcriber

    def _get_gemini_client(self):
        if self._gemini_client is None:
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY não configurada. Defina a variável de ambiente GEMINI_API_KEY "
                    "ou use o motor offline padrão (--engine whisper)."
                )
            from google import genai
            self._gemini_client = genai.Client(api_key=self.api_key)
        return self._gemini_client

    def _transcribe_whisper(self, audio_path: Path) -> str:
        transcriber = self._get_whisper()
        lang_arg = None if self.language in {"auto", "", None} else self.language
        with tempfile.TemporaryDirectory(prefix="estagiaudio_wa_") as tmp_dir:
            wav_path = Path(tmp_dir) / f"{audio_path.stem}.wav"
            convert_to_wav(audio_path, wav_path)
            _, raw_text, _ = transcriber.transcribe(
                wav_path,
                language=lang_arg,
                word_timestamps=True,
            )
        return raw_text.strip() or "[Áudio sem fala detectada]"

    def _transcribe_gemini(self, audio_path: Path) -> str:
        from google.genai import types

        client = self._get_gemini_client()
        uploaded = None
        try:
            uploaded = client.files.upload(file=str(audio_path))
            response = client.models.generate_content(
                model="models/gemini-flash-latest",
                contents=[
                    types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type),
                    "Aja como um perito judicial. Transcreva o áudio de forma 100% literal, "
                    "mantendo erros gramaticais, gaguejadas, vícios de linguagem e pausas. "
                    "Não faça nenhum comentário extra, apenas retorne a transcrição exata.",
                ],
            )
            return (response.text or "").strip()
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def transcribe_file(self, audio_path: Path, cache_dir: Path) -> str:
        """
        Transcribes a single audio file, reusing cache_dir/<filename>.txt when valid.
        """
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{audio_path.name}.txt"

        if cache_path.is_file():
            cached_text = cache_path.read_text(encoding="utf-8", errors="replace").strip()
            if cached_text and not cached_text.startswith("[Falha"):
                if self.verbose:
                    print(f"   [+] Cache: {audio_path.name}")
                return cached_text

        if self.verbose:
            print(f"   [*] Transcrevendo ({self.engine}): {audio_path.name}...")

        try:
            if self.engine == "gemini":
                text = self._transcribe_gemini(audio_path)
            else:
                text = self._transcribe_whisper(audio_path)

            cache_path.write_text(text, encoding="utf-8")
            if self.verbose:
                preview = text.replace("\n", " ")[:75] + ("..." if len(text) > 75 else "")
                print(f"   [OK] {audio_path.name} -> \"{preview}\"")
            return text
        except Exception as exc:
            err_msg = str(exc).replace("\n", " ")
            if self.verbose:
                print(f"   [!] Falha ao transcrever {audio_path.name}: {err_msg}")
            return f"[Falha na transcrição. Erro: {err_msg}]"

    def transcribe_batch(
        self,
        audio_paths: Iterable[Path],
        cache_dir: Path,
        max_workers: int = 10,
    ) -> Dict[str, str]:
        """
        Transcribes a collection of unique audio files and returns {filename: transcript}.
        Uses parallel workers for Gemini and sequential execution with model reuse for Whisper.
        """
        unique_paths: List[Path] = []
        seen = set()
        for p in audio_paths:
            if p.name not in seen and p.is_file():
                seen.add(p.name)
                unique_paths.append(p)

        results: Dict[str, str] = {}
        if not unique_paths:
            return results

        if self.engine == "gemini":
            # Ensure API key validation fails eagerly before spawning threads
            self._get_gemini_client()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(self.transcribe_file, p, cache_dir): p.name
                    for p in unique_paths
                }
                for future, fname in future_map.items():
                    results[fname] = future.result()
        else:
            for p in unique_paths:
                results[p.name] = self.transcribe_file(p, cache_dir)

        return results


def extrair_cache_de_docx(docx_path: Path | str, cache_dir: Path | str) -> int:
    """
    Extracts audio transcriptions from a previously generated .docx ata back into
    cache_dir/<audio_name>.txt. Supports both legacy gerar_ata.py format and the
    current Estagiaúdio DOCX format.
    """
    from docx import Document

    docx_file = Path(docx_path)
    target_cache = Path(cache_dir)
    target_cache.mkdir(parents=True, exist_ok=True)

    doc = Document(str(docx_file))
    paragraphs = [p.text for p in doc.paragraphs]
    extracted = 0

    for idx, text in enumerate(paragraphs):
        # Legacy format: "Áudio: PTT-....opus\n...\nConteúdo Transcrito:\n\"...\""
        m_legacy = re.match(r"[AÁaá]udio:\s*([^\n]+)", text)
        if m_legacy:
            audio_name = m_legacy.group(1).strip()
            m_content = re.search(r"Conte[uú]do Transcrito:\s*\n?\"(.+)", text, re.DOTALL)
            if m_content:
                transcript = m_content.group(1).rstrip('"').strip()
                if transcript:
                    (target_cache / f"{audio_name}.txt").write_text(transcript, encoding="utf-8")
                    extracted += 1
                    continue

        # Estagiaúdio DOCX format: "[DD/MM/YYYY HH:MM:SS] Remetente [ÁUDIO: file.opus]"
        # followed by content paragraph '"transcript"'
        m_modern = re.search(r"\[ÁUDIO:\s*([^\]]+)\]", text)
        if m_modern and idx + 1 < len(paragraphs):
            audio_name = m_modern.group(1).strip()
            next_text = paragraphs[idx + 1].strip()
            if next_text.startswith('"') and next_text.endswith('"') and len(next_text) >= 2:
                transcript = next_text[1:-1].strip()
            else:
                transcript = next_text
            if transcript and not transcript.startswith("[Arquivo de áudio"):
                (target_cache / f"{audio_name}.txt").write_text(transcript, encoding="utf-8")
                extracted += 1

    return extracted
