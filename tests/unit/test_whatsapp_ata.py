"""
tests.unit.test_whatsapp_ata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration tests for estagiaudio.whatsapp (parser, ZIP safety,
DOCX ata exporter, cache recovery, verifier, pipeline, and CLI integration).
"""

import zipfile
from pathlib import Path
from unittest.mock import patch

import docx
import pytest

from estagiaudio.whatsapp import (
    WhatsAppAudioTranscriber,
    calcular_risco,
    clean_ata_name,
    export_ata_docx,
    export_ata_pdf,
    extract_zip_safely,
    extrair_cache_de_docx,
    extrair_nome_anexo,
    gerar_relatorio,
    is_whatsapp_zip,
    parse_chat,
    process_whatsapp_input,
)
from main import main


class TestWhatsAppParser:
    """Tests for multi-format WhatsApp .txt parsing and attachment extraction."""

    def test_parse_three_formats_multiline_and_invisible_marks(self, tmp_path: Path):
        chat_file = tmp_path / "_chat.txt"
        chat_file.write_text(
            "\ufeff\u200e[5/3/2026, 09:05:12] As mensagens e chamadas são protegidas.\n"
            "\u200e[05/03/2026, 09:06:00] João Silva: Bom dia!\n"
            "Tudo certo para hoje?\n"
            "5/3/26, 9:07 - Maria Souza: \u200e<anexado: PTT-20260305-WA0001.opus>\n"
            "05/03/2026 09:10 - Carlos: Segue comprovante\n"
            "05/03/2026 09:11 - Carlos: doc_teste.pdf (arquivo anexado)\n",
            encoding="utf-8",
        )

        msgs = parse_chat(chat_file)
        assert len(msgs) == 5
        assert msgs[0]["sender"] == "SISTEMA"
        assert msgs[0]["date"] == "05/03/2026"
        assert msgs[0]["time"] == "09:05:12"

        assert msgs[1]["sender"] == "João Silva"
        assert msgs[1]["content"] == "Bom dia!\nTudo certo para hoje?"

        assert msgs[2]["sender"] == "Maria Souza"
        assert msgs[2]["time"] == "09:07:00"
        assert extrair_nome_anexo(msgs[2]["content"]) == "PTT-20260305-WA0001.opus"

        assert msgs[4]["sender"] == "Carlos"
        assert extrair_nome_anexo(msgs[4]["content"]) == "doc_teste.pdf"

    def test_extrair_nome_anexo_formats(self):
        assert extrair_nome_anexo("<anexado: AUDIO-123.opus>") == "AUDIO-123.opus"
        assert extrair_nome_anexo("PTT-2026-WA0002.m4a (arquivo anexado)") == "PTT-2026-WA0002.m4a"
        assert extrair_nome_anexo("AUD-2026-WA0003.ogg (archivo adjunto)") == "AUD-2026-WA0003.ogg"
        assert extrair_nome_anexo("<Mídia oculta>") is None
        assert extrair_nome_anexo("Mensagem normal de texto") is None


class TestWhatsAppZipHandling:
    """Tests for WhatsApp ZIP detection and Zip Slip protection."""

    def test_is_whatsapp_zip_detection(self, tmp_path: Path):
        wa_zip = tmp_path / "WhatsApp Chat - Cliente.zip"
        with zipfile.ZipFile(wa_zip, "w") as zf:
            zf.writestr("WhatsApp Chat - Cliente/_chat.txt", "[01/02/2026, 10:00:00] Ana: Olá")
            zf.writestr("WhatsApp Chat - Cliente/audio.opus", b"OggS")

        non_wa_zip = tmp_path / "outros_arquivos.zip"
        with zipfile.ZipFile(non_wa_zip, "w") as zf:
            zf.writestr("notas.txt", "Apenas uma anotação comum sem padrão de WhatsApp.")

        assert is_whatsapp_zip(wa_zip) is True
        assert is_whatsapp_zip(non_wa_zip) is False
        assert clean_ata_name("WhatsApp Chat - Cliente.zip") == "Cliente"

    def test_extract_zip_safely_blocks_zip_slip(self, tmp_path: Path):
        evil_zip = tmp_path / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../fora.txt", "conteudo malicioso")

        with pytest.raises(ValueError, match="insegura|traversal"):
            extract_zip_safely(evil_zip, tmp_path / "dest")


class TestDocxAtaAndCache:
    """Tests for DOCX Ata generation matching docx_exporter visual standard and cache recovery."""

    def test_export_ata_docx_and_extract_cache(self, tmp_path: Path):
        messages = [
            {"date": "10/05/2026", "time": "14:00:00", "sender": "SISTEMA", "content": "Grupo criado"},
            {"date": "10/05/2026", "time": "14:01:00", "sender": "Cliente", "content": "Boa tarde, doutor."},
            {"date": "10/05/2026", "time": "14:02:00", "sender": "Cliente", "content": "PTT-01.opus (arquivo anexado)"},
            {"date": "10/05/2026", "time": "14:03:00", "sender": "Advogado", "content": "<anexado: foto.jpg>"},
        ]
        transcriptions = {"PTT-01.opus": "Combinado o valor de mil reais."}
        out_docx = tmp_path / "ATA_Teste.docx"

        saved = export_ata_docx(
            messages=messages,
            transcriptions_map=transcriptions,
            metadata={
                "source_name": "WhatsApp Chat - Cliente.zip",
                "audio_count": 1,
                "engine_label": "faster-whisper (base, Offline)",
                "source_sha256": "abc123def456",
            },
            output_path=out_docx,
        )

        assert saved.is_file()
        doc = docx.Document(str(saved))
        full_text = "\n".join(p.text for p in doc.paragraphs)

        assert "ESTAGIAÚDIO — ATA DE CONVERSA DE WHATSAPP" in full_text
        assert "1. Metadados da Conversa" in full_text
        assert "2. Resumo de Participantes" in full_text
        assert "3. Conversa Cronológica Intercalada" in full_text
        assert "4. Nota de Conformidade Legal" in full_text
        assert "Boa tarde, doutor." in full_text
        assert "[ÁUDIO: PTT-01.opus]" in full_text
        assert '"Combinado o valor de mil reais."' in full_text
        assert "[IMAGEM ANEXADA: foto.jpg]" in full_text
        assert len(doc.tables) == 2

        # Extract cache back from the generated DOCX
        recovered_dir = tmp_path / "recovered_cache"
        count = extrair_cache_de_docx(saved, recovered_dir)
        assert count == 1
        assert (recovered_dir / "PTT-01.opus.txt").read_text(encoding="utf-8") == "Combinado o valor de mil reais."

    def test_extract_cache_legacy_docx_format(self, tmp_path: Path):
        legacy_docx = tmp_path / "legacy.docx"
        doc = docx.Document()
        p = doc.add_paragraph()
        p.add_run("Áudio: PTT-2026-WA0009.opus\n")
        p.add_run("Data e Horário: 01/01/2026 às 10:00:00\n")
        p.add_run("Pessoa que fala: Fulano\n")
        p.add_run('Conteúdo Transcrito:\n"Texto do áudio legado."')
        doc.save(str(legacy_docx))

        cache_dir = tmp_path / "cache_legacy"
        count = extrair_cache_de_docx(legacy_docx, cache_dir)
        assert count == 1
        assert (cache_dir / "PTT-2026-WA0009.opus.txt").read_text(encoding="utf-8") == "Texto do áudio legado."

    def test_export_ata_pdf_special_chars_and_valid_header(self, tmp_path: Path):
        messages = [
            {"date": "10/05/2026", "time": "14:00:00", "sender": "SISTEMA", "content": "Criptografia ativada"},
            {"date": "10/05/2026", "time": "14:01:00", "sender": "Cliente & Sócios", "content": 'Valor < R$ 2.000 & "acordo"\nLinha 2'},
            {"date": "10/05/2026", "time": "14:02:00", "sender": "Advogado", "content": "PTT-01.opus (arquivo anexado)"},
        ]
        out_pdf = tmp_path / "ATA_Teste.pdf"

        saved = export_ata_pdf(
            messages=messages,
            transcriptions_map={"PTT-01.opus": "Recebido & conferido <ok>."},
            metadata={
                "source_name": "WhatsApp Chat - Teste.zip",
                "audio_count": 1,
                "engine_label": "faster-whisper (small, Offline)",
                "source_sha256": "deadbeef1234",
            },
            output_path=out_pdf,
        )

        assert saved.is_file()
        data = saved.read_bytes()
        assert data.startswith(b"%PDF-")
        assert len(data) > 1000


class TestVerifierAndCLI:
    """Tests for risk verifier and CLI integration with ZIP archives."""

    def test_calcular_risco_and_gerar_relatorio(self, tmp_path: Path):
        audio = tmp_path / "PTT-99.opus"
        audio.write_bytes(b"OggS" + b"\x00" * (50 * 1024))
        texto = "Paguei R$ 1500,00 para Carlos... [inaudível]"

        score, motivos = calcular_risco(audio, texto)
        assert score > 5.0
        assert any("valores/números" in m for m in motivos)

        amostra = [{"nome": "PTT-99.opus", "score": score, "motivos": motivos}]
        resultados = [
            {
                "audio": "PTT-99.opus",
                "veredito": "DIVERGENTE",
                "confianca": 92,
                "observacoes": "Valor diferente.",
                "divergencias": [
                    {
                        "trecho_transcrito": "1500,00",
                        "trecho_correto": "1800,00",
                        "tipo": "NUMERO_ERRADO",
                    }
                ],
            }
        ]
        md = gerar_relatorio("Teste", amostra, resultados, 25)
        assert "# Relatório de Verificação de Literalidade" in md
        assert "1800,00" in md

    @patch.object(WhatsAppAudioTranscriber, "transcribe_batch")
    def test_cli_processes_whatsapp_zip_automatically(self, mock_batch, tmp_path: Path):
        mock_batch.return_value = {"PTT-01.opus": "Olá, confirmo o acordo."}

        zip_path = tmp_path / "Conversa do WhatsApp com João Teste.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(
                "Conversa/_chat.txt",
                "[12/04/2026, 10:00:00] João Teste: Bom dia\n"
                "[12/04/2026, 10:01:00] João Teste: <anexado: PTT-01.opus>\n",
            )
            zf.writestr("Conversa/PTT-01.opus", b"OggS\x00\x00\x00")

        out_dir = tmp_path / "output"
        exit_code = main(["-i", str(zip_path), "-o", str(out_dir)])

        assert exit_code == 0
        expected_docx = out_dir / "ATA_João Teste.docx"
        expected_pdf = out_dir / "ATA_João Teste.pdf"
        assert expected_docx.is_file()
        assert expected_pdf.is_file()
        assert expected_pdf.read_bytes().startswith(b"%PDF-")
        doc = docx.Document(str(expected_docx))
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "Olá, confirmo o acordo." in text
        mock_batch.assert_called_once()

    @patch.object(WhatsAppAudioTranscriber, "transcribe_batch")
    def test_batch_directory_processes_all_subfolders(self, mock_batch, tmp_path: Path):
        mock_batch.return_value = {}
        root = tmp_path / "Lote"
        (root / "Cliente A").mkdir(parents=True)
        (root / "Cliente B").mkdir(parents=True)
        (root / "Cliente A" / "_chat.txt").write_text("[01/01/2026, 08:00:00] A: Oi A", encoding="utf-8")
        (root / "Cliente B" / "_chat.txt").write_text("[01/01/2026, 09:00:00] B: Oi B", encoding="utf-8")

        out_dir = tmp_path / "out_lote"
        docs = process_whatsapp_input(root, out_dir)
        assert len(docs) == 4
        assert (out_dir / "ATA_Cliente A.docx").is_file()
        assert (out_dir / "ATA_Cliente A.pdf").is_file()
        assert (out_dir / "ATA_Cliente B.docx").is_file()
        assert (out_dir / "ATA_Cliente B.pdf").is_file()
