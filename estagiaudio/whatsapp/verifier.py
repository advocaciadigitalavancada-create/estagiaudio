"""
estagiaudio.whatsapp.verifier
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Risk-scored literalness verification for WhatsApp audio transcriptions.
"""

import concurrent.futures
import datetime
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODELO_AUDITORIA = "models/gemini-flash-latest"

PROMPT_AUDITORIA = """\
Você é um perito judicial especializado em conferência de transcrições de áudio.

Ouça o áudio anexo com EXTREMA atenção e compare PALAVRA POR PALAVRA com a \
transcrição abaixo.

--- TRANSCRIÇÃO A VERIFICAR ---
{transcricao}
--- FIM DA TRANSCRIÇÃO ---

Responda EXATAMENTE neste formato JSON (sem markdown, apenas JSON puro):

{{
  "veredito": "FIEL" ou "DIVERGENTE",
  "confianca": número de 0 a 100 indicando sua certeza,
  "divergencias": [
    {{
      "trecho_transcrito": "o que está na transcrição",
      "trecho_correto": "o que realmente foi dito no áudio",
      "tipo": "PALAVRA_ERRADA | PALAVRA_OMITIDA | PALAVRA_INVENTADA | NOME_ERRADO | NUMERO_ERRADO | OUTRO"
    }}
  ],
  "observacoes": "qualquer observação relevante sobre qualidade do áudio ou dificuldade de conferência"
}}

Se o veredito for FIEL, "divergencias" deve ser uma lista vazia [].
Seja EXTREMAMENTE rigoroso — qualquer mínima diferença deve ser reportada.
"""


def calcular_risco(audio_path: Path | str, transcricao: str) -> Tuple[float, List[str]]:
    """
    Calculates a heuristic risk score for an audio transcription to prioritize
    judicial verification sampling.
    """
    score = 0.0
    motivos: List[str] = []
    audio_file = Path(audio_path)

    # 1. File size proxy for duration (up to 8 pts)
    try:
        tamanho_kb = audio_file.stat().st_size / 1024
        pts = min(tamanho_kb / 10, 8)
        score += pts
        if pts >= 4:
            motivos.append(f"arquivo grande ({tamanho_kb:.0f} KB)")
    except FileNotFoundError:
        motivos.append("arquivo não encontrado")

    # 2. Word density (up to 6 pts)
    palavras = len(transcricao.split())
    pts = min(palavras / 20, 6)
    score += pts
    if pts >= 3:
        motivos.append(f"transcrição longa ({palavras} palavras)")

    # 3. Numbers, currency values, measurements (up to 6 pts)
    ocorrencias_num = re.findall(
        r"R\$\s*\d+|"
        r"\d+\s*(?:reais|mil|pila|metros?|cm|kg|m²)|"
        r"\b\d{4,}\b|"
        r"\b\d+[.,]\d+\b",
        transcricao,
        re.IGNORECASE,
    )
    pts = min(len(ocorrencias_num) * 1.5, 6)
    score += pts
    if ocorrencias_num:
        motivos.append(f"valores/números críticos: {ocorrencias_num[:3]}")

    # 4. Uncertainty markers (3 pts each)
    marcadores = {
        r"\.{3,}": "reticências",
        r"\[inaud": "[inaudível]",
        r"\[não entend": "[não entendido]",
        r"não\s+(?:sei|entend)": "incerteza",
        r"\*\*\d+:\d+\*\*": "timestamp no meio (suspeito)",
    }
    for padrao, label in marcadores.items():
        if re.search(padrao, transcricao, re.IGNORECASE):
            score += 3
            motivos.append(label)

    # 5. Mid-sentence proper names (up to 4 pts)
    nomes = re.findall(r"(?<=[,;\s])[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]{2,}", transcricao)
    pts = min(len(set(nomes)) * 0.5, 4)
    score += pts
    if nomes:
        motivos.append(f"nomes próprios: {list(set(nomes))[:3]}")

    # 6. Suspiciously short text for a large audio file (up to 3 pts)
    try:
        tamanho_kb = audio_file.stat().st_size / 1024
        ratio = palavras / max(tamanho_kb, 1)
        if tamanho_kb > 30 and ratio < 1.0:
            pts = min((1.0 - ratio) * 5, 3)
            score += pts
            motivos.append(f"relação texto/áudio suspeita ({ratio:.2f} palavras/KB)")
    except FileNotFoundError:
        pass

    return round(score, 2), motivos


def selecionar_amostra(candidatos: List[Dict], porcentagem: int) -> List[Dict]:
    """Selects the top N% highest-risk candidates."""
    if not candidatos:
        return []
    n = max(1, math.ceil(len(candidatos) * porcentagem / 100))
    return candidatos[:n]


def coletar_candidatos(pasta_conversa: Path, cache_dir: Optional[Path] = None) -> List[Dict]:
    """Collects cached transcriptions and ranks them by risk score descending."""
    target_cache = cache_dir or (pasta_conversa / "cache_transcricoes")
    if not target_cache.is_dir():
        return []

    candidatos: List[Dict] = []
    for arq_cache in sorted(target_cache.iterdir()):
        if not arq_cache.is_file() or arq_cache.suffix.lower() != ".txt":
            continue

        nome_audio = arq_cache.stem
        audio_path = pasta_conversa / nome_audio
        transcricao = arq_cache.read_text(encoding="utf-8", errors="replace").strip()

        if not transcricao or transcricao.startswith("[Falha"):
            continue

        score, motivos = calcular_risco(audio_path, transcricao)
        candidatos.append(
            {
                "audio_path": str(audio_path),
                "cache_path": str(arq_cache),
                "nome": nome_audio,
                "transcricao": transcricao,
                "score": score,
                "motivos": motivos,
            }
        )

    return sorted(candidatos, key=lambda x: x["score"], reverse=True)


def verificar_audio(audio_path: str | Path, transcricao: str, client) -> Dict:
    """Audits a single audio file against its transcription using Gemini."""
    from google.genai import types

    audio_file = Path(audio_path)
    filename = audio_file.name
    uploaded = None

    try:
        uploaded = client.files.upload(file=str(audio_file))
        prompt = PROMPT_AUDITORIA.format(transcricao=transcricao)

        response = client.models.generate_content(
            model=MODELO_AUDITORIA,
            contents=[
                types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type),
                prompt,
            ],
        )

        texto = (response.text or "").strip()
        texto = re.sub(r"^```(?:json)?\s*", "", texto, flags=re.MULTILINE)
        texto = re.sub(r"\s*```$", "", texto, flags=re.MULTILINE)

        resultado = json.loads(texto)
        resultado["audio"] = filename
        return resultado
    except Exception as exc:
        return {
            "audio": filename,
            "veredito": "ERRO",
            "confianca": 0,
            "divergencias": [],
            "observacoes": f"Erro na verificação: {exc}",
        }
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


def gerar_relatorio(
    pasta_nome: str,
    amostra: List[Dict],
    resultados: List[Dict],
    porcentagem: int,
) -> str:
    """Generates a Markdown literalness verification report."""
    data_hora = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
    total_candidatos = len(amostra)

    fieis = [r for r in resultados if r.get("veredito") == "FIEL"]
    divergentes = [r for r in resultados if r.get("veredito") == "DIVERGENTE"]
    erros = [r for r in resultados if r.get("veredito") == "ERRO"]

    linhas = [
        "# Relatório de Verificação de Literalidade",
        "",
        f"**Pasta:** {pasta_nome}",
        f"**Data:** {data_hora}",
        f"**Amostragem:** {porcentagem}% por risco ({total_candidatos} áudios verificados)",
        "",
        "## Resumo",
        "",
        "| Resultado | Quantidade |",
        "|-----------|-----------|",
        f"| Fiel | {len(fieis)} |",
        f"| Divergente | {len(divergentes)} |",
        f"| Erro na verificação | {len(erros)} |",
        f"| **Total verificado** | **{total_candidatos}** |",
        "",
    ]

    if divergentes:
        linhas += ["## Divergências Encontradas", ""]
        for r in divergentes:
            cand = next((c for c in amostra if c["nome"] == r["audio"]), {})
            linhas += [
                f"### `{r['audio']}`",
                f"- **Score de risco:** {cand.get('score', '?')} pts",
                f"- **Motivos:** {', '.join(cand.get('motivos', []))}",
                f"- **Confiança da auditoria:** {r.get('confianca', '?')}%",
                f"- **Observações:** {r.get('observacoes', '')}",
                "",
                "| # | Transcrito | Correto | Tipo |",
                "|---|-----------|---------|------|",
            ]
            for i, div in enumerate(r.get("divergencias", []), 1):
                linhas.append(
                    f"| {i} | \"{div.get('trecho_transcrito', '')}\" "
                    f"| \"{div.get('trecho_correto', '')}\" "
                    f"| `{div.get('tipo', '')}` |"
                )
            linhas.append("")

    linhas += ["## Áudios Verificados como Fiéis", ""]
    for r in fieis:
        cand = next((c for c in amostra if c["nome"] == r["audio"]), {})
        linhas.append(
            f"- `{r['audio']}` "
            f"(score {cand.get('score', '?')} pts, "
            f"confiança {r.get('confianca', '?')}%)"
        )

    if erros:
        linhas += ["", "## Erros na Verificação", ""]
        for r in erros:
            linhas.append(f"- `{r['audio']}`: {r.get('observacoes', '')}")

    linhas += [
        "",
        "## Tabela de Score de Risco",
        "",
        "| Áudio | Score | Verificado | Motivos |",
        "|-------|-------|-----------|---------|",
    ]
    verificados_nomes = {r["audio"] for r in resultados}
    for c in amostra:
        verificado = "Sim" if c["nome"] in verificados_nomes else "-"
        linhas.append(
            f"| `{c['nome']}` | {c['score']} | {verificado} "
            f"| {', '.join(c['motivos']) if c['motivos'] else '-'} |"
        )

    return "\n".join(linhas)


def verificar_pasta_ata(
    pasta_conversa: Path,
    output_dir: Path,
    porcentagem: int = 25,
    api_key: Optional[str] = None,
    pasta_nome: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Optional[Path]:
    """
    Runs risk-based verification on cached audio transcriptions in pasta_conversa
    and writes a Markdown report into output_dir.
    """
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_key:
        print(
            "[AVISO] Verificação (--verify) ignorada: defina GEMINI_API_KEY para habilitar a auditoria.",
        )
        return None

    candidatos = coletar_candidatos(pasta_conversa, cache_dir=cache_dir)
    if not candidatos:
        if verbose:
            print("   [AVISO] Nenhum áudio transcrito encontrado para verificação.")
        return None

    from google import genai

    client = genai.Client(api_key=resolved_key)
    amostra = selecionar_amostra(candidatos, porcentagem)
    nome_alvo = pasta_nome or pasta_conversa.name

    if verbose:
        print(f"[*] Verificando literalidade ({len(amostra)}/{len(candidatos)} áudios, top {porcentagem}%)...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        resultados = list(
            executor.map(
                lambda c: verificar_audio(c["audio_path"], c["transcricao"], client),
                amostra,
            )
        )

    relatorio_md = gerar_relatorio(nome_alvo, amostra, resultados, porcentagem)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    safe_name = re.sub(r'[<>:"/\\|?*]+', "_", nome_alvo).strip() or "WhatsApp"
    report_path = output_dir / f"VERIFICACAO_{safe_name}_{data_str}.md"
    report_path.write_text(relatorio_md, encoding="utf-8")

    if verbose:
        print(f"   [OK] Relatório de verificação salvo: {report_path.name}")
    return report_path
