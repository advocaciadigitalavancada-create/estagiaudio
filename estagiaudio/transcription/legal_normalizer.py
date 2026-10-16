"""
estagiaudio.transcription.legal_normalizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Deterministic rule-based legal and penal text normalizer.
Normalizes legal abbreviations, article and paragraph formatting, and court/procedural terms.
"""

import re
from typing import List, Tuple

# Compiled legal rules: (Pattern regex, Replacement)
LEGAL_RULES: List[Tuple[re.Pattern, str]] = [
    # Artigos: "artigo 33" -> "art. 33", "artigo 157, parágrafo 2º" -> "art. 157, § 2º"
    (re.compile(r"\bartigo\s+(\d+)\b", re.IGNORECASE), r"art. \1"),
    (re.compile(r"\bartigos\s+(\d+)\b", re.IGNORECASE), r"arts. \1"),
    
    # Parágrafos: "parágrafo 1º" -> "§ 1º", "parágrafo único" -> "parágrafo único"
    (re.compile(r"\bpar[aá]grafo\s+(\d+)[ºo]?\b", re.IGNORECASE), r"§ \1º"),
    (re.compile(r"\bpar[aá]grafo\s+primeiro\b", re.IGNORECASE), r"§ 1º"),
    (re.compile(r"\bpar[aá]grafo\s+segundo\b", re.IGNORECASE), r"§ 2º"),
    (re.compile(r"\bpar[aá]grafo\s+terceiro\b", re.IGNORECASE), r"§ 3º"),
    (re.compile(r"\bpar[aá]grafo\s+[uú]nico\b", re.IGNORECASE), r"parágrafo único"),
    
    # Incisos: "inciso 1" -> "inc. I", "inciso 2" -> "inc. II"
    (re.compile(r"\binciso\s+1\b", re.IGNORECASE), r"inc. I"),
    (re.compile(r"\binciso\s+2\b", re.IGNORECASE), r"inc. II"),
    (re.compile(r"\binciso\s+3\b", re.IGNORECASE), r"inc. III"),
    (re.compile(r"\binciso\s+4\b", re.IGNORECASE), r"inc. IV"),
    (re.compile(r"\binciso\s+5\b", re.IGNORECASE), r"inc. V"),
    (re.compile(r"\binciso\s+([IVXLCDM]+)\b", re.IGNORECASE), r"inc. \1"),
    
    # Diplomas Legais e Códigos
    (re.compile(r"\bc[oó]digo\s+de\s+processo\s+penal\b", re.IGNORECASE), "CPP"),
    (re.compile(r"\bc[oó]digo\s+penal\b", re.IGNORECASE), "CP"),
    (re.compile(r"\bc[oó]digo\s+de\s+processo\s+civil\b", re.IGNORECASE), "CPC"),
    (re.compile(r"\bc[oó]digo\s+civil\b", re.IGNORECASE), "CC"),
    (re.compile(r"\bconstitui[cç][aã]o\s+federal\b", re.IGNORECASE), "CF/88"),
    
    # Tribunais e Instituições
    (re.compile(r"\bsupremo\s+tribunal\s+federal\b", re.IGNORECASE), "STF"),
    (re.compile(r"\bsuperior\s+tribunal\s+de\s+justi[cç]a\b", re.IGNORECASE), "STJ"),
    (re.compile(r"\bconselho\s+nacional\s+de\s+justi[cç]a\b", re.IGNORECASE), "CNJ"),
    (re.compile(r"\bminist[eé]rio\s+p[uú]blico\b", re.IGNORECASE), "Ministério Público"),
    (re.compile(r"\bdefensoria\s+p[uú]blica\b", re.IGNORECASE), "Defensoria Pública"),
    
    # Sistemas e Termos Forenses (incluindo correções fonéticas de erros comuns do Whisper)
    (re.compile(r"\b(?:sisbajud|cisbajude?|sisba\s+jude?|cisba\s+jude?)\b", re.IGNORECASE), "SisbaJud"),
    (re.compile(r"\b(?:bacenjud|bac[eé]m\s+jude?|bacen\s+jude?)\b", re.IGNORECASE), "BacenJud"),
    (re.compile(r"\b(?:renajud|rena\s+jude?)\b", re.IGNORECASE), "Renajud"),
    (re.compile(r"\b(?:infojud|info\s+jude?)\b", re.IGNORECASE), "InfoJud"),
    (re.compile(r"\bseeu\b", re.IGNORECASE), "SEEU"),
    (re.compile(r"\bbnmp\b", re.IGNORECASE), "BNMP"),
    (re.compile(r"\bhabeas\s+corpus\b", re.IGNORECASE), "habeas corpus"),
    (re.compile(r"\baudi[eê]ncia\s+de\s+cust[oó]dia\b", re.IGNORECASE), "audiência de custódia"),

    # Correções Fonéticas Forenses, Administrativas e Cotidianas (Auditadas em Produção)
    (re.compile(r"\bpropostas?\s+de\s+anar[aá]rias?\b", re.IGNORECASE), "proposta de honorários"),
    (re.compile(r"\banar[aá]rios?\b", re.IGNORECASE), "honorários"),
    (re.compile(r"\bconselho\s+do\s+telar\b", re.IGNORECASE), "Conselho Tutelar"),
    (re.compile(r"\bconselho\s+tutelar\b", re.IGNORECASE), "Conselho Tutelar"),
    (re.compile(r"\bbulletim?\s+de\s+ocorr[eê]ncia\b", re.IGNORECASE), "boletim de ocorrência"),
    (re.compile(r"\bboletim\s+de\s+ocorr[eê]ncia\b", re.IGNORECASE), "boletim de ocorrência"),
    (re.compile(r"\bfazer\s+um\s+be[oó]\b", re.IGNORECASE), "fazer um B.O."),
    (re.compile(r"\bum\s+be[oó]\b", re.IGNORECASE), "um B.O."),
    (re.compile(r"\b(?:em\s+ptu|no\s+pt1)\b", re.IGNORECASE), "no IPTU"),
    (re.compile(r"\brecis[aã]o\b", re.IGNORECASE), "rescisão"),
    (re.compile(r"\b(?:chate?\s+pt|chat\s+gpt)\b", re.IGNORECASE), "ChatGPT"),
    (re.compile(r"\bgeminar\b", re.IGNORECASE), "Gemini"),
    (re.compile(r"\bflora\s+noples\b", re.IGNORECASE), "Florianópolis"),
    (re.compile(r"\b(?:joenville|joen\s+vir)\b", re.IGNORECASE), "Joinville"),

    # Correção de espaçamento em palavras hifenizadas, números e pontuação gerados por sub-tokens
    (re.compile(r"\b([A-Za-zÀ-ÿ]+)\s+-(feira|se|me|te|lhe|nos|vos|la|lo|las|los)\b", re.IGNORECASE), r"\1-\2"),
    (re.compile(r"\bwi\s+-?\s*fi\b", re.IGNORECASE), "Wi-Fi"),
    (re.compile(r"\be\s+-\s*mail\b", re.IGNORECASE), "e-mail"),
    (re.compile(r"(\d)\s+([.,]\d+)"), r"\1\2"),
    (re.compile(r"\s+([,.;:?!])"), r"\1"),
]


def normalize_legal_text(text: str) -> str:
    """
    Applies deterministic legal, phonetic, and punctuation formatting rules to text.
    100% offline, zero hallucination risk.
    """
    if not text:
        return ""

    result = text
    for pattern, replacement in LEGAL_RULES:
        result = pattern.sub(replacement, result)

    return result

