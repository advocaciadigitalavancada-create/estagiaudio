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
    
    # Sistemas e Termos Forenses
    (re.compile(r"\bsisbajud\b", re.IGNORECASE), "SisbaJud"),
    (re.compile(r"\brenajud\b", re.IGNORECASE), "Renajud"),
    (re.compile(r"\bseeu\b", re.IGNORECASE), "SEEU"),
    (re.compile(r"\bbnmp\b", re.IGNORECASE), "BNMP"),
    (re.compile(r"\bhabeas\s+corpus\b", re.IGNORECASE), "habeas corpus"),
    (re.compile(r"\baudi[eê]ncia\s+de\s+cust[oó]dia\b", re.IGNORECASE), "audiência de custódia"),
]


def normalize_legal_text(text: str) -> str:
    """
    Applies deterministic legal and penal formatting rules to text.
    100% offline, zero hallucination risk.
    """
    if not text:
        return ""

    result = text
    for pattern, replacement in LEGAL_RULES:
        result = pattern.sub(replacement, result)

    return result
