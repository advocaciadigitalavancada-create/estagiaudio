# 🎙️ Estagiaúdio v2.0

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#instalação)
[![100% Offline](https://img.shields.io/badge/Privacidade-100%25%20Offline%20%2F%20LGPD-10B981.svg)](#privacidade--segurança)

**Plataforma Open-Source de Transcrição Forense, Diarização Acústica de Locutores e Minutagem Probatória 100% Offline.**

O **Estagiaúdio** foi projetado para escritórios de advocacia, gabinetes judiciais, pesquisadores e profissionais que precisam transcrever áudios de WhatsApp (`.ogg`, `.opus`), audiências, depoimentos e reuniões (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.mkv`, `.webm`) diretamente no computador local, **sem enviar nenhum byte para nuvem ou APIs externas**.

---

## ✨ Destaques da Versão 2.0

- **Blindagem Anti-Loop e Anti-Alucinação (`sanitizer.py` & `engine.py`):**
  - Poda determinística de loops de repetição ($n$-gramas de 1 a 6 palavras) diretamente no fluxo temporal de palavras (`WordTimestamp`), impedindo que travamentos de decodificação contaminem os relatórios.
  - Remoção automática de frases fantasmas de legendagem (*"Obrigado por assistir"*, *"Legendas pela comunidade"*, etc.) tanto do texto bruto quanto dos blocos de minutagem.
  - Fallback automático de temperatura progressiva `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` acoplado a limiares de taxa de compressão e log-probabilidade no `faster-whisper`.
  - Cache em memória de modelos CTranslate2 para transcrições subsequentes instantâneas.
- **Diarização Acústica 100% Offline de 2ª Geração (`features.py` & `cluster.py`):**
  - Extração de 128 dimensões combinando timbre vocal cepstral (MFCCs com atenuação de ganho bruto $C_0$), derivadas temporais ($\Delta$ e $\Delta^2$) e **Frequência Fundamental da Voz (Pitch $F_0$ em 75–320 Hz por autocorrelação FFT)**.
  - Filtragem automática de micro-clusters de ruído/respiração (outliers acústicos) e estimativa inteligente do número de locutores ($K^*$), evitando falsas divisões em monólogos de WhatsApp.
  - Suavização de inércia de turno de fala (`SpeechAligner`) que elimina quebras artificiais de locutor no meio de frases contínuas.
- **Normalizador Jurídico, Fonético e de Sub-Tokens (`legal_normalizer.py`):**
  - Padronização automática de referências legais (`art. 33`, `§ 2º`, `inc. I`, `CPP`, `CP`, `CPC`, `CF/88`, `STF`, `STJ`, `CNJ`, `SisbaJud`, `BacenJud`, `Renajud`, `SEEU`, `BNMP`).
  - Correção determinística de erros fonéticos recorrentes e união limpa de palavras hifenizadas e numerais (`sexta-feira`, `Wi-Fi`, `4.000`).
- **Interface Web Local Interativa Zero-CDN (`estagiaudio/web/`):**
  - Player de áudio com streaming `HTTP 206 Partial Content`, controle de velocidade (`0.5x` a `2.0x`) e destaque automático do bloco falado.
  - **Conferência Rápida por Amostragem (QA Spot-Check):** cartões de verificação rápida (Início, Meio, Fim e Ponto de Menor Confiança).
  - **Edição Inline de Blocos:** edite o texto ou troque o locutor de qualquer bloco individual diretamente na tela com recálculo imediato das estatísticas e exportações.
  - **Busca em Tempo Real & Cópia em 1 Clique:** filtre blocos por palavra ou locutor e copie toda a transcrição formatada para a área de transferência.

---

## 🛠️ Instalação

### Pré-requisitos
1. **Python 3.10 ou superior** (testado até Python 3.13 / 3.14).
2. **FFmpeg** instalado no sistema (disponível no `PATH` ou via WinGet no Windows: `winget install Gyan.FFmpeg`).

### Passo a passo

```bash
git clone https://github.com/advocaciadigitalavancada-create/estagiaudio.git
cd estagiaudio
pip install -r requirements.txt
```

---

## 🚀 Como Usar

### 1. Painel Visual Web (Recomendado)

```bash
python app.py
```

O servidor local iniciará em `http://127.0.0.1:8000` e abrirá seu navegador padrão automaticamente.

### 2. Linha de Comando (CLI)

Para processar um arquivo único ou uma pasta inteira em lote:

```bash
# Processar um arquivo gerando todos os formatos (.docx, .pdf, .txt, .json)
python main.py -i "caminho/do/audio.ogg" -o ./output -f all

# Processar com modelo small e número fixo de 2 locutores
python main.py -i "caminho/da/audiencia.mp4" -m small -s 2 -o ./output -f all
```

#### Parâmetros da CLI:
| Flag | Descrição | Padrão |
|---|---|---|
| `-i, --input` | Arquivo de mídia ou pasta com múltiplos arquivos | *(Obrigatório)* |
| `-m, --model` | Tamanho do modelo Whisper (`tiny`, `base`, `small`, `medium`, `large-v3`) | `base` |
| `-s, --speakers` | Número fixo de locutores (`0` ou omitido = detecção automática) | `None` (Auto) |
| `-l, --language` | Idioma falado (`pt`, `en`, `es`, `auto`) | `pt` |
| `-o, --output-dir` | Pasta de destino dos relatórios gerados | `./output` |
| `-f, --format` | Formato de saída (`all`, `docx`, `pdf`, `txt`, `json`) | `all` |
| `-d, --device` | Dispositivo de execução (`cpu`, `cuda`, `auto`) | `cpu` |
| `-v, --verbose` | Exibe o progresso detalhado etapa por etapa no terminal | `False` |

### 3. Monitor Automático de Pasta (`watcher.py` / `estagiaudio/desktop/`)

```bash
python watcher.py
```

Monitora continuamente a pasta `./audios`. Qualquer áudio salvo ou arrastado para `./audios` é automaticamente transcrito, exportado em `.docx`, `.pdf`, `.txt` e `.json` dentro de `./output` e movido para `./audios/concluidos` (ou `./audios/erros` após falhas repetidas). Também é possível arrastar múltiplos arquivos diretamente sobre o atalho criado por `python criar_atalhos.py` (`drop_handler.py`).

### 4. Geração de Ata de WhatsApp (`--whatsapp` / `estagiaudio/whatsapp/`)

```bash
python main.py -i "caminho/conversa_whatsapp.zip" --whatsapp -o ./output
```

Extrai a conversa e os áudios referenciados de um arquivo `.zip` ou pasta exportada do WhatsApp e gera a Ata formatada em `.docx` e `.pdf`.

---

## 📄 Formatos Exportados

1. **`.docx` (Microsoft Word):** Relatório com tabela de cadeia de custódia (hash criptográfico `SHA-256`, data UTC, duração, tamanho), estatísticas de participação por locutor e diálogo minutado `[HH:MM:SS - HH:MM:SS]`.
2. **`.pdf` (Relatório Probatório):** Documento diagramado com `ReportLab`, cabeçalho institucional e numeração automática (*"Página X de Y"*).
3. **`.txt` (Texto Puro):** Transcrição limpa com cabeçalho técnico, resumo de locutores e minutagem completa.
4. **`.json` (Esquema Técnico):** Estrutura completa com metadados, estatísticas, blocos de diálogo e timestamps individuais por palavra (`start`, `end`, `word`, `probability`).

---

## 🧪 Suíte de Testes Automatizados

O projeto conta com mais de **300 testes automatizados** (unitários, integração, E2E Tiers 1–4 e testes adversariais Tier 5 com verificação de invariante 100% offline e gerador sintético puro):

```bash
pytest -v tests/
```

---

## 🔒 Privacidade, LGPD & Segurança

- **Execução 100% Local:** Todo o processamento acústico (FFmpeg, VAD, MFCC+F0, AHC e Whisper) ocorre exclusivamente na CPU/GPU da sua máquina.
- **Zero CDN:** A interface web não carrega fontes, scripts ou folhas de estilo externas.
- **Proteção Git (`.gitignore`):** Configurado por padrão para bloquear o versionamento acidental de gravações (`audios/*`) e transcrições (`output/*`).

---

## 📜 Licença

Distribuído sob a licença **MIT**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
