# 🎙️ Estagiaúdio

**Software de Transcrição, Diarização de Locutores e Minutagem Probatória 100% Offline e Privativo.**

O **Estagiaúdio** foi desenvolvido para transcrever áudios e vídeos (áudios de WhatsApp, reuniões, gravações diversas e audiências) diretamente no seu computador, sem enviar nenhum dado para a nuvem. Ele identifica quem falou, calcula a minutagem exata e exporta automaticamente relatórios prontos em **DOCX (Word)**, **PDF**, **TXT** e **JSON**.

---

## 🚀 Como Usar

### 1. Iniciar a Interface Visual (Recomendado)

Basta rodar o comando abaixo no terminal:

```bash
py -3.13 app.py
# ou simplesmente:
python app.py
```

O servidor local será iniciado em `http://127.0.0.1:8000` e seu navegador padrão será aberto automaticamente.

Na interface web você pode:
- **Arrastar e soltar** qualquer arquivo de áudio ou vídeo.
- Escolher o modelo Whisper (`tiny`, `base`, `small`, `medium`, `large-v3`).
- Definir o número de locutores ou deixar no modo automático.
- **Renomear locutores** na tela (ex: trocar `Locutor 1` por `Carlos`, `Locutor 2` por `Entrevistador`).
- **Ouvir trechos com 1 clique**: clique no timestamp de qualquer frase para pular o áudio para o segundo exato.
- Ajustar a velocidade de reprodução do áudio (0.5x, 0.75x, 1x, 1.25x, 1.5x, 2x).
- **Baixar com 1 clique** os arquivos formatados em `.docx`, `.pdf`, `.txt` e `.json`.

---

### 2. Usar via Linha de Comando (CLI)

Para processar áudios em lote ou diretamente pelo terminal:

```bash
py -3.13 main.py -i "caminho/do/audio.opus" -o ./output -f all
```

#### Parâmetros disponíveis:
- `-i, --input`: Caminho do arquivo de áudio/vídeo ou pasta com múltiplos arquivos.
- `-m, --model`: Tamanho do modelo Whisper (`tiny`, `base`, `small`, `medium`, `large-v3`). Padrão: `base`.
- `-s, --speakers`: Número fixo de locutores (omita para detecção automática).
- `-l, --language`: Idioma do áudio (padrão: `pt`).
- `-o, --output-dir`: Pasta de destino dos documentos (padrão: `./output`).
- `-f, --format`: Formatos desejados (`all`, `docx`, `pdf`, `txt`, `json`).
- `-d, --device`: `cpu` ou `cuda` (GPU NVIDIA).

---

## 📦 Formatos de Mídia Suportados

- **Áudio:** `.opus`, `.ogg` (áudios de voz do WhatsApp), `.mp3`, `.wav`, `.m4a`, `.aac`.
- **Vídeo:** `.mp4`, `.mkv`, `.avi`, `.webm` (extração automática do áudio via FFmpeg).

---

## 📄 Formatos Gerados

1. **`.docx` (Microsoft Word)**: Documento diagramado com metadados do arquivo, tabela resumo de locutores e falas formatadas em blocos com minutagem `[HH:MM:SS - HH:MM:SS]`.
2. **`.pdf`**: Relatório diagramado com cabeçalho, numeração de páginas (*"Página X de Y"*) e visual limpo pronto para impressão ou juntada.
3. **`.txt`**: Transcrição textual contínua e limpa com timestamps.
4. **`.json`**: Arquivo estruturado com lista completa de palavras, texto original, timestamps numéricos de início e fim (`start` e `end` em segundos) e probabilidade.

---

## 🔒 Privacidade & Segurança

- **100% Offline:** Nenhuma requisição externa é feita.
- **Zero CDN:** Todos os arquivos da interface (HTML, CSS, JS, ícones) são servidos localmente.
- O áudio nunca sai do seu computador.
