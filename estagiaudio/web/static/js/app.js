/**
 * Estagiaúdio — 100% Offline Zero-CDN Client Application
 * Handles file ingestion, background polling, synchronized audio seeking,
 * dynamic speaker renaming, and multi-format document downloads.
 */

(function () {
  "use strict";

  // Application State
  let currentJobId = null;
  let currentResult = null;
  let pollIntervalId = null;
  let selectedFile = null;

  // DOM Elements
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const fileInfoBar = document.getElementById("file-info-bar");
  const fileNameDisplay = document.getElementById("file-name-display");
  const fileSizeDisplay = document.getElementById("file-size-display");

  const modelSelect = document.getElementById("model-select");
  const speakersInput = document.getElementById("speakers-input");
  const languageSelect = document.getElementById("language-select");
  const btnTranscribe = document.getElementById("btn-transcribe");

  const progressSection = document.getElementById("progress-section");
  const jobStage = document.getElementById("job-stage");
  const jobProgress = document.getElementById("job-progress");
  const progressPercent = document.getElementById("progress-percent");
  const errorBanner = document.getElementById("error-banner");
  const errorMessage = document.getElementById("error-message");

  const playerSection = document.getElementById("player-section");
  const audioElement = document.getElementById("audio-element");
  const btnPlayPause = document.getElementById("btn-play-pause");
  const iconPlay = document.getElementById("icon-play");
  const iconPause = document.getElementById("icon-pause");
  const seekBar = document.getElementById("seek-bar");
  const timeDisplay = document.getElementById("time-display");
  const speedButtons = document.querySelectorAll(".speed-btn");
  const volumeBar = document.getElementById("volume-bar");
  const btnMute = document.getElementById("btn-mute");

  const qaSection = document.getElementById("qa-section");
  const qaSamplesContainer = document.getElementById("qa-samples-container");

  const speakerManagerSection = document.getElementById("speaker-manager-section");
  const speakerManagerContainer = document.getElementById("speaker-manager");

  const transcriptSection = document.getElementById("transcript-section");
  const transcriptContainer = document.getElementById("transcript-container");

  const exportSection = document.getElementById("export-section");
  const btnExportDocx = document.getElementById("btn-export-docx");
  const btnExportPdf = document.getElementById("btn-export-pdf");
  const btnExportTxt = document.getElementById("btn-export-txt");
  const btnExportJson = document.getElementById("btn-export-json");

  // Format Helper: Seconds to HH:MM:SS
  function formatTime(seconds) {
    if (isNaN(seconds) || seconds < 0) return "00:00:00";
    const totalSecs = Math.floor(seconds);
    const hrs = Math.floor(totalSecs / 3600);
    const mins = Math.floor((totalSecs % 3600) / 60);
    const secs = totalSecs % 60;
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  // Format Helper: File Size Bytes
  function formatBytes(bytes) {
    if (bytes === 0) return "0 Bytes";
    const k = 1024;
    const sizes = ["Bytes", "KB", "MB", "GB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
  }

  // HTML Escape Sanitizer
  function escapeHtml(str) {
    if (!str) return "";
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // 1. Drag and Drop File Handlers
  if (dropZone && fileInput) {
    dropZone.addEventListener("click", () => fileInput.click());

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
      }
    });
  }

  function handleFileSelection(file) {
    selectedFile = file;
    if (fileInfoBar && fileNameDisplay && fileSizeDisplay) {
      fileNameDisplay.textContent = file.name;
      fileSizeDisplay.textContent = formatBytes(file.size);
      fileInfoBar.style.display = "flex";
    }
    if (btnTranscribe) {
      btnTranscribe.disabled = false;
    }
    if (errorBanner) {
      errorBanner.style.display = "none";
    }
  }

  // 2. Transcription Submission
  if (btnTranscribe) {
    btnTranscribe.addEventListener("click", async () => {
      if (!selectedFile) return;

      btnTranscribe.disabled = true;
      if (errorBanner) errorBanner.style.display = "none";
      if (progressSection) progressSection.style.display = "flex";
      if (jobStage) jobStage.textContent = "Enviando arquivo para processamento local...";
      if (jobProgress) jobProgress.style.width = "5%";
      if (progressPercent) progressPercent.textContent = "5%";

      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("model_size", modelSelect ? modelSelect.value : "base");
      formData.append("speakers", speakersInput ? speakersInput.value : "0");
      formData.append("language", languageSelect ? languageSelect.value : "pt");

      try {
        const response = await fetch("/api/transcribe", {
          method: "POST",
          body: formData,
        });

        if (!response.ok) {
          const errData = await response.json().catch(() => ({ detail: "Erro ao iniciar transcrição." }));
          throw new Error(errData.detail || `Erro HTTP ${response.status}`);
        }

        const data = await response.json();
        currentJobId = data.job_id;
        startJobPolling(currentJobId);
      } catch (err) {
        showError(err.message);
        btnTranscribe.disabled = false;
      }
    });
  }

  // 3. Background Polling
  function startJobPolling(jobId) {
    if (pollIntervalId) clearInterval(pollIntervalId);

    pollIntervalId = setInterval(async () => {
      try {
        const response = await fetch(`/api/jobs/${jobId}`);
        if (!response.ok) {
          throw new Error(`Erro ao verificar status do job: ${response.status}`);
        }

        const job = await response.json();

        if (jobProgress) {
          const pct = Math.min(100, Math.max(0, job.progress || 0));
          jobProgress.style.width = `${pct}%`;
          if (progressPercent) progressPercent.textContent = `${Math.round(pct)}%`;
        }

        if (jobStage && job.stage) {
          jobStage.textContent = job.stage;
        }

        if (job.status === "completed") {
          clearInterval(pollIntervalId);
          pollIntervalId = null;
          currentResult = job.result;
          renderCompletedTranscription(jobId, job.result, job.qa_samples || []);
        } else if (job.status === "failed") {
          clearInterval(pollIntervalId);
          pollIntervalId = null;
          showError(job.error || "A transcrição falhou.");
          if (btnTranscribe) btnTranscribe.disabled = false;
        }
      } catch (err) {
        clearInterval(pollIntervalId);
        pollIntervalId = null;
        showError(err.message);
        if (btnTranscribe) btnTranscribe.disabled = false;
      }
    }, 800);
  }

  function showError(msg) {
    if (errorBanner && errorMessage) {
      errorMessage.textContent = msg;
      errorBanner.style.display = "block";
    }
  }

  // 4. Render UI Upon Completion
  function renderCompletedTranscription(jobId, result, qaSamples) {
    if (progressSection) progressSection.style.display = "none";
    if (btnTranscribe) btnTranscribe.disabled = false;

    // A. Audio Player Init
    if (audioElement && playerSection) {
      audioElement.src = `/api/audio/${jobId}`;
      playerSection.style.display = "block";
    }

    // B. Render QA Spot-Check Samples
    renderQASamples(qaSamples);

    // C. Render Speaker Manager
    renderSpeakerManager(result.speakers);

    // D. Render Dialogue Transcript
    renderTranscript(result.dialogue);

    // E. Configure Export URLs
    configureExportButtons(jobId);

    if (speakerManagerSection) speakerManagerSection.style.display = "block";
    if (transcriptSection) transcriptSection.style.display = "block";
    if (exportSection) exportSection.style.display = "block";
  }

  // 4.5 QA Spot-Check Cards Rendering
  function renderQASamples(samples) {
    if (!qaSection || !qaSamplesContainer) return;
    qaSamplesContainer.innerHTML = "";

    if (!samples || samples.length === 0) {
      qaSection.style.display = "none";
      return;
    }

    samples.forEach((sample) => {
      const isAttention = sample.label === "Ponto de Atenção";
      const card = document.createElement("div");
      card.className = `qa-card ${isAttention ? "qa-attention" : ""}`;

      card.innerHTML = `
        <div class="qa-card-header">
          <span class="qa-badge ${isAttention ? "attention" : ""}">${escapeHtml(sample.label)}</span>
          <button type="button" class="qa-btn-play" data-start="${sample.start}" data-end="${sample.end}">
            <svg viewBox="0 0 24 24" width="12" height="12" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg>
            <span>Ouvir</span>
          </button>
        </div>
        <div class="qa-card-meta">
          <span><strong>${escapeHtml(sample.speaker)}</strong> (${escapeHtml(sample.timestamp_display)})</span>
          <span>${escapeHtml(sample.description)}</span>
        </div>
        <div class="qa-card-text">"${escapeHtml(sample.text)}"</div>
      `;

      qaSamplesContainer.appendChild(card);
    });

    // Attach click listener to play specific sample snippet
    const playButtons = qaSamplesContainer.querySelectorAll(".qa-btn-play");
    playButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const startSec = parseFloat(btn.dataset.start);
        if (!isNaN(startSec) && audioElement) {
          audioElement.currentTime = startSec;
          audioElement.play().catch(() => {});
          updatePlayPauseIcon(true);
        }
      });
    });

    qaSection.style.display = "block";
  }

  // 5. Speaker Manager & Renaming Tool
  function renderSpeakerManager(speakers) {
    if (!speakerManagerContainer) return;
    speakerManagerContainer.innerHTML = "";

    if (!speakers || speakers.length === 0) {
      speakerManagerContainer.innerHTML = "<p style='color:var(--text-secondary);'>Nenhum locutor registrado.</p>";
      return;
    }

    speakers.forEach((spk) => {
      const card = document.createElement("div");
      card.className = "speaker-card";
      card.id = `spk-card-${escapeHtml(spk.speaker).replace(/\s+/g, "_")}`;

      card.innerHTML = `
        <div class="speaker-card-header">
          <span class="speaker-badge-tag" id="spk-tag-${escapeHtml(spk.speaker).replace(/\s+/g, "_")}">
            <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg>
            ${escapeHtml(spk.speaker)}
          </span>
          <span class="speaker-stats-pill">${spk.percentage_speech}% (${spk.turn_count} falas)</span>
        </div>
        <div class="speaker-rename-group">
          <input type="text" class="speaker-rename-input" id="input-${escapeHtml(spk.speaker).replace(/\s+/g, "_")}" value="${escapeHtml(spk.speaker)}" placeholder="Novo nome...">
          <button type="button" class="btn btn-secondary btn-rename" data-old="${escapeHtml(spk.speaker)}">Renomear</button>
        </div>
      `;

      speakerManagerContainer.appendChild(card);
    });

    // Attach rename listeners
    const renameButtons = speakerManagerContainer.querySelectorAll(".btn-rename");
    renameButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const oldName = btn.getAttribute("data-old");
        const safeId = oldName.replace(/\s+/g, "_");
        const inputElem = document.getElementById(`input-${safeId}`);
        if (inputElem) {
          const newName = inputElem.value.trim();
          if (newName && newName !== oldName) {
            performSpeakerRename(oldName, newName);
          }
        }
      });
    });
  }

  async function performSpeakerRename(oldName, newName) {
    if (!currentJobId) return;

    try {
      const response = await fetch("/api/rename-speaker", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: currentJobId,
          old_name: oldName,
          new_name: newName,
        }),
      });

      if (!response.ok) {
        throw new Error(`Falha ao renomear locutor: ${response.status}`);
      }

      const updatedResult = await response.json();
      currentResult = updatedResult;

      // Update UI components
      renderSpeakerManager(updatedResult.speakers);
      renderTranscript(updatedResult.dialogue);
    } catch (err) {
      showError(err.message);
    }
  }

  // 6. Transcript Container, Search, Copy & Inline Block Editing
  const transcriptSearch = document.getElementById("transcript-search");
  const btnCopyTranscript = document.getElementById("btn-copy-transcript");
  const copyTranscriptLabel = document.getElementById("copy-transcript-label");

  if (transcriptSearch) {
    transcriptSearch.addEventListener("input", () => {
      filterTranscriptBlocks(transcriptSearch.value);
    });
  }

  if (btnCopyTranscript) {
    btnCopyTranscript.addEventListener("click", async () => {
      if (!currentResult || !currentResult.dialogue) return;
      const lines = currentResult.dialogue.map(
        (b) => `${b.timestamp_display} ${b.speaker}: ${b.text}`
      );
      const fullText = lines.join("\n\n");
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(fullText);
        } else {
          const ta = document.createElement("textarea");
          ta.value = fullText;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        if (copyTranscriptLabel) {
          const orig = copyTranscriptLabel.textContent;
          copyTranscriptLabel.textContent = "Copiado!";
          setTimeout(() => {
            copyTranscriptLabel.textContent = orig;
          }, 2000);
        }
      } catch (e) {
        showError("Não foi possível copiar automaticamente.");
      }
    });
  }

  function filterTranscriptBlocks(query) {
    if (!transcriptContainer) return;
    const normQuery = (query || "").trim().toLowerCase();
    const cards = transcriptContainer.querySelectorAll(".dialogue-card");
    cards.forEach((card) => {
      if (!normQuery) {
        card.style.display = "";
        return;
      }
      const spk = (card.querySelector(".speaker-label")?.textContent || "").toLowerCase();
      const txt = (card.querySelector(".dialogue-text")?.textContent || "").toLowerCase();
      const ts = (card.querySelector(".timestamp-badge")?.textContent || "").toLowerCase();
      if (spk.includes(normQuery) || txt.includes(normQuery) || ts.includes(normQuery)) {
        card.style.display = "";
      } else {
        card.style.display = "none";
      }
    });
  }

  function renderTranscript(dialogue) {
    if (!transcriptContainer) return;
    transcriptContainer.innerHTML = "";

    if (!dialogue || dialogue.length === 0) {
      transcriptContainer.innerHTML = "<p style='color:var(--text-secondary);'>Nenhuma fala identificada no áudio.</p>";
      return;
    }

    dialogue.forEach((block, idx) => {
      const card = document.createElement("div");
      card.className = "dialogue-card";
      card.id = `block-${idx}`;
      card.dataset.start = block.start;
      card.dataset.end = block.end;

      card.innerHTML = `
        <div class="dialogue-header">
          <div class="dialogue-header-left">
            <span class="timestamp-badge" data-start="${block.start}" title="Clique para reproduzir a partir deste ponto">
              <svg viewBox="0 0 24 24" width="12" height="12" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8zm.5-13H11v6l5.25 3.15.75-1.23-4.5-2.67z"/></svg>
              ${escapeHtml(block.timestamp_display)}
            </span>
            <span class="speaker-label">${escapeHtml(block.speaker)}</span>
          </div>
          <button type="button" class="btn-edit-block" data-idx="${idx}" title="Corrigir texto ou locutor deste bloco">Editar</button>
        </div>
        <div class="dialogue-text" id="dialogue-text-${idx}">${escapeHtml(block.text)}</div>
        <div class="dialogue-edit-panel" id="edit-panel-${idx}" style="display: none;">
          <div class="dialogue-edit-row">
            <label>Locutor:</label>
            <input type="text" class="form-input edit-block-speaker" id="edit-spk-${idx}" value="${escapeHtml(block.speaker)}">
          </div>
          <textarea class="form-input edit-block-textarea" id="edit-txt-${idx}" rows="3">${escapeHtml(block.text)}</textarea>
          <div class="dialogue-edit-actions">
            <button type="button" class="btn btn-secondary btn-save-block" data-idx="${idx}">Salvar</button>
            <button type="button" class="btn btn-secondary btn-cancel-block" data-idx="${idx}">Cancelar</button>
          </div>
        </div>
      `;

      transcriptContainer.appendChild(card);
    });

    // Attach timestamp click seek listeners
    const tsBadges = transcriptContainer.querySelectorAll(".timestamp-badge");
    tsBadges.forEach((badge) => {
      badge.addEventListener("click", () => {
        const startSec = parseFloat(badge.dataset.start);
        if (!isNaN(startSec) && audioElement) {
          audioElement.currentTime = startSec;
          audioElement.play().catch(() => {});
          updatePlayPauseIcon(true);
        }
      });
    });

    // Attach inline edit listeners
    const editButtons = transcriptContainer.querySelectorAll(".btn-edit-block");
    editButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = btn.getAttribute("data-idx");
        const panel = document.getElementById(`edit-panel-${idx}`);
        if (panel) {
          panel.style.display = panel.style.display === "none" ? "flex" : "none";
        }
      });
    });

    const cancelButtons = transcriptContainer.querySelectorAll(".btn-cancel-block");
    cancelButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = btn.getAttribute("data-idx");
        const panel = document.getElementById(`edit-panel-${idx}`);
        if (panel) panel.style.display = "none";
      });
    });

    const saveButtons = transcriptContainer.querySelectorAll(".btn-save-block");
    saveButtons.forEach((btn) => {
      btn.addEventListener("click", async () => {
        const idx = parseInt(btn.getAttribute("data-idx"), 10);
        const spkInput = document.getElementById(`edit-spk-${idx}`);
        const txtInput = document.getElementById(`edit-txt-${idx}`);
        if (!spkInput || !txtInput || !currentJobId) return;

        await performBlockEdit(idx, spkInput.value.trim(), txtInput.value.trim());
      });
    });

    if (transcriptSearch && transcriptSearch.value) {
      filterTranscriptBlocks(transcriptSearch.value);
    }
  }

  async function performBlockEdit(blockIndex, newSpeaker, newText) {
    if (!currentJobId) return;
    try {
      const response = await fetch("/api/edit-block", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: currentJobId,
          block_index: blockIndex,
          new_speaker: newSpeaker,
          new_text: newText,
        }),
      });
      if (!response.ok) {
        throw new Error(`Falha ao editar bloco: ${response.status}`);
      }
      const updatedResult = await response.json();
      currentResult = updatedResult;
      renderSpeakerManager(updatedResult.speakers);
      renderTranscript(updatedResult.dialogue);
    } catch (err) {
      showError(err.message);
    }
  }

  // 7. Synchronized Audio Player Controls
  if (audioElement) {
    // Play/Pause Button
    if (btnPlayPause) {
      btnPlayPause.addEventListener("click", () => {
        if (audioElement.paused) {
          audioElement.play().catch(() => {});
          updatePlayPauseIcon(true);
        } else {
          audioElement.pause();
          updatePlayPauseIcon(false);
        }
      });
    }

    function updatePlayPauseIcon(isPlaying) {
      if (iconPlay && iconPause) {
        iconPlay.style.display = isPlaying ? "none" : "block";
        iconPause.style.display = isPlaying ? "block" : "none";
      }
    }

    // Time Update & Segment Highlighting
    audioElement.addEventListener("timeupdate", () => {
      const cur = audioElement.currentTime;
      const dur = audioElement.duration || 0;

      if (timeDisplay) {
        timeDisplay.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
      }

      if (seekBar && dur > 0) {
        seekBar.value = (cur / dur) * 100;
      }

      // Highlight active dialogue block
      if (transcriptContainer) {
        const blocks = transcriptContainer.querySelectorAll(".dialogue-card");
        let activeFound = false;

        blocks.forEach((blk) => {
          const s = parseFloat(blk.dataset.start);
          const e = parseFloat(blk.dataset.end);

          if (!activeFound && cur >= s && cur < e) {
            blk.classList.add("active-block");
            activeFound = true;
          } else {
            blk.classList.remove("active-block");
          }
        });
      }
    });

    // Seek Bar Scrubbing
    if (seekBar) {
      seekBar.addEventListener("input", () => {
        const dur = audioElement.duration || 0;
        if (dur > 0) {
          audioElement.currentTime = (parseFloat(seekBar.value) / 100) * dur;
        }
      });
    }

    // Speed Controls
    speedButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        speedButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const speed = parseFloat(btn.dataset.speed || "1.0");
        audioElement.playbackRate = speed;
      });
    });

    // Volume Control
    if (volumeBar) {
      volumeBar.addEventListener("input", () => {
        audioElement.volume = parseFloat(volumeBar.value);
        audioElement.muted = false;
      });
    }

    if (btnMute) {
      btnMute.addEventListener("click", () => {
        audioElement.muted = !audioElement.muted;
      });
    }
  }

  // 8. Configure Export Downloads
  function configureExportButtons(jobId) {
    if (btnExportDocx) btnExportDocx.href = `/api/export/${jobId}/docx`;
    if (btnExportPdf) btnExportPdf.href = `/api/export/${jobId}/pdf`;
    if (btnExportTxt) btnExportTxt.href = `/api/export/${jobId}/txt`;
    if (btnExportJson) btnExportJson.href = `/api/export/${jobId}/json`;
  }
})();
