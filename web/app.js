/* ═══════════════════════════════════════════════════════════
   Chat Search
   ═══════════════════════════════════════════════════════════ */

const form = document.getElementById("search-form");
const queryInput = document.getElementById("query");
const topKInput = document.getElementById("top-k");
const tempInput = document.getElementById("temperature");
const tempValue = document.getElementById("temp-value");
const modelSelect = document.getElementById("model-select");
const modelHint = document.getElementById("model-hint");
const btnThink = document.getElementById("btn-think");
const thinkSetting = document.getElementById("think-setting");
const tokenCounter = document.getElementById("token-counter");
const chatMessages = document.getElementById("chat-messages");
const sourcesEl = document.getElementById("sources");
const statusEl = document.getElementById("status");
const submitButton = document.getElementById("submit-button");
const resultTemplate = document.getElementById("result-template");
const btnClearChat = document.getElementById("btn-clear-chat");

let controller = null;
let chatHistory = [];  // [{role: "user"|"assistant", content: "..."}]
let isStreaming = false;
let thinkEnabled = false;
let sessionTokens = 0;  // Cumulative tokens used in this chat session
let modelContextLengths = {};  // {name: context_length}
let conversationSummary = null;  // Compact summary of older turns after compaction
let currentSessionId = null;     // Active session UUID (null = unsaved new chat)
let sessionsList = [];           // Cached list from GET /api/sessions
const COMPACT_THRESHOLD = 0.75;  // Trigger compaction at 75% of context window
const COMPACT_KEEP_TURNS = 4;    // Keep last N message pairs (user+assistant) verbatim

/* ── Token counter ───────────────────────────────────────── */

function formatTokenCount(n) {
  if (n >= 1000) return (n / 1000).toFixed(1).replace(/\.0$/, "") + "k";
  return String(n);
}

function updateTokenCounter() {
  const model = modelSelect.value;
  const ctxLen = modelContextLengths[model] || 0;
  if (!ctxLen || !sessionTokens) {
    tokenCounter.textContent = "";
    return;
  }
  tokenCounter.textContent = `${formatTokenCount(sessionTokens)} / ${formatTokenCount(ctxLen)}`;
  // Warn if approaching limit
  const ratio = sessionTokens / ctxLen;
  tokenCounter.classList.toggle("token-warn", ratio > 0.75);
  tokenCounter.classList.toggle("token-danger", ratio > 0.9);
}

/* ── Model metadata ──────────────────────────────────────── */

// Keyed by prefix — matched against model name
const MODEL_INFO = {
  "qwen3":       { desc: "Strong reasoning, multilingual",       thinking: "optional" },
  "deepseek-r1": { desc: "Deep chain-of-thought reasoning",      thinking: "always" },
  "gemma3":      { desc: "Fast, good for general tasks",         thinking: "none" },
  "llama3":      { desc: "Meta's general-purpose model",         thinking: "none" },
  "mistral":     { desc: "Fast and efficient",                   thinking: "none" },
  "phi":         { desc: "Microsoft's compact reasoning model",  thinking: "none" },
  "command-r":   { desc: "Optimized for RAG and tool use",       thinking: "none" },
};

function getModelInfo(name) {
  const lower = name.toLowerCase();
  for (const [prefix, info] of Object.entries(MODEL_INFO)) {
    if (lower.startsWith(prefix)) return info;
  }
  return { desc: "", thinking: "unknown" };
}

function updateModelUI() {
  const name = modelSelect.value;
  if (!name) return;
  const info = getModelInfo(name);

  // Update hint
  modelHint.textContent = info.desc;

  // Update thinking toggle visibility and state
  if (info.thinking === "always") {
    thinkSetting.style.display = "flex";
    btnThink.textContent = "Always";
    btnThink.setAttribute("aria-pressed", "true");
    btnThink.classList.add("active", "locked");
    thinkEnabled = true;
  } else if (info.thinking === "optional") {
    thinkSetting.style.display = "flex";
    btnThink.classList.remove("locked");
    // Keep current toggle state
    btnThink.textContent = thinkEnabled ? "On" : "Off";
    btnThink.setAttribute("aria-pressed", String(thinkEnabled));
    btnThink.classList.toggle("active", thinkEnabled);
  } else {
    thinkSetting.style.display = "none";
    thinkEnabled = false;
  }
}

/* ── Load available Ollama models ────────────────────────── */

async function loadModels() {
  try {
    const resp = await fetch("/api/models");
    if (!resp.ok) return;
    const data = await resp.json();
    modelSelect.innerHTML = "";
    modelContextLengths = {};
    for (const m of data.models) {
      const name = typeof m === "string" ? m : m.name;
      const ctxLen = typeof m === "object" ? (m.context_length || 0) : 0;
      modelContextLengths[name] = ctxLen;
      const opt = document.createElement("option");
      opt.value = name;
      const info = getModelInfo(name);
      opt.textContent = name;
      if (info.desc) opt.title = info.desc;
      if (name === data.default) opt.selected = true;
      modelSelect.appendChild(opt);
    }
    updateModelUI();
    updateTokenCounter();
  } catch {
    // Ollama may not be running yet — leave empty
  }
}

btnThink.addEventListener("click", () => {
  const info = getModelInfo(modelSelect.value);
  if (info.thinking === "always") return; // Can't toggle
  thinkEnabled = !thinkEnabled;
  btnThink.textContent = thinkEnabled ? "On" : "Off";
  btnThink.setAttribute("aria-pressed", String(thinkEnabled));
  btnThink.classList.toggle("active", thinkEnabled);
  saveSessionSettings();
});

loadModels();

function setStatus(message) {
  statusEl.textContent = message;
}

/* ── Strip thinking blocks from streamed text ────────────── */

function stripThinking(text) {
  // Remove completed <think>...</think> blocks
  let cleaned = text.replace(/<think>[\s\S]*?<\/think>/g, "");
  // Remove unclosed <think> block (model is still thinking)
  cleaned = cleaned.replace(/<think>[\s\S]*$/, "");
  return cleaned.trim();
}

function isThinking(text) {
  // True if there's an unclosed <think> tag
  const opens = (text.match(/<think>/g) || []).length;
  const closes = (text.match(/<\/think>/g) || []).length;
  return opens > closes;
}

/* ── Temperature slider ──────────────────────────────────── */

tempInput.addEventListener("input", () => {
  tempValue.textContent = tempInput.value;
});

/* ── Info-button tooltips ────────────────────────────────── */

document.addEventListener("click", (e) => {
  const btn = e.target.closest(".info-btn");
  // Close any open tip
  document.querySelectorAll(".info-tip").forEach((t) => t.remove());
  if (!btn) return;
  e.preventDefault();
  e.stopPropagation();
  const tip = document.createElement("span");
  tip.className = "info-tip";
  tip.textContent = btn.dataset.tip;
  btn.appendChild(tip);
});

/* ── Lightweight Markdown → HTML ──────────────────────────── */

function renderMarkdown(text) {
  let html = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  html = html.replace(/^### (.+)$/gm, "<h4>$1</h4>");
  html = html.replace(/^## (.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^# (.+)$/gm, "<h2>$1</h2>");

  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*(.+?)\*/g, "<em>$1</em>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  html = html.replace(/^(?:[-*]) (.+)$/gm, "<li>$1</li>");
  html = html.replace(/((?:<li>.*<\/li>\n?)+)/g, "<ul>$1</ul>");

  html = html.replace(/^\d+\. (.+)$/gm, "<li>$1</li>");

  html = html.replace(/\n{2,}/g, "</p><p>");
  html = `<p>${html}</p>`;

  html = html.replace(/<p>\s*<\/p>/g, "");
  html = html.replace(/<p>(<h[234]>)/g, "$1");
  html = html.replace(/(<\/h[234]>)<\/p>/g, "$1");
  html = html.replace(/<p>(<ul>)/g, "$1");
  html = html.replace(/(<\/ul>)<\/p>/g, "$1");

  return html;
}

/* ── Chat message rendering ──────────────────────────────── */

function addUserMessage(text) {
  clearEmptyState();
  const bubble = document.createElement("div");
  bubble.className = "chat-bubble chat-user";
  bubble.textContent = text;
  chatMessages.appendChild(bubble);
  scrollChat();
}

function addAIMessage() {
  clearEmptyState();
  const bubble = document.createElement("div");
  bubble.className = "chat-bubble chat-ai answer";
  bubble.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
  chatMessages.appendChild(bubble);
  scrollChat();
  return bubble;
}

function clearEmptyState() {
  const empty = chatMessages.querySelector(".chat-empty");
  if (empty) empty.remove();
}

function scrollChat() {
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function clearChat() {
  chatHistory = [];
  conversationSummary = null;
  currentSessionId = null;
  sessionTokens = 0;
  chatMessages.innerHTML = '<div class="chat-empty">Ask a question to search your recordings and documents.</div>';
  sourcesEl.replaceChildren();
  sourcesEl.textContent = "No results yet.";
  sourcesEl.classList.add("empty");
  setStatus("Ready");
  updateTokenCounter();
}

btnClearChat.addEventListener("click", () => {
  clearChat();
  renderSessionList();
});

/* ── Sessions CRUD ─────────────────────────────────────────── */

function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

async function loadSessions() {
  try {
    const resp = await fetch("/api/sessions");
    if (!resp.ok) return;
    const data = await resp.json();
    sessionsList = data.sessions;
    renderSessionList();
  } catch { /* Offline or first run */ }
}

function renderSessionList() {
  const container = document.getElementById("session-list");
  if (!container) return;
  container.innerHTML = "";
  for (const s of sessionsList) {
    const item = document.createElement("div");
    item.className = "session-item" + (s.id === currentSessionId ? " active" : "");
    item.dataset.id = s.id;
    item.innerHTML = `<span class="session-title">${escapeHtml(s.title)}</span><button class="session-delete" title="Delete">&times;</button>`;
    item.addEventListener("click", (e) => {
      if (e.target.closest(".session-delete")) return;
      switchSession(s.id);
    });
    item.querySelector(".session-delete").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteSession(s.id);
    });
    container.appendChild(item);
  }
}

async function switchSession(sessionId) {
  if (isStreaming) return;
  try {
    const resp = await fetch(`/api/sessions/${sessionId}`);
    if (!resp.ok) return;
    const data = await resp.json();

    currentSessionId = data.session.id;
    chatHistory = data.messages.map(m => ({ role: m.role, content: m.content }));
    conversationSummary = data.session.summary || null;
    sessionTokens = data.session.tokens || 0;

    // Restore settings
    if (data.session.model) modelSelect.value = data.session.model;
    if (data.session.temperature != null) {
      tempInput.value = data.session.temperature;
      tempValue.textContent = data.session.temperature;
    }
    if (data.session.top_k != null) topKInput.value = data.session.top_k;
    thinkEnabled = !!data.session.think;
    updateModelUI();
    updateTokenCounter();

    // Re-render chat
    chatMessages.innerHTML = "";
    if (!chatHistory.length) {
      chatMessages.innerHTML = '<div class="chat-empty">Ask a question to search your recordings and documents.</div>';
    } else {
      for (const msg of chatHistory) {
        if (msg.role === "user") {
          addUserMessage(msg.content);
        } else {
          clearEmptyState();
          const bubble = document.createElement("div");
          bubble.className = "chat-bubble chat-ai answer";
          bubble.innerHTML = renderMarkdown(msg.content);
          chatMessages.appendChild(bubble);
        }
      }
      scrollChat();
    }

    // Clear sources (ephemeral)
    sourcesEl.replaceChildren();
    sourcesEl.textContent = "No results yet.";
    sourcesEl.classList.add("empty");
    setStatus("Ready");
    renderSessionList();
  } catch { /* ignore */ }
}

async function deleteSession(sessionId) {
  try {
    await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
  } catch { /* ignore */ }
  if (sessionId === currentSessionId) {
    currentSessionId = null;
    chatHistory = [];
    conversationSummary = null;
    sessionTokens = 0;
    chatMessages.innerHTML = '<div class="chat-empty">Ask a question to search your recordings and documents.</div>';
    sourcesEl.replaceChildren();
    sourcesEl.textContent = "No results yet.";
    sourcesEl.classList.add("empty");
    setStatus("Ready");
    updateTokenCounter();
  }
  await loadSessions();
}

async function persistExchange(query, answer) {
  try {
    // Auto-create session on first message
    if (!currentSessionId) {
      const title = query.length > 60 ? query.slice(0, 57) + "..." : query;
      const resp = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          model: modelSelect.value || null,
          temperature: Number.parseFloat(tempInput.value) || 0.3,
          top_k: Number.parseInt(topKInput.value, 10) || 7,
          think: thinkEnabled,
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        currentSessionId = data.session.id;
      }
    }
    if (!currentSessionId) return;

    // Save both messages
    await fetch(`/api/sessions/${currentSessionId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role: "user", content: query }),
    });
    await fetch(`/api/sessions/${currentSessionId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role: "assistant", content: answer }),
    });

    // Update token count
    await fetch(`/api/sessions/${currentSessionId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tokens: sessionTokens }),
    });

    // Refresh sidebar
    await loadSessions();
  } catch { /* Non-critical — don't break chat flow */ }
}

function saveSessionSettings() {
  if (!currentSessionId) return;
  fetch(`/api/sessions/${currentSessionId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: modelSelect.value || null,
      temperature: Number.parseFloat(tempInput.value) || 0.3,
      top_k: Number.parseInt(topKInput.value, 10) || 7,
      think: thinkEnabled,
    }),
  }).catch(() => {});
}

// Auto-save settings on change
modelSelect.addEventListener("change", () => { updateModelUI(); saveSessionSettings(); });
tempInput.addEventListener("change", saveSessionSettings);
topKInput.addEventListener("change", saveSessionSettings);

document.getElementById("btn-new-chat").addEventListener("click", () => {
  currentSessionId = null;
  clearChat();
  renderSessionList();
});

/* ── Context compaction ────────────────────────────────────── */

function addSystemNotice(text) {
  clearEmptyState();
  const notice = document.createElement("div");
  notice.className = "chat-notice";
  notice.textContent = text;
  chatMessages.appendChild(notice);
  scrollChat();
}

async function compactHistory() {
  const model = modelSelect.value;
  const ctxLen = modelContextLengths[model] || 0;
  // Need more than COMPACT_KEEP_TURNS pairs to have something to compact
  if (!ctxLen || chatHistory.length < (COMPACT_KEEP_TURNS + 1) * 2) return false;

  const keepCount = COMPACT_KEEP_TURNS * 2; // pairs → individual messages
  const oldHistory = chatHistory.slice(0, -keepCount);
  const recentHistory = chatHistory.slice(-keepCount);

  // If we already have a summary, include it as context for the new summary
  const toSummarize = conversationSummary
    ? [{ role: "assistant", content: `Previous context: ${conversationSummary}` }, ...oldHistory]
    : oldHistory;

  setStatus("Compacting conversation...");

  try {
    const resp = await fetch("/api/compact", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ history: toSummarize, model: model || null }),
    });

    if (!resp.ok) throw new Error("Compaction failed");
    const data = await resp.json();

    conversationSummary = data.summary;
    chatHistory = recentHistory;

    // Persist compaction to session
    if (currentSessionId) {
      fetch(`/api/sessions/${currentSessionId}/compact`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          summary: conversationSummary,
          messages: chatHistory,
          tokens: sessionTokens,
        }),
      }).catch(() => {});
    }

    addSystemNotice("Earlier conversation summarized to save context.");
    setStatus("Ready");
    return true;
  } catch {
    setStatus("Compaction failed — consider clearing chat.");
    return false;
  }
}

/* ── Source cards ──────────────────────────────────────────── */

function renderSources(results) {
  sourcesEl.replaceChildren();

  if (!results.length) {
    sourcesEl.textContent = "No results found.";
    sourcesEl.classList.add("empty");
    return;
  }

  sourcesEl.classList.remove("empty");

  for (const result of results) {
    const node = resultTemplate.content.cloneNode(true);
    node.querySelector(".source-pill").textContent = result.source_type;
    const dateEl = node.querySelector(".source-date");
    if (result.created_date) {
      dateEl.textContent = result.created_date;
    } else {
      dateEl.style.display = "none";
    }
    node.querySelector(".source-distance").textContent = `distance ${result.distance.toFixed(4)}`;
    node.querySelector(".source-title").textContent = result.source;
    node.querySelector(".source-text").textContent = result.text;
    sourcesEl.appendChild(node);
  }
}

/* ── SSE Streaming Chat ──────────────────────────────────── */

async function runSearch(event) {
  event.preventDefault();

  if (controller) {
    controller.abort();
    controller = null;
  }

  const query = queryInput.value.trim();
  if (!query) {
    setStatus("Enter a question first.");
    queryInput.focus();
    return;
  }

  const topK = Number.parseInt(topKInput.value, 10) || 7;
  const temperature = Number.parseFloat(tempInput.value) || 0.3;
  // Add user message to chat
  addUserMessage(query);
  queryInput.value = "";

  // Create AI bubble for streaming
  const aiBubble = addAIMessage();

  controller = new AbortController();
  submitButton.disabled = true;
  isStreaming = true;
  setStatus("Retrieving relevant chunks...");

  let answerText = "";
  let chunkCount = 0;

  // Build history to send (exclude the current query — backend adds it)
  const historyToSend = [...chatHistory];

  try {
    const response = await fetch("/api/search/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: topK,
        history: historyToSend,
        temperature,
        model: modelSelect.value || null,
        think: thinkEnabled || null,
        summary: conversationSummary || null,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || "Request failed.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;

        let msg;
        try {
          msg = JSON.parse(raw);
        } catch {
          continue;
        }

        if (msg.type === "sources") {
          chunkCount = msg.results.length;
          renderSources(msg.results);
          setStatus(`Retrieved ${chunkCount} chunk${chunkCount === 1 ? "" : "s"}. Generating answer...`);
        } else if (msg.type === "token") {
          answerText += msg.token;
          const visible = stripThinking(answerText);
          if (isThinking(answerText)) {
            aiBubble.innerHTML = '<div class="thinking-indicator"><span class="thinking-dot"></span> Thinking...</div>';
          } else if (visible) {
            aiBubble.innerHTML = renderMarkdown(visible);
          }
          scrollChat();
        } else if (msg.type === "error") {
          const err = new Error(msg.detail);
          if (msg.code === "context_overflow") err.code = "context_overflow";
          throw err;
        } else if (msg.type === "done") {
          const visible = stripThinking(answerText);
          if (visible) {
            aiBubble.innerHTML = renderMarkdown(visible);
          }
          // Update token counter from stats
          if (msg.prompt_tokens || msg.completion_tokens) {
            sessionTokens = (msg.prompt_tokens || 0) + (msg.completion_tokens || 0);
            updateTokenCounter();
          }
        }
      }
    }

    const cleanAnswer = stripThinking(answerText);
    if (!cleanAnswer) {
      aiBubble.textContent = "No answer generated.";
      aiBubble.classList.add("empty");
    }

    // Update chat history with this exchange (store clean answer, not thinking)
    chatHistory.push({ role: "user", content: query });
    chatHistory.push({ role: "assistant", content: cleanAnswer });

    // ── Session persistence ──
    await persistExchange(query, cleanAnswer);

    setStatus(`Completed. Retrieved ${chunkCount} chunk${chunkCount === 1 ? "" : "s"}.`);

    // Check if proactive compaction is needed
    const ctxLen = modelContextLengths[modelSelect.value] || 0;
    if (ctxLen && sessionTokens / ctxLen > COMPACT_THRESHOLD
        && chatHistory.length >= (COMPACT_KEEP_TURNS + 1) * 2) {
      await compactHistory();
    }
  } catch (error) {
    if (error.name === "AbortError") {
      setStatus("Search cancelled.");
      aiBubble.textContent = "Cancelled.";
      return;
    }
    // Context overflow — compact and let user retry
    if (error.code === "context_overflow") {
      aiBubble.remove();
      const userBubbles = chatMessages.querySelectorAll(".chat-user");
      if (userBubbles.length) userBubbles[userBubbles.length - 1].remove();
      queryInput.value = query;
      const ok = await compactHistory();
      setStatus(ok ? "Compacted — please re-submit your question." : "Context full. Please clear chat.");
      return;
    }
    aiBubble.textContent = error.message || "Search failed. Check Ollama and the vector database.";
    aiBubble.classList.add("empty");
    renderSources([]);
    setStatus(error.message);
  } finally {
    submitButton.disabled = false;
    isStreaming = false;
    controller = null;
  }
}

form.addEventListener("submit", runSearch);

// Enter to submit, Shift+Enter for newline
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

// Auto-resize textarea
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + "px";
});

/* ═══════════════════════════════════════════════════════════
   Pipeline Management
   ═══════════════════════════════════════════════════════════ */

const fileTableBody = document.getElementById("file-table-body");
const pipelineLog = document.getElementById("pipeline-log");
const uploadZone = document.getElementById("upload-zone");
const fileInput = document.getElementById("file-input");
const projectNameInput = document.getElementById("project-name");

const btnRefresh = document.getElementById("btn-refresh");
const btnTranscribe = document.getElementById("btn-transcribe");
const btnExtract = document.getElementById("btn-extract");
const btnNotes = document.getElementById("btn-notes");
const btnEmbed = document.getElementById("btn-embed");
const btnRunAll = document.getElementById("btn-run-all");

let pipelineController = null;
let allFiles = [];
let activeFolder = null; // null = "All"

const folderTabsEl = document.getElementById("folder-tabs");

function topLevelFolder(project) {
  if (!project) return "";
  const slash = project.indexOf("/");
  return slash === -1 ? project : project.slice(0, slash);
}

function renderFolderTabs(files) {
  folderTabsEl.innerHTML = "";

  const counts = new Map();
  for (const f of files) {
    const folder = topLevelFolder(f.project);
    counts.set(folder, (counts.get(folder) || 0) + 1);
  }

  const folders = [...counts.keys()].sort((a, b) => {
    if (a === "") return 1;
    if (b === "") return -1;
    return a.localeCompare(b);
  });

  // "All" tab
  const allBtn = document.createElement("button");
  allBtn.className = "sub-tab-btn" + (activeFolder === null ? " active" : "");
  allBtn.textContent = `All (${files.length})`;
  allBtn.addEventListener("click", () => {
    activeFolder = null;
    setActiveSubTab(allBtn);
    renderFileTable(allFiles);
  });
  folderTabsEl.appendChild(allBtn);

  for (const folder of folders) {
    const btn = document.createElement("button");
    const label = folder || "Root";
    btn.className = "sub-tab-btn" + (activeFolder === folder ? " active" : "");
    btn.textContent = `${label} (${counts.get(folder)})`;
    btn.addEventListener("click", () => {
      activeFolder = folder;
      setActiveSubTab(btn);
      renderFileTable(allFiles.filter(f => topLevelFolder(f.project) === folder));
    });
    folderTabsEl.appendChild(btn);
  }
}

function setActiveSubTab(activeBtn) {
  folderTabsEl.querySelectorAll(".sub-tab-btn").forEach(b => b.classList.remove("active"));
  activeBtn.classList.add("active");
}

/* ── Tab switching ────────────────────────────────────────── */

document.querySelector(".tab-bar").addEventListener("click", (e) => {
  const btn = e.target.closest(".tab-btn");
  if (!btn) return;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
});

/* ── File table ───────────────────────────────────────────── */

async function refreshFiles() {
  try {
    const resp = await fetch("/api/files");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    allFiles = data.files;
    renderFolderTabs(allFiles);
    const filtered = activeFolder === null
      ? allFiles
      : allFiles.filter(f => topLevelFolder(f.project) === activeFolder);
    renderFileTable(filtered);
  } catch (e) {
    fileTableBody.innerHTML = `<tr><td colspan="7" class="empty">Failed to load: ${e.message}</td></tr>`;
  }
}

function statusCell(value) {
  if (value === null || value === undefined) return '<span class="status-na">n/a</span>';
  return value
    ? '<span class="status-done">&#10003;</span>'
    : '<span class="status-pending">&#8212;</span>';
}

function renderFileTable(files) {
  fileTableBody.innerHTML = "";
  if (!files.length) {
    fileTableBody.innerHTML = '<tr><td colspan="7" class="empty">No files found. Upload recordings or documents above.</td></tr>';
    return;
  }
  for (const f of files) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${f.project}</td>
      <td class="file-name-cell">${f.name}</td>
      <td><span class="type-pill type-${f.file_type}">${f.file_type}</span></td>
      <td>${statusCell(f.has_transcribed)}</td>
      <td>${statusCell(f.has_extracted)}</td>
      <td>${statusCell(f.has_notes)}</td>
      <td>${statusCell(f.is_embedded)}</td>`;
    fileTableBody.appendChild(tr);
  }
}

/* ── Upload ───────────────────────────────────────────────── */

async function uploadFiles(fileList) {
  const project = projectNameInput.value.trim();
  if (!project) {
    appendLog("error", "Enter a project folder name before uploading.");
    projectNameInput.focus();
    return;
  }
  for (const file of fileList) {
    appendLog("info", `Uploading ${file.name}...`);
    const body = new FormData();
    body.append("file", file);
    body.append("project", project);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body });
      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || "Upload failed.");
      }
      appendLog("success", `Uploaded ${file.name}`);
    } catch (e) {
      appendLog("error", `Failed: ${file.name} — ${e.message}`);
    }
  }
  refreshFiles();
}

fileInput.addEventListener("change", (e) => {
  uploadFiles(e.target.files);
  fileInput.value = "";
});

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("drag-over");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  uploadFiles(e.dataTransfer.files);
});

/* ── Pipeline execution (SSE consumer) ────────────────────── */

function appendLog(level, message) {
  const line = document.createElement("div");
  line.className = `log-line log-${level}`;
  line.textContent = message;
  pipelineLog.appendChild(line);
  pipelineLog.scrollTop = pipelineLog.scrollHeight;
}

function clearLog() {
  pipelineLog.replaceChildren();
}

const pipelineButtons = () => [btnTranscribe, btnExtract, btnNotes, btnEmbed, btnRunAll];

function setPipelineButtons(disabled) {
  for (const btn of pipelineButtons()) btn.disabled = disabled;
}

async function runPipeline(step) {
  if (pipelineController) {
    pipelineController.abort();
    pipelineController = null;
  }

  clearLog();
  pipelineController = new AbortController();
  setPipelineButtons(true);
  appendLog("info", `Starting ${step}...`);

  try {
    const resp = await fetch(`/api/pipeline/${step}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
      signal: pipelineController.signal,
    });

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || "Pipeline request failed.");
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;

        let msg;
        try { msg = JSON.parse(raw); } catch { continue; }

        if (msg.type === "ping") {
          continue;
        } else if (msg.type === "error") {
          appendLog("error", msg.detail);
        } else if (msg.type === "done") {
          appendLog("success", "Pipeline completed.");
        } else if (msg.status === "loading_model") {
          appendLog("info", `Loading ${msg.step} model...`);
        } else if (msg.status === "processing") {
          appendLog("info", `[${msg.current}/${msg.total}] Processing: ${msg.file}`);
        } else if (msg.status === "generating") {
          const lastLine = pipelineLog.lastElementChild;
          if (lastLine && lastLine.dataset.generating === msg.file) {
            lastLine.textContent = `[${msg.current}/${msg.total}] Generating: ${msg.file} (${msg.tokens} tokens)`;
          } else {
            const line = document.createElement("div");
            line.className = "log-line log-info";
            line.dataset.generating = msg.file;
            line.textContent = `[${msg.current}/${msg.total}] Generating: ${msg.file} (${msg.tokens} tokens)`;
            pipelineLog.appendChild(line);
            pipelineLog.scrollTop = pipelineLog.scrollHeight;
          }
        } else if (msg.status === "completed") {
          appendLog("success", `[${msg.current}/${msg.total}] Done: ${msg.file}`);
        } else if (msg.status === "done") {
          appendLog("success", `${msg.step}: ${msg.processed} file${msg.processed === 1 ? "" : "s"} processed.`);
        } else if (msg.status === "scanning") {
          appendLog("info", `${msg.step}: scanning files...`);
        } else if (msg.status === "skipped") {
          appendLog("info", `${msg.step}: everything up to date.`);
        } else if (msg.status === "failed") {
          appendLog("error", `Failed to process: ${msg.file}`);
        } else if (msg.status === "error") {
          appendLog("error", `${msg.step}: ${msg.detail}`);
        }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") {
      appendLog("info", "Pipeline cancelled.");
      return;
    }
    appendLog("error", e.message);
  } finally {
    setPipelineButtons(false);
    pipelineController = null;
    refreshFiles();
  }
}

btnRefresh.addEventListener("click", refreshFiles);
btnTranscribe.addEventListener("click", () => runPipeline("transcribe"));
btnExtract.addEventListener("click", () => runPipeline("extract"));
btnNotes.addEventListener("click", () => runPipeline("notes"));
btnEmbed.addEventListener("click", () => runPipeline("embed"));
btnRunAll.addEventListener("click", () => runPipeline("all"));

// Load file table and sessions on startup
refreshFiles();
loadSessions();
