let token = localStorage.getItem("searchAgentToken") || "";
let currentNode = null;
let latestWorkspace = null;
let latestStats = null;
let pendingFiles = [];
let llmDefaultApplied = false;
let chatHistory = [];
let sessions = [];
let currentSessionId = localStorage.getItem("searchAgentSessionId") || "default";
let workspaceRootValue = "";
const treeExpanded = new Set([""]);
let workspaceRevision = 0;
let treeLoadRevision = 0;
const localProcesses = new Map();
let latestJobs = [];
let processPollTimer = null;
let processCenterOpen = false;
let processCenterDragSuppressClick = false;
const themeStorageKey = "searchAgentTheme";
const defaultTheme = "gradient-white";
const availableThemes = new Set(["blue-white", "pink-white", "purple-white", "mint-white", "peach-white", "gradient-white"]);
let uiConfigSaveTimer = null;
let pendingUiConfigPatch = {};

const $ = id => document.getElementById(id);

function normalizeTheme(theme) {
  if (theme === "quad-white") return "blue-white";
  return availableThemes.has(theme) ? theme : defaultTheme;
}

function applyTheme(theme, options = {}) {
  const normalized = normalizeTheme(theme);
  document.body.dataset.theme = normalized;
  localStorage.setItem(themeStorageKey, normalized);
  document.querySelectorAll('input[name="uiTheme"]').forEach(input => {
    input.checked = input.value === normalized;
  });
  if (options.persist) scheduleUiConfigSave({ theme: normalized });
}

function initThemeControls() {
  applyTheme(localStorage.getItem(themeStorageKey) || defaultTheme);
  document.querySelectorAll('input[name="uiTheme"]').forEach(input => {
    input.addEventListener("change", () => applyTheme(input.value, { persist: true }));
  });
}

async function loadUiConfig() {
  if (!token) return;
  try {
    const data = await api("/api/config/ui");
    const ui = data.ui || {};
    if (ui.theme) applyTheme(ui.theme);
    if (ui.files_panel_width) applyFilesPanelWidth(ui.files_panel_width, { persist: false });
    if (ui.process_center?.left != null && ui.process_center?.top != null) {
      applyProcessCenterPosition(ui.process_center);
      localStorage.setItem("searchAgentProcessCenterPosition", JSON.stringify(ui.process_center));
    }
  } catch (_err) {
    // Keep browser-local preferences as a fallback until the API is connected.
  }
}

function scheduleUiConfigSave(patch) {
  if (!token) return;
  pendingUiConfigPatch = mergePlainObjects(pendingUiConfigPatch, patch || {});
  clearTimeout(uiConfigSaveTimer);
  uiConfigSaveTimer = setTimeout(() => {
    const payload = pendingUiConfigPatch;
    pendingUiConfigPatch = {};
    saveUiConfig(payload);
  }, 180);
}

async function saveUiConfig(patch) {
  if (!token) return;
  try {
    await api("/api/config/ui", { method: "PUT", body: JSON.stringify(patch) });
  } catch (_err) {
    // Browser-local state is already saved; config persistence can retry on the next change.
  }
}

function mergePlainObjects(base, patch) {
  const result = { ...(base || {}) };
  for (const [key, value] of Object.entries(patch || {})) {
    if (value && typeof value === "object" && !Array.isArray(value) && result[key] && typeof result[key] === "object") {
      result[key] = mergePlainObjects(result[key], value);
    } else {
      result[key] = value;
    }
  }
  return result;
}

function headers() {
  const h = { "Content-Type": "application/json" };
  if (token) h.Authorization = `Bearer ${token}`;
  return h;
}

async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: { ...headers(), ...(options.headers || {}) } });
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch (_err) {
    data = { detail: text || res.statusText };
  }
  if (!res.ok) throw new Error(data.detail || data.error || text || res.statusText);
  setConnection("ok", "已连接");
  return data;
}

function setConnection(kind, text) {
  const el = $("connectionState");
  el.className = `status-pill ${kind}`;
  el.textContent = text;
}

function showJson(el, value) {
  el.classList.remove("error-text");
  el.textContent = JSON.stringify(value, null, 2);
}

function showError(el, err) {
  setConnection("error", "请求失败");
  el.className = "error-text";
  el.textContent = String(err.message || err);
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[ch]));
}

function brief(value, max = 360) {
  const text = String(value || "").replace(/\s+/g, " ").trim();
  return text.length > max ? `${text.slice(0, max - 1)}...` : text;
}

function currentWorkspaceRoot() {
  return workspaceRootValue.trim();
}

function syncWorkspaceRootControls(workspace) {
  workspaceRootValue = String(workspace?.current_root || workspace?.source_root || workspace?.files_root || "");
  if ($("workspaceRootPath")) $("workspaceRootPath").value = workspaceRootValue;
  renderWorkspaceRootPreview(workspace);
  renderWorkspaceRootShortcuts(workspace);
}

function renderWorkspaceRootPreview(workspace = latestWorkspace) {
  const root = currentWorkspaceRoot();
  const normalized = workspace?.normalized_root || "";
  const text = root
    ? `当前根目录：${root}。镜像库：${normalized || "尚未读取"}。切换根目录会改变聊天、检索、文件树、同步和索引的工作区。`
    : "尚未读取当前根目录。";
  if ($("workspaceRootPreview")) $("workspaceRootPreview").textContent = text;
}

function renderWorkspaceRootShortcuts(workspace = latestWorkspace) {
  const box = $("workspaceRootShortcuts");
  if (!box) return;
  box.innerHTML = "";
  const roots = uniqueRoots(workspace?.roots || []);
  if (!roots.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state compact-empty";
    empty.textContent = "暂无快捷目录。切换到新根目录后会自动加入这里。";
    box.appendChild(empty);
    return;
  }
  const current = String(workspace?.current_root || workspace?.source_root || workspace?.files_root || "");
  roots.forEach((root, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `root-shortcut ${samePath(root, current) ? "active" : ""}`;
    button.title = root;
    const label = document.createElement("span");
    label.textContent = index === 0 ? "首个" : "快捷";
    const name = document.createElement("strong");
    name.textContent = shortRootName(root);
    button.appendChild(label);
    button.appendChild(name);
    button.onclick = async () => {
      $("workspaceRootPath").value = root;
      await applyWorkspaceRoot();
    };
    box.appendChild(button);
  });
}

function uniqueRoots(roots) {
  const seen = new Set();
  const result = [];
  for (const item of roots || []) {
    const value = String(item || "").trim();
    if (!value) continue;
    const key = value.replaceAll("\\", "/").toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(value);
  }
  return result;
}

function samePath(a, b) {
  return String(a || "").replaceAll("\\", "/").toLowerCase() === String(b || "").replaceAll("\\", "/").toLowerCase();
}

function shortRootName(root) {
  const parts = String(root || "").split(/[\\/]+/).filter(Boolean);
  if (parts.length >= 2) return `${parts.at(-2)}\\${parts.at(-1)}`;
  return parts.at(-1) || root;
}

async function applyWorkspaceRoot() {
  const root = $("workspaceRootPath").value.trim();
  if (!root) return;
  const updated = await api("/api/workspace/root", {
    method: "PUT",
    body: JSON.stringify({ source_root: root })
  });
  latestWorkspace = updated;
  syncWorkspaceRootControls(updated);
  workspaceRevision += 1;
  currentNode = null;
  closeNodeDetail();
  treeExpanded.clear();
  treeExpanded.add("");
  await loadTree();
  refreshDashboard();
  if ($("autoSyncWorkspaceRoot")?.checked) {
    await submitJob("sync", { llm_normalize: $("autoSyncWorkspaceRootLlm")?.checked || false });
    await Promise.all([refreshDashboard(), loadTree()]);
  }
}

async function resetWorkspaceRoot() {
  const fallback = uniqueRoots(latestWorkspace?.roots || [])[0] || latestWorkspace?.default_source_root || latestWorkspace?.files_root || "";
  if (!fallback) return;
  $("workspaceRootPath").value = fallback;
  await applyWorkspaceRoot();
}

function openFilesPanel() {
  const panel = $("filesPanel");
  panel.classList.add("open");
  panel.setAttribute("aria-hidden", "false");
  document.body.classList.add("files-panel-open");
  renderWorkspaceRootPreview();
  loadTree();
}

function closeFilesPanel() {
  const panel = $("filesPanel");
  panel.classList.remove("open");
  panel.setAttribute("aria-hidden", "true");
  document.body.classList.remove("files-panel-open");
}

function openNodeDetail() {
  $("nodeDetailModal").classList.add("open");
  $("nodeDetailModal").setAttribute("aria-hidden", "false");
  $("nodeDetailBackdrop").hidden = false;
}

function closeNodeDetail() {
  $("nodeDetailModal").classList.remove("open");
  $("nodeDetailModal").setAttribute("aria-hidden", "true");
  $("nodeDetailBackdrop").hidden = true;
}

function openOverviewDrawer() {
  closeSettingsDrawer();
  const drawer = $("overviewDrawer");
  const backdrop = $("overviewBackdrop");
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  backdrop.hidden = false;
  document.body.classList.add("settings-open");
  refreshDashboard();
}

function closeOverviewDrawer() {
  const drawer = $("overviewDrawer");
  const backdrop = $("overviewBackdrop");
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  backdrop.hidden = true;
  document.body.classList.remove("settings-open");
}

function openSettingsDrawer() {
  closeOverviewDrawer();
  const drawer = $("settingsDrawer");
  const backdrop = $("settingsBackdrop");
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  backdrop.hidden = false;
  document.body.classList.add("settings-open");
  refreshSettings();
}

function closeSettingsDrawer() {
  const drawer = $("settingsDrawer");
  const backdrop = $("settingsBackdrop");
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  backdrop.hidden = true;
  document.body.classList.remove("settings-open");
}

function renderChips(items, extraClass = "") {
  return (items || []).slice(0, 8).map(item => `<span class="chip ${extraClass}">${escapeHtml(item)}</span>`).join("");
}

function sessionLabel(session) {
  return String(session?.title || "新会话").trim() || "新会话";
}

function renderSessions() {
  const target = $("sessionList");
  if (!target) return;
  if (!sessions.length) {
    target.innerHTML = `
      <button class="session-item active" type="button" data-session-id="default">
        <span class="session-title">默认会话</span>
        <small>暂无本地上下文</small>
      </button>
    `;
    currentSessionId = "default";
    $("pageTitle").textContent = "默认会话";
    return;
  }
  if (!sessions.some(item => item.session_id === currentSessionId)) {
    currentSessionId = sessions[0].session_id || "default";
    localStorage.setItem("searchAgentSessionId", currentSessionId);
  }
  target.innerHTML = sessions.map(session => {
    const id = escapeHtml(session.session_id || "default");
    const title = escapeHtml(sessionLabel(session));
    const count = Number(session.message_count || 0);
    const preview = escapeHtml(brief(session.last_message || (count ? `${count} 条上下文` : "暂无上下文"), 42));
    return `
      <button class="session-item ${session.session_id === currentSessionId ? "active" : ""}" type="button" data-session-id="${id}" title="${title}">
        <span class="session-title">${title}</span>
        <small>${count ? `${count} 条上下文 · ${preview}` : "暂无上下文"}</small>
      </button>
    `;
  }).join("");
  target.querySelectorAll(".session-item").forEach(item => {
    item.addEventListener("click", () => selectSession(item.dataset.sessionId || "default"));
  });
  const active = sessions.find(item => item.session_id === currentSessionId);
  $("pageEyebrow").textContent = "当前会话";
  $("pageTitle").textContent = sessionLabel(active);
}

async function loadSessions() {
  try {
    const data = await api("/api/sessions");
    sessions = Array.isArray(data.items) ? data.items : [];
    renderSessions();
    await loadSessionContext(currentSessionId);
  } catch (_err) {
    renderSessions();
  }
}

async function createSession() {
  try {
    const session = await api("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ title: "新会话" })
    });
    sessions = [session, ...sessions.filter(item => item.session_id !== session.session_id)];
    await selectSession(session.session_id || "default", { skipFetchSessions: true });
  } catch (err) {
    showError($("answerOutput"), err);
  }
}

async function selectSession(sessionId) {
  currentSessionId = sessionId || "default";
  localStorage.setItem("searchAgentSessionId", currentSessionId);
  renderSessions();
  await loadSessionContext(currentSessionId);
}

async function loadSessionContext(sessionId = currentSessionId) {
  const items = await loadRecentContext(8, sessionId);
  chatHistory = mergeChatContext(items, []);
  renderChatTranscript(chatHistory);
  const active = sessions.find(item => item.session_id === currentSessionId);
  $("pageTitle").textContent = sessionLabel(active);
  $("answerMeta").textContent = items.length ? `已读取 ${items.length} 条上文` : "新会话";
}

function renderChatTranscript(items) {
  const out = $("answerOutput");
  out.className = "answer-box";
  if (!items.length) {
    out.classList.add("muted", "chat-empty");
    out.textContent = "这个会话还没有消息。输入一句话，Agent 会判断是存储、检索、问答还是返回文件位置。";
    return;
  }
  out.innerHTML = `<div class="chat-transcript">${
    items.map(item => `
      <div class="chat-message ${escapeHtml(item.role || "user")}">
        <strong>${item.role === "assistant" ? "Agent" : item.role === "system" ? "系统" : "你"}</strong>
        <p>${escapeHtml(displayChatContent(item))}</p>
      </div>
    `).join("")
  }</div>`;
}

function displayChatContent(item) {
  const content = String(item?.content || "");
  if (item?.role === "assistant" && looksLikeToolProtocolText(content)) {
    return "工具调用已收起到证据链中。";
  }
  return content;
}

function looksLikeToolProtocolText(content) {
  const text = String(content || "").trim();
  if (!text) return false;
  let raw = text;
  const fenced = raw.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenced) raw = fenced[1].trim();
  if (!raw.startsWith("{")) return false;
  try {
    const parsed = JSON.parse(raw);
    return Boolean(
      parsed &&
      typeof parsed === "object" &&
      (
        parsed.needs_tools === true ||
        Array.isArray(parsed.tool_requests) ||
        Array.isArray(parsed.tools) ||
        typeof parsed.tool === "string"
      )
    );
  } catch (_err) {
    return false;
  }
}

function resizeQuestionBox() {
  const box = $("question");
  if (!box) return;
  box.style.height = "auto";
  box.style.height = `${Math.max(42, box.scrollHeight)}px`;
}

async function refreshDashboard() {
  const out = $("dashboardOutput");
  try {
    const [workspace, stats, jobs] = await Promise.all([api("/api/workspace"), api("/api/stats"), api("/api/jobs")]);
    latestWorkspace = workspace;
    latestStats = stats;
    latestJobs = jobs.jobs || [];
    syncWorkspaceRootControls(workspace);
    renderMetrics(stats, jobs);
    renderWorkspace(workspace, stats);
    renderRecentJobs(jobs.jobs || []);
    renderProcessCenter();
    showJson(out, { workspace, stats, recent_jobs: (jobs.jobs || []).slice(0, 5) });
    await applyLlmDefault();
    await loadUiConfig();
  } catch (err) {
    setConnection(err.message && err.message.includes("Authorization") ? "warn" : "error", "需要令牌");
    renderEmpty($("metrics"), "输入 API Token 后连接工作区。");
    showError(out, err);
  }
}

async function applyLlmDefault() {
  if (llmDefaultApplied) return;
  try {
    const config = await api("/api/config/model");
    const enabled = Boolean(config.deepseek?.api_key_configured);
    const normalizeEnabled = Boolean(config.vision?.api_key_configured || config.deepseek?.api_key_configured);
    $("askUseLlm").checked = enabled;
    if ($("syncLlm")) $("syncLlm").checked = normalizeEnabled;
    if ($("autoSyncWorkspaceRootLlm")) $("autoSyncWorkspaceRootLlm").checked = normalizeEnabled;
    if ($("resyncNodeLlm")) $("resyncNodeLlm").checked = normalizeEnabled;
    $("askUseLlmLabel").textContent = enabled ? "LLM 已启用" : "LLM 未配置";
    if ($("askUseWeb")) {
      $("askUseWeb").checked = Boolean(config.web_search?.enabled);
      $("askUseWebLabel").textContent = "智能搜索";
    }
    llmDefaultApplied = true;
  } catch (_err) {
    $("askUseLlmLabel").textContent = "LLM";
    if ($("askUseWebLabel")) $("askUseWebLabel").textContent = "智能搜索";
  }
}

function renderMetrics(stats, jobs) {
  const usage = stats.token_usage || {};
  const byTask = usage.by_task || {};
  const byTaskModel = usage.by_task_model || {};
  const qaUsage = byTask.qa || {};
  const normalizationUsage = byTask.normalization || {};
  const normalizationModels = Object.entries(byTaskModel.normalization || {})
    .sort((a, b) => Number((b[1] || {}).total_tokens || 0) - Number((a[1] || {}).total_tokens || 0))
    .slice(0, 4);
  const items = [
    ["data/files 文件", stats.source_file_count, "files"],
    ["镜像文件", stats.normalized_file_count, "normalized"],
    ["证据块", stats.chunk_count, "chunks"],
    ["后台任务", jobs.count, "jobs"],
    ["问答 Token", qaUsage.total_tokens || 0, `${qaUsage.calls || 0} calls`],
    ["归一化 Token", normalizationUsage.total_tokens || 0, `${normalizationUsage.calls || 0} calls`],
    ...normalizationModels.map(([model, bucket]) => [
      `归一化 · ${model}`,
      (bucket || {}).total_tokens || 0,
      `${(bucket || {}).calls || 0} calls`
    ])
  ];
  $("metrics").innerHTML = items.map(([label, value, tag]) => `
    <div class="metric">
      <b>${escapeHtml(String(tag))}</b>
      <strong>${Number(value || 0).toLocaleString()}</strong>
      <span>${escapeHtml(String(label))}</span>
    </div>
  `).join("");
}
function renderWorkspace(workspace, stats) {
  const roots = uniqueRoots(workspace.roots || []);
  const rows = [
    ["当前根目录", workspace.current_root || workspace.source_root],
    ["快捷切换目录", `${roots.length} 个`],
    ["data 数据根目录", workspace.data_root || "自定义分离目录"],
    ["镜像库", workspace.normalized_root],
    ["环境文件", workspace.env_file || "未配置"],
    ["索引状态", stats.index_exists ? "index.sqlite 已存在" : "尚未建立索引"],
    ["访问保护", workspace.token_enabled ? "已启用 Token" : "本地无 Token"]
  ];
  $("workspaceSummary").innerHTML = rows.map(([label, value]) => `
    <div class="summary-row"><span>${escapeHtml(label)}</span><code>${escapeHtml(value)}</code></div>
  `).join("");
}

function renderRecentJobs(jobs) {
  if (!jobs.length) {
    renderEmpty($("recentJobs"), "暂无任务。");
    return;
  }
  $("recentJobs").innerHTML = jobs.slice(0, 4).map(job => jobCard(job)).join("");
}

function jobCard(job) {
  const statusClass = job.status === "completed" ? "chip" : job.status === "failed" ? "chip amber" : "chip blue";
  return `
    <div class="job-card">
      <header>
        <h4>${escapeHtml(job.type)} · ${escapeHtml(job.job_id.slice(0, 8))}</h4>
        <span class="${statusClass}">${escapeHtml(job.status)}</span>
      </header>
      <div class="chip-row">
        <span class="chip gray">创建 ${escapeHtml(job.created_at || "-")}</span>
      </div>
    </div>
  `;
}

function renderEmpty(el, text) {
  el.innerHTML = `<div class="empty-state">${escapeHtml(text)}</div>`;
}

function renderUploadStatus(items) {
  const target = $("uploadStatus");
  renderStatusList(target, items);
}

function renderFileUploadStatus(items) {
  const target = $("fileUploadStatus");
  renderStatusList(target, items);
}

function renderStatusList(target, items) {
  if (!target) return;
  if (!items.length) {
    target.innerHTML = "";
    return;
  }
  target.innerHTML = items.map(item => `
    <div class="upload-item">
      <span>${escapeHtml(item.label)}</span>
      <code>${escapeHtml(item.detail || "")}</code>
    </div>
  `).join("");
}

async function submitJob(type, options = {}) {
  const job = await api("/api/jobs", { method: "POST", body: JSON.stringify({ type, options }) });
  latestJobs = [job, ...latestJobs.filter(item => item.job_id !== job.job_id)];
  renderProcessCenter();
  startProcessPolling();
  return job;
}

function startLocalProcess(type, title, detail = "") {
  const id = `${type}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  localProcesses.set(id, {
    id,
    type,
    title,
    detail,
    status: "running",
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  });
  renderProcessCenter();
  return id;
}

function updateLocalProcess(id, detail, status = "running", extra = {}) {
  const item = localProcesses.get(id);
  if (!item) return;
  item.detail = detail || item.detail;
  item.status = status;
  if (extra.events) item.events = extra.events;
  if (extra.job_id) item.job_id = extra.job_id;
  item.updated_at = new Date().toISOString();
  renderProcessCenter();
}

function finishLocalProcess(id, detail = "", status = "completed") {
  updateLocalProcess(id, detail, status);
  window.setTimeout(() => {
    const item = localProcesses.get(id);
    if (item && item.status !== "running") {
      localProcesses.delete(id);
      renderProcessCenter();
    }
  }, 12000);
}

async function refreshProcessCenterData() {
  try {
    const data = await api("/api/jobs");
    latestJobs = data.jobs || [];
    renderProcessCenter();
    if (hasActiveProcesses()) startProcessPolling();
  } catch (_err) {
    renderProcessCenter();
  }
}

function startProcessPolling() {
  if (processPollTimer) return;
  processPollTimer = window.setInterval(async () => {
    await refreshProcessCenterData();
    if (!hasActiveProcesses()) {
      window.clearInterval(processPollTimer);
      processPollTimer = null;
    }
  }, 2500);
}

function hasActiveProcesses() {
  return [...localProcesses.values()].some(item => item.status === "running")
    || latestJobs.some(job => isActiveJob(job));
}

function isActiveJob(job) {
  return !["completed", "failed", "cancelled"].includes(String(job.status || ""));
}

function renderProcessCenter() {
  const bubble = $("processBubble");
  const list = $("processList");
  if (!bubble || !list) return;
  const locals = [...localProcesses.values()].sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
  const jobs = latestJobs.slice().sort((a, b) => String(b.created_at || "").localeCompare(String(a.created_at || "")));
  const activeCount = locals.filter(item => item.status === "running").length + jobs.filter(isActiveJob).length;
  $("processBubbleMeta").textContent = activeCount ? `${activeCount} 个进行中` : "空闲";
  bubble.classList.toggle("active", activeCount > 0);
  document.body.classList.toggle("process-active", activeCount > 0);

  const items = [
    ...locals.map(processCard),
    ...jobs.slice(0, 8).map(jobProcessCard),
  ];
  list.innerHTML = items.length ? items.join("") : `<div class="empty-state compact-empty">暂无进程。回答、同步、归一化和索引任务会显示在这里。</div>`;
}

function processCard(item) {
  const events = Array.isArray(item.events) ? item.events : [];
  return `
    <article class="process-card ${escapeHtml(item.status)}">
      <div class="process-card-head">
        <span class="process-type">${escapeHtml(processTypeLabel(item.type))}</span>
        <strong>${escapeHtml(item.title)}</strong>
        <span class="process-status">${escapeHtml(processStatusLabel(item.status))}</span>
      </div>
      <p>${escapeHtml(item.detail || "")}</p>
      ${events.length ? `<div class="process-events">${events.slice(-4).map(processEventPill).join("")}</div>` : ""}
      <small>${escapeHtml(formatTime(item.updated_at || item.created_at))}</small>
    </article>
  `;
}

function jobProcessCard(job) {
  const summary = stripHtml(jobSummary(job));
  const events = Array.isArray(job.events) ? job.events : [];
  return `
    <article class="process-card ${escapeHtml(job.status || "")}">
      <div class="process-card-head">
        <span class="process-type">${escapeHtml(processTypeLabel(job.type))}</span>
        <strong>${escapeHtml(job.type)} · ${escapeHtml(String(job.job_id || "").slice(0, 8))}</strong>
        <span class="process-status">${escapeHtml(processStatusLabel(job.status))}</span>
      </div>
      <p>${escapeHtml(summary || job.error || "等待任务输出。")}</p>
      ${events.length ? `<div class="process-events">${events.slice(-4).map(processEventPill).join("")}</div>` : ""}
      <small>${escapeHtml(formatTime(job.started_at || job.created_at))}</small>
    </article>
  `;
}

function processEventPill(event) {
  const call = event?.tool_call || {};
  const label = call.name ? actionLabel(call.name) : (event.summary || "阶段");
  return `<span>${escapeHtml(label)}</span>`;
}

function processTypeLabel(type) {
  return ({
    chat: "回答",
    sync: "归一化",
    index: "索引",
    benchmark: "测试",
  })[type] || type || "任务";
}

function processStatusLabel(status) {
  return ({
    running: "进行中",
    queued: "排队中",
    completed: "完成",
    failed: "失败",
    cancelled: "取消",
    cancel_requested: "取消中",
  })[status] || status || "未知";
}

function formatTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("zh-CN", { hour12: false });
}

function stripHtml(value) {
  const node = document.createElement("div");
  node.innerHTML = String(value || "");
  return node.textContent || "";
}

async function uploadFiles(fileList) {
  stageFiles(fileList);
}

function stageFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  pendingFiles.push(...files);
  renderUploadStatus(pendingFiles.map(file => ({
    label: `附件：${file.name}`,
    detail: `${file.size} bytes · 将随下一条消息一起发送`
  })));
  $("answerMeta").textContent = `已添加 ${pendingFiles.length} 个附件`;
}

async function preparePendingAttachments() {
  const files = pendingFiles.slice();
  if (!files.length) return [];
  const statuses = files.map(file => ({ label: `准备附件：${file.name}`, detail: `${file.size} bytes` }));
  renderUploadStatus(statuses);
  const attachments = [];
  for (let index = 0; index < files.length; index += 1) {
    const file = files[index];
    statuses[index] = { label: `正在读取：${file.name}`, detail: "生成聊天附件" };
    renderUploadStatus(statuses);
    try {
      const content = await fileToBase64(file);
      attachments.push({
        filename: file.name,
        content_base64: content,
        tags: ["chat_attachment"]
      });
      statuses[index] = { label: `已就绪：${file.name}`, detail: "等待随消息提交" };
    } catch (err) {
      statuses[index] = { label: `读取失败：${file.name}`, detail: err.message || String(err) };
    }
    renderUploadStatus(statuses);
  }
  return attachments;
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || "").split(",", 2)[1] || "");
    reader.onerror = () => reject(reader.error || new Error("读取文件失败"));
    reader.readAsDataURL(file);
  });
}

async function loadRecentContext(limit = 8, sessionId = currentSessionId) {
  try {
    const params = new URLSearchParams({ limit: String(limit), session_id: sessionId || "default" });
    const data = await api(`/api/context?${params.toString()}`);
    return Array.isArray(data.items) ? data.items : [];
  } catch (_err) {
    return [];
  }
}

function mergeChatContext(remoteItems, localItems) {
  const merged = [];
  const seen = new Set();
  for (const item of [...(remoteItems || []), ...(localItems || [])]) {
    const role = String(item?.role || "").toLowerCase();
    const content = String(item?.content || "").trim();
    if (!["user", "assistant", "system"].includes(role) || !content) continue;
    const key = `${role}\n${content}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const entry = { role, content };
    if (item.result && typeof item.result === "object") entry.result = item.result;
    if (item.action) entry.action = item.action;
    merged.push(entry);
  }
  return merged.slice(-8);
}

async function askQuestion() {
  const processId = startLocalProcess("chat", "回答中", "正在判断意图并准备工具调用。");
  const out = $("answerOutput");
  out.className = "answer-box chat-empty muted";
  out.textContent = "正在判断意图并调用工具...";
  $("answerMeta").textContent = "处理中";
  $("answerDetailSummary").textContent = "正在构建证据链";
  renderEmpty($("toolCallOutput"), "正在分流...");
  renderEmpty($("evidenceChainOutput"), "正在组织证据链...");
  try {
    updateLocalProcess(processId, pendingFiles.length ? `正在读取 ${pendingFiles.length} 个附件。` : "正在提交聊天请求。");
    const attachments = await preparePendingAttachments();
    const message = $("question").value.trim() || (attachments.length ? "请总结这些附件。" : "");
    $("question").value = "";
    resizeQuestionBox();
    renderChatTranscript([
      ...chatHistory,
      { role: "user", content: message },
      { role: "assistant", content: "正在判断意图并调用工具..." }
    ]);
    const recentContext = await loadRecentContext(8, currentSessionId);
    const requestHistory = mergeChatContext(recentContext, chatHistory.slice(-8));
    updateLocalProcess(processId, "后端正在分流意图并调用工具。");
    $("answerDetailPanel").open = true;
    const submitted = await api("/api/chat/jobs", {
      method: "POST",
      body: JSON.stringify({
        message,
        session_id: currentSessionId,
        use_llm: $("askUseLlm").checked,
        use_web_search: $("askUseWeb")?.checked || false,
        attachments,
        history: requestHistory
      })
    });
    latestJobs = [submitted, ...latestJobs.filter(item => item.job_id !== submitted.job_id)];
    renderToolProgress([
      {
        type: "stage",
        status: submitted.status || "queued",
        summary: "聊天任务已提交，正在等待后端执行。",
        created_at: submitted.created_at || new Date().toISOString()
      },
      ...(submitted.events || [])
    ], submitted.status || "queued");
    updateLocalProcess(processId, "聊天任务已提交，等待工具事件。", "running", { job_id: submitted.job_id, events: submitted.events || [] });
    renderProcessCenter();
    const job = await pollChatJob(submitted.job_id, processId);
    if (job.status !== "completed") {
      throw new Error(job.error || "聊天任务未完成。");
    }
    const data = job.result || {};
    if (attachments.length) {
      pendingFiles = [];
      $("fileInput").value = "";
      renderUploadStatus((data.attachments || []).map(item => ({
        label: `已随消息处理：${item.filename}`,
        detail: item.source_path
      })));
      await refreshDashboard();
    }
    const result = data.result || {};
    chatHistory.push({ role: "user", content: message });
    chatHistory.push({ role: "assistant", content: data.message || "", action: data.action, result });
    chatHistory = chatHistory.slice(-12);
    renderChatTranscript(chatHistory);
    if (data.context?.session) {
      const updated = data.context.session;
      sessions = [updated, ...sessions.filter(item => item.session_id !== updated.session_id)];
      renderSessions();
    } else {
      await loadSessions();
    }
    $("answerMeta").textContent = `${actionLabel(data.action)} · ${(result.citations || []).length} 条引用 · ${(result.hits || []).length} 条命中`;
    $("answerDetailSummary").textContent = answerDetailSummary(result);
    renderEvidenceChain(result.evidence_chain || {}, data.tool_calls || [], result.timing || {});
    renderToolCalls(data.tool_calls || [], data.action, result);
    renderCitations(result.citations || []);
    if ((result.files || []).length) {
      renderFileCandidates($("hitOutput"), result.files || []);
    } else {
      renderHits($("hitOutput"), result.hits || []);
    }
    finishLocalProcess(processId, `${actionLabel(data.action)}完成：${(result.citations || []).length} 条引用，${(result.hits || []).length} 条命中。`);
  } catch (err) {
    showError(out, err);
    finishLocalProcess(processId, err.message || String(err), "failed");
  }
}

async function pollChatJob(jobId, processId) {
  let lastEventCount = -1;
  for (;;) {
    const job = await api(`/api/chat/jobs/${encodeURIComponent(jobId)}`);
    latestJobs = [job, ...latestJobs.filter(item => item.job_id !== job.job_id)];
    const events = Array.isArray(job.events) ? job.events : [];
    const latestEvent = events.at(-1);
    const detail = latestEvent?.summary || job.error || processStatusLabel(job.status);
    updateLocalProcess(processId, detail, isActiveJob(job) ? "running" : job.status, { job_id: job.job_id, events });
    if (events.length !== lastEventCount) {
      lastEventCount = events.length;
      renderToolProgress(events, job.status);
      $("answerMeta").textContent = isActiveJob(job) ? `思考中 · ${events.length} 个事件` : processStatusLabel(job.status);
      $("answerDetailSummary").textContent = isActiveJob(job)
        ? `实时工具调用 · ${events.filter(item => item.type === "tool_call").length} 次`
        : `工具调用完成 · ${events.length} 个事件`;
    }
    if (!isActiveJob(job)) return job;
    await sleep(750);
  }
}

function sleep(ms) {
  return new Promise(resolve => window.setTimeout(resolve, ms));
}

function renderEvidenceChain(chain, toolCalls, timing = {}) {
  const target = $("evidenceChainOutput");
  const steps = chain.steps || [];
  const citations = chain.citations || [];
  const summary = chain.summary || "";
  const batchCall = (toolCalls || []).find(item => item.name === "collector_batch");
  const batch = batchCall?.result || {};
  if (!summary && !steps.length && !citations.length && !toolCalls.length) {
    renderEmpty(target, "暂无证据链。");
    return;
  }
  const stepHtml = steps.length
    ? steps.map(step => `
      <div class="chain-step">
        <span class="chip blue">#${escapeHtml(step.round ?? "-")}</span>
        <strong>${escapeHtml(step.label || actionLabel(step.name))}</strong>
        ${step.count !== undefined && step.count !== null ? `<span>${escapeHtml(step.count)} 项</span>` : ""}
      </div>
    `).join("")
    : `<div class="empty-state compact-empty">没有工具步骤。</div>`;
  const citationHtml = citations.length
    ? citations.map(item => `
      <div class="chain-citation">
        <code>${escapeHtml(item.source_path || "")}</code>
        <span>${escapeHtml(item.span || "")}</span>
        <p>${escapeHtml(brief(item.summary || "", 180))}</p>
      </div>
    `).join("")
    : `<div class="empty-state compact-empty">没有可引用证据。</div>`;
  const timingHtml = renderCollectorTiming(batch, timing);
  target.innerHTML = `
    <p class="chain-summary">${escapeHtml(summary)}</p>
    ${timingHtml}
    <div class="chain-grid">
      <section>
        <h4>工具链步骤</h4>
        <div class="chain-list">${stepHtml}</div>
      </section>
      <section>
        <h4>关键证据</h4>
        <div class="chain-list">${citationHtml}</div>
      </section>
    </div>
  `;
}

function answerDetailSummary(result) {
  const stepCount = (result.evidence_chain?.steps || []).length;
  const citationCount = (result.citations || []).length;
  const hitCount = (result.hits || []).length;
  const timing = result.timing || {};
  const batch = (result.tool_calls || []).find(item => item.name === "collector_batch")?.result;
  const totalMs = timing.request_total_ms ?? timing.agent_total_ms;
  const total = totalMs !== undefined ? ` · 总耗时 ${formatMs(totalMs)}` : "";
  const collection = batch?.elapsed_ms !== undefined ? ` · 收集 ${formatMs(batch.elapsed_ms)}` : "";
  const compose = timing.compose_ms !== undefined ? ` · 回答 ${formatMs(timing.compose_ms)}` : "";
  const llm = timing.llm_ms !== undefined ? ` · LLM ${formatMs(timing.llm_ms)}` : "";
  return `${stepCount} 个步骤 · ${citationCount} 条引用 · ${hitCount} 条命中${total}${collection}${compose}${llm}`;
}

function renderCollectorTiming(batch, timing = {}) {
  const collectors = Array.isArray(batch.collectors) ? batch.collectors : [];
  if (!collectors.length && timing.request_total_ms === undefined && timing.agent_total_ms === undefined) return "";
  const timingChips = [
    timing.request_total_ms !== undefined ? `<span class="chip blue">总耗时 ${formatMs(timing.request_total_ms)}</span>` : "",
    timing.agent_total_ms !== undefined ? `<span class="chip gray">Agent ${formatMs(timing.agent_total_ms)}</span>` : "",
    timing.collection_ms !== undefined ? `<span class="chip gray">收集 ${formatMs(timing.collection_ms)}</span>` : "",
    timing.file_read_ms !== undefined ? `<span class="chip gray">文件读取 ${formatMs(timing.file_read_ms)}</span>` : "",
    timing.compose_ms !== undefined ? `<span class="chip gray">回答 ${formatMs(timing.compose_ms)}</span>` : "",
    timing.planning_llm_ms !== undefined ? `<span class="chip gray">规划LLM ${formatMs(timing.planning_llm_ms)}</span>` : "",
    timing.compose_llm_ms !== undefined ? `<span class="chip gray">回答LLM ${formatMs(timing.compose_llm_ms)}</span>` : "",
    timing.llm_ms !== undefined ? `<span class="chip gray">LLM ${formatMs(timing.llm_ms)}</span>` : "",
  ].filter(Boolean).join("");
  const rows = collectors.map(item => {
    const nested = Array.isArray(item.collectors) && item.collectors.length
      ? `<div class="collector-subrows">${item.collectors.map(sub => `
          <span>${escapeHtml(sub.collector || "")}: ${formatMs(sub.elapsed_ms || 0)} · ${Number(sub.hit_count || 0)} 条</span>
        `).join("")}</div>`
      : "";
    const meta = [
      item.parallel ? "并行" : "串行",
      item.worker_count ? `${item.worker_count} workers` : "",
      item.query_count ? `${item.query_count} queries` : "",
      item.file_count ? `${item.file_count} files` : "",
      item.seed_count ? `${item.seed_count} seeds` : "",
      `${Number(item.hit_count || 0)} 条`
    ].filter(Boolean).join(" · ");
    return `
      <div class="collector-row">
        <div>
          <strong>${escapeHtml(actionLabel(item.collector) || item.collector || "")}</strong>
          <span>${escapeHtml(meta)}</span>
          ${nested}
        </div>
        <code>${formatMs(item.elapsed_ms || 0)}</code>
      </div>
    `;
  }).join("");
  return `
    <section class="collector-timing">
      <header>
        <h4>链路耗时</h4>
        ${timingChips}
        <span class="chip blue">收集墙钟 ${formatMs(batch.elapsed_ms || 0)}</span>
        ${batch.sum_elapsed_ms !== undefined ? `<span class="chip gray">累计 ${formatMs(batch.sum_elapsed_ms)}</span>` : ""}
      </header>
      <div class="collector-list">${rows}</div>
    </section>
  `;
}

function formatMs(value) {
  const ms = Math.max(0, Number(value || 0));
  if (ms >= 1000) return `${(ms / 1000).toFixed(ms >= 10000 ? 1 : 2)}s`;
  return `${Math.round(ms)}ms`;
}

function actionLabel(action) {
  return ({
    conversation: "原生对话",
    answer: "问答",
    search: "检索",
    send_file: "发送文件",
    save_memory: "保存记忆",
    save_file: "保存文件",
    save_knowledge: "保存检索知识",
    save_query_expansion: "保存检索扩展",
    save_secret: "保存敏感信息",
    upload_file: "上传文件",
    select_entry: "选择入口",
    receive_attachments: "接收附件",
    agent_entry_tool_request: "入口工具请求",
    agent_entry_tool_executed: "入口工具完成",
    compose_message: "原生回答",
    llm_config_warning: "模型配置提示",
    conversation_context: "读取上文",
    storage_plan: "规划存储位置",
    save_secret: "保存敏感信息",
    save_memory: "保存记忆",
    save_file: "保存文件",
    save_query_expansion: "保存检索知识",
    plan_queries: "规划查询",
    expand_queries: "扩展检索词",
    analyze_question: "分析问题",
    project_map: "读取项目地图",
    retrieve: "检索证据",
    read_evidence: "读取证据",
    compose_answer: "组织答案",
    build_index: "重建索引",
    collector_batch: "收集耗时",
    parallel_read_collectors: "并行读取",
    source_grep: "源文件扫描",
    read_mentioned_files: "读取指定文件",
    list_candidate_files: "候选文件",
    inspect_candidate_files: "检查候选文件",
    read_file_mirrors: "读取文件镜像",
    read_source_files: "读取源文件",
    llm_tool_request: "模型请求补证据",
    llm_requested_tool: "执行模型请求工具",
    llm_tool_request_stop: "补证据停止",
    compose_answer_guard: "最终回答守卫",
    compose_tool_request: "回答阶段请求工具",
    compose_requested_tool: "回答阶段执行工具",
    compose_tool_request_stop: "回答阶段停止",
    web_search: "WebSearch"
  })[action] || action || "未知";
}

function renderToolCalls(items, action, result) {
  const target = $("toolCallOutput");
  if (!items.length) {
    renderEmpty(target, "没有工具调用。");
    return;
  }
  target.innerHTML = items.map(item => `
    <div class="tool-call-card">
      <span class="chip blue">#${escapeHtml(item.round ?? "-")} ${escapeHtml(actionLabel(item.name))}</span>
      <code>${escapeHtml(JSON.stringify(item, null, 2))}</code>
    </div>
  `).join("");
  if (action && action.startsWith("save_")) {
    target.innerHTML += `
      <div class="tool-call-card">
        <span class="chip">${escapeHtml(actionLabel(action))}结果</span>
        <code>${escapeHtml(JSON.stringify(result || {}, null, 2))}</code>
      </div>
    `;
  }
}

function renderToolProgress(events, status = "running") {
  const target = $("toolCallOutput");
  const items = Array.isArray(events) ? events : [];
  if (!items.length) {
    renderEmpty(target, "正在等待第一步工具事件...");
    return;
  }
  target.innerHTML = `
    <div class="tool-progress-list">
      ${items.map(event => renderToolProgressCard(event)).join("")}
    </div>
  `;
  const toolCount = items.filter(item => item.type === "tool_call").length;
  const stageText = isActiveJob({ status }) ? "正在思考" : processStatusLabel(status);
  renderEmpty($("evidenceChainOutput"), `${stageText}：已显式暴露 ${toolCount} 次工具调用，最终证据链会在回答完成后整理。`);
}

function renderToolProgressCard(event) {
  const call = event.tool_call || {};
  const name = call.name || "";
  const args = call.args || {};
  const result = call.result || {};
  const summary = event.summary || toolProgressSummary(call);
  const queryLine = progressArrayLine(result.requested_queries || result.queries || args.queries, "查询");
  const pathLine = progressArrayLine(result.requested_paths || args.paths, "路径");
  const metricLine = progressMetricLine(result);
  return `
    <article class="tool-progress-card ${escapeHtml(event.status || "running")}">
      <header>
        <span class="tool-progress-dot"></span>
        <strong>${escapeHtml(call.name ? actionLabel(name) : "阶段")}</strong>
        <small>${escapeHtml(formatTime(event.created_at))}</small>
      </header>
      <p>${escapeHtml(summary)}</p>
      ${queryLine || pathLine || metricLine ? `<div class="tool-progress-meta">${queryLine}${pathLine}${metricLine}</div>` : ""}
      ${call.name ? `<details><summary>查看事件 JSON</summary><code>${escapeHtml(JSON.stringify(call, null, 2))}</code></details>` : ""}
    </article>
  `;
}

function toolProgressSummary(call) {
  if (!call || !call.name) return "正在处理。";
  const result = call.result || {};
  const tools = result.tools || (Array.isArray(result.tool_requests) ? result.tool_requests.map(item => item.tool).filter(Boolean) : []);
  if (tools.length) return `模型请求工具：${tools.join(", ")}`;
  return `工具调用：${actionLabel(call.name)}`;
}

function progressArrayLine(value, label) {
  const items = Array.isArray(value) ? value : (value ? [value] : []);
  if (!items.length) return "";
  return `<span>${escapeHtml(label)}：${escapeHtml(items.slice(0, 4).join(" / "))}${items.length > 4 ? " ..." : ""}</span>`;
}

function progressMetricLine(result) {
  if (!result || typeof result !== "object") return "";
  const parts = [];
  if (result.hit_count !== undefined) parts.push(`${result.hit_count} 条证据`);
  if (result.count !== undefined) parts.push(`${result.count} 项`);
  if (result.answer_chars !== undefined) parts.push(`${result.answer_chars} 字`);
  if (result.elapsed_ms !== undefined) parts.push(formatMs(result.elapsed_ms));
  return parts.length ? `<span>${escapeHtml(parts.join(" · "))}</span>` : "";
}

function renderCitations(items) {
  if (!items.length) {
    renderEmpty($("citationOutput"), "暂无引用。");
    return;
  }
  $("citationOutput").innerHTML = items.map(item => `
    <div class="evidence-card">
      <header>
        <h4>${escapeHtml(item.source_path)}</h4>
        <span class="chip">${escapeHtml(item.evidence_type)}</span>
      </header>
      <div class="chip-row">
        <span class="chip gray">${escapeHtml(item.span || "无 span")}</span>
        <span class="chip blue">${escapeHtml(item.normalized_path)}</span>
      </div>
      <p>${escapeHtml(item.summary || "")}</p>
    </div>
  `).join("");
}

function renderHits(target, hits) {
  if (!hits.length) {
    renderEmpty(target, "暂无命中。");
    return;
  }
  target.innerHTML = hits.map(hit => `
    <div class="result-card">
      <header>
        <h4>${escapeHtml(hit.source_path)} <span class="chip gray">${escapeHtml(hit.span || "")}</span></h4>
        <span class="chip">${escapeHtml(hit.evidence_type)} · ${Math.round(hit.score || 0)}</span>
      </header>
      <div class="chip-row">${renderChips(hit.tags, "gray")}</div>
      <p>${escapeHtml(brief(hit.text || hit.summary))}</p>
    </div>
  `).join("");
}

function renderFileCandidates(target, files) {
  if (!files.length) {
    renderEmpty(target, "没有找到可发送的文件。");
    return;
  }
  target.innerHTML = files.map(file => `
    <div class="result-card">
      <header>
        <h4>${escapeHtml(file.source_path)}</h4>
        <span class="chip amber">${escapeHtml(file.evidence_type)} · ${Math.round(file.score || 0)}</span>
      </header>
      <div class="chip-row">
        <span class="chip gray">source</span><code>${escapeHtml(file.source_path || "")}</code>
      </div>
      <div class="chip-row">
        <span class="chip blue">normalized</span><code>${escapeHtml(file.normalized_path || "")}</code>
      </div>
      <div class="chip-row">${renderChips(file.tags, "gray")}</div>
      <p>${escapeHtml(brief(file.summary || ""))}</p>
    </div>
  `).join("");
}

async function loadTree() {
  const revision = workspaceRevision;
  const requestId = ++treeLoadRevision;
  const list = $("treeList");
  list.innerHTML = `<div class="empty-state">正在加载文件树...</div>`;
  try {
    const data = await api("/api/files/tree?kind=files");
    if (revision !== workspaceRevision || requestId !== treeLoadRevision) return;
    if (!(data.entries || []).length) return renderEmpty(list, "当前目录没有文件。");
    list.innerHTML = "";
    renderTreeRows(list, data.entries || [], 0);
  } catch (err) {
    if (revision !== workspaceRevision || requestId !== treeLoadRevision) return;
    list.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

async function loadTreeChildren(path, container, depth) {
  const revision = workspaceRevision;
  container.innerHTML = `<div class="tree-loading" style="--tree-depth:${depth}">正在读取...</div>`;
  try {
    const data = await api(`/api/files/tree?kind=files&path=${encodeURIComponent(path)}`);
    if (revision !== workspaceRevision) return;
    container.innerHTML = "";
    if (!(data.entries || []).length) {
      container.innerHTML = `<div class="tree-loading" style="--tree-depth:${depth}">空目录</div>`;
      return;
    }
    renderTreeRows(container, data.entries || [], depth);
  } catch (err) {
    if (revision !== workspaceRevision) return;
    container.innerHTML = `<div class="tree-loading error-text" style="--tree-depth:${depth}">${escapeHtml(err.message || err)}</div>`;
  }
}

function renderTreeRows(container, entries, depth) {
  for (const entry of entries) {
    const isFolder = entry.type === "folder";
    const row = document.createElement("div");
    row.className = `tree-row ${isFolder ? "folder" : "file"}`;
    row.style.setProperty("--tree-depth", depth);

    const btn = document.createElement("button");
    btn.className = "tree-item";
    btn.type = "button";
    const status = treeNormalizationState(entry);
    btn.innerHTML = `
      <span class="tree-caret">${isFolder ? (treeExpanded.has(entry.path) ? "⌄" : "›") : ""}</span>
      <span class="tree-icon">${fileGlyph(entry, isFolder)}</span>
      <span class="tree-name">${escapeHtml(entry.name || baseName(entry.path))}</span>
      ${isFolder ? "" : `<span class="tree-status ${escapeHtml(status.status)}" title="${escapeHtml(status.label)}" aria-label="${escapeHtml(status.label)}"></span>`}
      <span class="tree-meta">${isFolder ? "" : escapeHtml(formatBytes(entry.size, entry.suffix))}</span>
    `;
    row.appendChild(btn);

    const children = document.createElement("div");
    children.className = "tree-children";
    row.appendChild(children);

    btn.onclick = () => {
      if (!isFolder) {
        loadNode(entry.path);
        return;
      }
      const expanded = treeExpanded.has(entry.path);
      if (expanded) {
        treeExpanded.delete(entry.path);
        children.innerHTML = "";
        btn.querySelector(".tree-caret").textContent = "›";
        return;
      }
      treeExpanded.add(entry.path);
      btn.querySelector(".tree-caret").textContent = "⌄";
      loadTreeChildren(entry.path, children, depth + 1);
    };
    container.appendChild(row);

    if (isFolder && treeExpanded.has(entry.path)) {
      loadTreeChildren(entry.path, children, depth + 1);
    }
  }
}

function treeNormalizationState(entry) {
  const raw = String(entry.normalization_status || "missing");
  if (isSyncJobActive() && raw === "missing") {
    return { status: "normalizing", label: "正在归一化" };
  }
  if (raw === "normalized") return { status: "normalized", label: "已归一化" };
  if (raw === "pending") return { status: "pending", label: entry.normalization_label || "待视觉归一化" };
  if (raw === "failed") return { status: "failed", label: entry.normalization_error ? `归一化出现问题：${entry.normalization_error}` : "归一化出现问题" };
  return { status: "missing", label: "未归一化" };
}

function isSyncJobActive() {
  return latestJobs.some(job => job.type === "sync" && isActiveJob(job));
}

function baseName(path) {
  const parts = String(path || "").split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || String(path || "根目录");
}

function parentPath(path) {
  const parts = String(path || "").split(/[\\/]/).filter(Boolean);
  parts.pop();
  return parts.join("/");
}

function formatBytes(size, suffix = "") {
  if (!size) return suffix || "文件";
  const units = ["B", "KB", "MB", "GB"];
  let value = Number(size || 0);
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 10 || unit === 0 ? Math.round(value) : value.toFixed(1)} ${units[unit]}${suffix ? ` · ${suffix}` : ""}`;
}

function fileGlyph(entry, isFolder) {
  if (isFolder) return "DIR";
  const suffix = String(entry.suffix || "").toLowerCase();
  if ([".py", ".js", ".ts", ".tsx", ".jsx", ".css", ".html", ".json"].includes(suffix)) return "{}";
  if ([".md", ".txt", ".rst"].includes(suffix)) return "TXT";
  if ([".png", ".jpg", ".jpeg", ".webp", ".gif"].includes(suffix)) return "IMG";
  if ([".mp4", ".mov", ".avi", ".mkv"].includes(suffix)) return "VID";
  if ([".xlsx", ".xls", ".csv", ".tsv"].includes(suffix)) return "TAB";
  return "FILE";
}

function renderNodeOverview(data) {
  const overview = data.overview || {};
  const tags = overview.tags || [];
  $("nodeOverview").innerHTML = `
    <div class="node-summary-card">
      <div>
        <span class="eyebrow">文件概览</span>
        <p>${escapeHtml(overview.summary || "这个文件还没有生成概览。可以先执行同步或 LLM 归一化。")}</p>
      </div>
      <div class="node-facts">
        <span>${escapeHtml(overview.file_type || "unknown")}</span>
        <span>${escapeHtml(overview.status || "unknown")}</span>
        <span>${Number(overview.chunk_count || 0)} chunks</span>
        <span>${Number(overview.symbol_count || 0)} symbols</span>
      </div>
      <div class="chip-row">${renderChips(tags, "gray") || '<span class="chip gray">无标签</span>'}</div>
    </div>
  `;
}

async function loadNode(path) {
  const revision = workspaceRevision;
  currentNode = null;
  $("nodeEditor").value = "";
  $("nodeSourceEditor").value = "";
  $("saveNode").disabled = true;
  $("deleteNode").disabled = true;
  $("resyncNode").disabled = true;
  $("nodeDetailTitle").textContent = baseName(path);
  $("nodeOverview").innerHTML = "";
  $("nodeAttributes").textContent = "";
  openNodeDetail();
  try {
    const data = await api(`/api/files/merged-node?path=${encodeURIComponent(path)}&max_chars=200000`);
    if (revision !== workspaceRevision) return;
    currentNode = data;
    renderNodeOverview(data);
    const meta = {
      path: data.path,
      absolute_path: data.absolute_path,
      type: data.type,
      source: withoutContent(data.source_node),
      manifest: data.manifest,
      normalized: withoutContent(data.normalized_node),
      attributes_file: withoutContent(data.attributes_node),
      manifest_file: withoutContent(data.manifest_node),
    };
    showJson($("nodeMeta"), meta);
    showJson($("nodeAttributes"), data.attributes || { status: "missing", message: "尚未生成 attributes JSON。" });
    const normalizedNode = data.normalized_node || {};
    const sourceNode = data.source_node || {};
    $("nodeEditor").value = normalizedNode.content || "";
    $("nodeSourceEditor").value = sourceNode.content || "";
    $("nodeEditor").readOnly = !data.editable;
    $("saveNode").disabled = !data.editable;
    $("deleteNode").disabled = data.type !== "file";
    $("resyncNode").disabled = data.type !== "file";
    $("nodeEditHint").textContent = data.editable
      ? `当前可编辑镜像：${data.editable_path}`
      : "源文件只读；该节点暂无可编辑镜像文本";
  } catch (err) {
    if (revision !== workspaceRevision) return;
    showError($("nodeMeta"), err);
  }
}

async function saveCurrentNode() {
  if (!currentNode) return;
  try {
    const data = await api("/api/files/node", {
      method: "PUT",
      body: JSON.stringify({ kind: currentNode.editable_kind, path: currentNode.editable_path, content: $("nodeEditor").value })
    });
    showJson($("nodeMeta"), data);
    await loadNode(currentNode.path);
  } catch (err) {
    showError($("nodeMeta"), err);
  }
}

async function resyncCurrentNode() {
  if (!currentNode || currentNode.type !== "file") return;
  const processId = startLocalProcess("resync_file", "重新归一化", `正在重新归一化 ${currentNode.path}`);
  $("resyncNode").disabled = true;
  try {
    const job = await api("/api/files/resync", {
      method: "POST",
      body: JSON.stringify({
        path: currentNode.path,
        llm_normalize: $("resyncNodeLlm")?.checked || false
      })
    });
    finishLocalProcess(processId, `已提交重新归一化任务：${job.job_id}`);
    await refreshProcessCenterData();
    await refreshDashboard();
  } catch (err) {
    failLocalProcess(processId, err);
    showError($("nodeMeta"), err);
  } finally {
    if (currentNode?.type === "file") $("resyncNode").disabled = false;
  }
}

async function deleteCurrentNode() {
  if (!currentNode || currentNode.type !== "file") return;
  const ok = window.confirm(`确认删除这个文件吗？\n\n${currentNode.path}\n\n会同时清理对应的归一化镜像、manifest、attributes，并重建索引。`);
  if (!ok) return;
  const processId = startLocalProcess("index", "删除文件", `正在删除 ${currentNode.path}`);
  try {
    const data = await api(`/api/files/node?path=${encodeURIComponent(currentNode.path)}`, { method: "DELETE" });
    finishLocalProcess(processId, `已删除 ${data.deleted_count || 0} 个相关文件。`);
    closeNodeDetail();
    await loadTree();
    await refreshDashboard();
  } catch (err) {
    finishLocalProcess(processId, err.message || String(err), "failed");
    showError($("nodeMeta"), err);
  }
}

function withoutContent(node) {
  if (!node) return null;
  const copy = { ...node };
  delete copy.content;
  delete copy.children;
  return copy;
}

function splitTags(value) {
  return String(value || "")
    .split(/[,，]/)
    .map(item => item.trim())
    .filter(Boolean);
}

async function refreshJobs() {
  const list = $("jobList");
  if (!list) return;
  try {
    const data = await api("/api/jobs");
    if (!(data.jobs || []).length) {
      renderEmpty(list, "暂无后台任务。");
      showJson($("jobDetail"), data);
      return;
    }
    list.innerHTML = "";
    for (const job of data.jobs || []) {
      const btn = document.createElement("button");
      btn.innerHTML = jobListItem(job);
      btn.onclick = async () => showJson($("jobDetail"), await api(`/api/jobs/${job.job_id}`));
      list.appendChild(btn);
    }
    showJson($("jobDetail"), data);
  } catch (err) {
    list.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

function jobListItem(job) {
  const statusClass = job.status === "completed" ? "chip" : job.status === "failed" ? "chip amber" : "chip blue";
  const summary = jobSummary(job);
  return `
    <span class="job-list-title">
      <strong>${escapeHtml(job.type)}</strong>
      <span class="${statusClass}">${escapeHtml(job.status)}</span>
    </span>
    <span class="job-list-id">${escapeHtml(job.job_id)}</span>
    ${summary ? `<span class="job-list-summary">${summary}</span>` : ""}
  `;
}

function jobSummary(job) {
  const result = job.result || {};
  if (job.type === "chat") {
    const latestEvent = Array.isArray(job.events) ? job.events.at(-1) : null;
    if (latestEvent?.summary) return escapeHtml(brief(latestEvent.summary, 160));
    if (result.message) return escapeHtml(brief(result.message, 160));
  }
  if (job.type === "benchmark" && result.total) {
    const passRate = Math.round(Number(result.pass_rate || 0) * 100);
    const threshold = Math.round(Number(result.threshold || 0) * 100);
    const okClass = result.ok ? "chip" : "chip amber";
    return `
      <span class="${okClass}">${result.ok ? "通过" : "未通过"}</span>
      <span>${Number(result.passed || 0)}/${Number(result.total || 0)} 项</span>
      <span>通过率 ${passRate}%</span>
      <span>门槛 ${threshold}%</span>
    `;
  }
  if (job.type === "sync" && result.manifest_count !== undefined) {
    return `<span>${Number(result.manifest_count || 0)} 个文件</span><span>${escapeHtml(result.index_path || "")}</span>`;
  }
  if (job.type === "index" && result.index_path) {
    return `<span>${escapeHtml(result.index_path)}</span>`;
  }
  if (job.error) {
    return `<span class="error-text inline-error">${escapeHtml(brief(job.error, 120))}</span>`;
  }
  return "";
}

async function refreshSettings() {
  const out = $("settingsOutput");
  try {
    const workspace = await api("/api/workspace");
    showJson(out, workspace);
    await Promise.all([loadModelConfig(), loadCapabilities()]);
  } catch (err) {
    showError(out, err);
  }
}

async function loadCapabilities() {
  const target = $("capabilityOutput");
  const status = $("capabilityStatus");
  if (!target || !status) return;
  try {
    const data = await api("/api/capabilities");
    status.textContent = `能力契约已读取：benchmark ${data.benchmark?.current_scope_checks || "-"} 项，门槛 ${Math.round((data.benchmark?.threshold || 0) * 100)}%。`;
    renderCapabilities(data);
  } catch (err) {
    status.textContent = "能力契约读取失败。";
    target.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

function renderCapabilities(data) {
  const groups = data.supported_inputs || {};
  const groupCards = Object.entries(groups).map(([name, values]) => `
    <div class="capability-card">
      <h4>${escapeHtml(name)}</h4>
      <div class="chip-row">${renderChips(values || [], "gray")}</div>
    </div>
  `).join("");
  const tools = (data.chat_tools || []).slice(0, 18);
  $("capabilityOutput").innerHTML = `
    <div class="capability-card highlight">
      <h4>服务契约</h4>
      <p>主入口 <code>${escapeHtml(data.interfaces?.chat || "/api/chat")}</code>，源文件策略 <code>${escapeHtml(data.storage_model?.source_policy || "")}</code>。</p>
      <p>Benchmark：<strong>${escapeHtml(data.benchmark?.current_scope_checks || "-")}</strong> 项，门槛 <strong>${Math.round((data.benchmark?.threshold || 0) * 100)}%</strong>，最近通过率 <strong>${Math.round((data.benchmark?.last_known_pass_rate || 0) * 100)}%</strong>。</p>
    </div>
    ${groupCards}
    <div class="capability-card wide">
      <h4>多轮工具链</h4>
      <div class="chip-row">${renderChips(tools, "blue")}</div>
    </div>
    <div class="capability-card wide">
      <h4>归一化重点</h4>
      <p><strong>PDF：</strong>${escapeHtml((data.normalization?.pdf || []).join("、"))}</p>
      <p><strong>Word：</strong>${escapeHtml((data.normalization?.word || []).join("、"))}</p>
      <p><strong>Excel：</strong>${escapeHtml((data.normalization?.excel || []).join("、"))}</p>
      <p><strong>Video：</strong>${escapeHtml((data.normalization?.video || []).join("、"))}</p>
    </div>
  `;
}

async function loadModelConfig() {
  const out = $("settingsOutput");
  try {
    const config = await api("/api/config/model");
    $("deepseekKeyState").textContent = config.deepseek.api_key_configured ? "已配置" : (config.deepseek.api_key_error || "未配置");
    $("deepseekKeyState").className = `key-state ${config.deepseek.api_key_configured ? "ok" : "warn"}`;
    $("visionKeyState").textContent = config.vision.api_key_configured ? "已配置" : (config.vision.api_key_error || "未配置");
    $("visionKeyState").className = `key-state ${config.vision.api_key_configured ? "ok" : "warn"}`;
    $("deepseekBaseUrl").value = config.deepseek.base_url || "";
    $("deepseekModel").value = config.deepseek.model || "";
    $("deepseekPlannerModel").value = config.deepseek.planner_model || "";
    $("deepseekAnswerModel").value = config.deepseek.answer_model || "";
    $("visionBaseUrl").value = config.vision.base_url || "";
    $("visionModel").value = config.vision.model || "";
    $("webSearchEnabled").value = config.web_search?.enabled ? "true" : "false";
    $("webSearchProvider").value = config.web_search?.provider || "duckduckgo";
    $("webSearchTimeout").value = config.web_search?.timeout_seconds || "12";
    $("deepseekApiKey").value = "";
    $("visionApiKey").value = "";
    if (config.deepseek.api_key_configured) {
      $("askUseLlm").checked = true;
      $("askUseLlmLabel").textContent = "LLM 已启用";
      llmDefaultApplied = true;
    }
    if ($("askUseWeb")) {
      $("askUseWeb").checked = Boolean(config.web_search?.enabled);
      $("askUseWebLabel").textContent = "智能搜索";
    }
    $("modelConfigStatus").textContent = `持久化配置：${config.persistent_target || config.config_file || config.env_file || "未配置"}。API Key 不会回显；填写新 key 才会覆盖。`;
    showJson(out, config);
  } catch (err) {
    showError(out, err);
  }
}

async function saveModelConfig() {
  const out = $("settingsOutput");
  const payload = {
    deepseek_api_key: $("deepseekApiKey").value || null,
    deepseek_base_url: $("deepseekBaseUrl").value || null,
    deepseek_model: $("deepseekModel").value || null,
    deepseek_planner_model: $("deepseekPlannerModel").value || null,
    deepseek_answer_model: $("deepseekAnswerModel").value || null,
    vision_api_key: $("visionApiKey").value || null,
    vision_base_url: $("visionBaseUrl").value || null,
    vision_model: $("visionModel").value || null,
    web_search_enabled: $("webSearchEnabled").value || null,
    web_search_provider: $("webSearchProvider").value || null,
    web_search_timeout_seconds: $("webSearchTimeout").value || null
  };
  try {
    const config = await api("/api/config/model", { method: "PUT", body: JSON.stringify(payload) });
    $("modelConfigStatus").textContent = "模型配置已保存。API Key 已按规则隐藏。";
    showJson(out, config);
    await loadModelConfig();
  } catch (err) {
    showError(out, err);
  }
}

function saveTokenFrom(value) {
  token = value || "";
  localStorage.setItem("searchAgentToken", token);
  $("apiToken").value = token;
  refreshDashboard();
  loadUiConfig();
  loadSessions();
}

function toggleProcessCenter() {
  if (processCenterDragSuppressClick) {
    processCenterDragSuppressClick = false;
    return;
  }
  processCenterOpen = !processCenterOpen;
  $("processPanel").classList.toggle("open", processCenterOpen);
  $("processPanel").setAttribute("aria-hidden", processCenterOpen ? "false" : "true");
  $("processBubble").setAttribute("aria-expanded", processCenterOpen ? "true" : "false");
  if (processCenterOpen) {
    refreshProcessCenterData();
    requestAnimationFrame(keepProcessPanelVisible);
  }
}

function loadProcessCenterPosition() {
  try {
    const saved = JSON.parse(localStorage.getItem("searchAgentProcessCenterPosition") || "null");
    if (!saved || typeof saved.left !== "number" || typeof saved.top !== "number") return null;
    return saved;
  } catch (_err) {
    return null;
  }
}

function saveProcessCenterPosition(left, top) {
  const position = { left, top };
  localStorage.setItem("searchAgentProcessCenterPosition", JSON.stringify(position));
  scheduleUiConfigSave({ process_center: position });
}

function clampProcessCenterPosition(left, top, rect) {
  const margin = 12;
  const width = rect?.width || $("processCenter").offsetWidth || 180;
  const height = rect?.height || $("processCenter").offsetHeight || 56;
  return {
    left: Math.min(Math.max(margin, left), Math.max(margin, window.innerWidth - width - margin)),
    top: Math.min(Math.max(margin, top), Math.max(margin, window.innerHeight - height - margin))
  };
}

function applyProcessCenterPosition(position) {
  if (!position) return;
  const center = $("processCenter");
  const currentRect = center.getBoundingClientRect();
  const clamped = clampProcessCenterPosition(position.left, position.top, currentRect);
  center.style.left = `${clamped.left}px`;
  center.style.top = `${clamped.top}px`;
  center.style.right = "auto";
  center.style.bottom = "auto";
}

function keepProcessPanelVisible() {
  if (!processCenterOpen) return;
  const center = $("processCenter");
  const panel = $("processPanel");
  const margin = 12;
  const centerRect = center.getBoundingClientRect();
  const panelRect = panel.getBoundingClientRect();
  let left = centerRect.left;
  let top = centerRect.top;
  if (panelRect.top < margin) top += margin - panelRect.top;
  if (panelRect.left < margin) left += margin - panelRect.left;
  if (panelRect.right > window.innerWidth - margin) left -= panelRect.right - (window.innerWidth - margin);
  const next = clampProcessCenterPosition(left, top, centerRect);
  center.style.left = `${next.left}px`;
  center.style.top = `${next.top}px`;
  center.style.right = "auto";
  center.style.bottom = "auto";
  saveProcessCenterPosition(next.left, next.top);
}

function installProcessCenterDrag() {
  const center = $("processCenter");
  const dragTargets = [$("processBubble"), $("processPanel").querySelector("header")].filter(Boolean);
  applyProcessCenterPosition(loadProcessCenterPosition());
  window.addEventListener("resize", () => {
    const rect = center.getBoundingClientRect();
    applyProcessCenterPosition({ left: rect.left, top: rect.top });
  });
  for (const target of dragTargets) {
    target.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      if (target !== $("processBubble") && event.target.closest("button, input, textarea, select, a")) return;
      const startRect = center.getBoundingClientRect();
      const startX = event.clientX;
      const startY = event.clientY;
      let dragging = false;

      const onMove = moveEvent => {
        const dx = moveEvent.clientX - startX;
        const dy = moveEvent.clientY - startY;
        if (!dragging && Math.hypot(dx, dy) < 6) return;
        dragging = true;
        processCenterDragSuppressClick = target === $("processBubble");
        center.classList.add("dragging");
        const next = clampProcessCenterPosition(startRect.left + dx, startRect.top + dy, startRect);
        center.style.left = `${next.left}px`;
        center.style.top = `${next.top}px`;
        center.style.right = "auto";
        center.style.bottom = "auto";
      };

      const onUp = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        center.classList.remove("dragging");
        if (dragging) {
          const rect = center.getBoundingClientRect();
          saveProcessCenterPosition(rect.left, rect.top);
          if (processCenterOpen) requestAnimationFrame(keepProcessPanelVisible);
          window.setTimeout(() => {
            processCenterDragSuppressClick = false;
          }, 120);
        }
      };

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });
  }
}

$("refreshDashboard").onclick = refreshDashboard;
$("startSync").onclick = () => submitJob("sync", { llm_normalize: $("syncLlm").checked }).then(refreshDashboard);
$("startIndex").onclick = () => submitJob("index").then(refreshDashboard);
$("askButton").onclick = askQuestion;
$("pickFiles").onclick = () => $("fileInput").click();
$("fileInput").onchange = event => uploadFiles(event.target.files);
$("applyWorkspaceRoot").onclick = applyWorkspaceRoot;
$("resetWorkspaceRoot").onclick = resetWorkspaceRoot;
$("loadTree").onclick = loadTree;
$("saveNode").onclick = saveCurrentNode;
$("deleteNode").onclick = deleteCurrentNode;
$("resyncNode").onclick = resyncCurrentNode;
$("closeNodeDetail").onclick = closeNodeDetail;
$("nodeDetailBackdrop").onclick = closeNodeDetail;
$("newSession").onclick = createSession;
$("refreshSettings").onclick = refreshSettings;
$("openFilesPanel").onclick = openFilesPanel;
$("closeFilesPanel").onclick = closeFilesPanel;
$("openOverviewDrawer").onclick = openOverviewDrawer;
$("closeOverviewDrawer").onclick = closeOverviewDrawer;
$("overviewBackdrop").onclick = closeOverviewDrawer;
$("openSettingsDrawer").onclick = openSettingsDrawer;
$("closeSettingsDrawer").onclick = closeSettingsDrawer;
$("settingsBackdrop").onclick = closeSettingsDrawer;
$("saveToken").onclick = () => saveTokenFrom($("apiToken").value);
$("loadModelConfig").onclick = loadModelConfig;
$("saveModelConfig").onclick = saveModelConfig;
$("loadCapabilities").onclick = loadCapabilities;
$("processBubble").onclick = toggleProcessCenter;
$("refreshProcessCenter").onclick = refreshProcessCenterData;
installProcessCenterDrag();

document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("filesPanel").classList.contains("open")) {
    closeFilesPanel();
  }
  if (event.key === "Escape" && $("nodeDetailModal").classList.contains("open")) {
    closeNodeDetail();
  }
  if (event.key === "Escape" && $("overviewDrawer").classList.contains("open")) {
    closeOverviewDrawer();
  }
  if (event.key === "Escape" && $("settingsDrawer").classList.contains("open")) {
    closeSettingsDrawer();
  }
  if (event.key === "Escape" && processCenterOpen) {
    toggleProcessCenter();
  }
});

$("apiToken").value = token;
initThemeControls();
renderWorkspaceRootPreview();
renderProcessCenter();
if (!token) setConnection("warn", "需要令牌");
refreshDashboard();
refreshProcessCenterData();
loadSessions();

const dropZone = $("dropZone");
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, event => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, event => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", event => uploadFiles(event.dataTransfer.files));

const questionBox = $("question");
questionBox.addEventListener("input", resizeQuestionBox);
resizeQuestionBox();
for (const eventName of ["dragenter", "dragover"]) {
  questionBox.addEventListener(eventName, event => {
    if (!event.dataTransfer?.files?.length) return;
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  questionBox.addEventListener(eventName, event => {
    if (!event.dataTransfer?.files?.length) return;
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.remove("dragging");
    if (eventName === "drop") uploadFiles(event.dataTransfer.files);
  });
}

function initFilesPanelResize() {
  const handle = $("filesResizeHandle");
  const stored = Number(localStorage.getItem("searchAgentFilesPanelWidth") || 0);
  if (stored) applyFilesPanelWidth(stored, { persist: false });
  let resizing = false;

  handle.addEventListener("pointerdown", event => {
    resizing = true;
    document.body.classList.add("files-resizing");
    handle.setPointerCapture(event.pointerId);
  });

  handle.addEventListener("pointermove", event => {
    if (!resizing) return;
    const maxWidth = Math.min(920, window.innerWidth - 280);
    const width = Math.min(Math.max(window.innerWidth - event.clientX, 360), maxWidth);
    applyFilesPanelWidth(width, { persist: false });
  });

  handle.addEventListener("pointerup", event => {
    resizing = false;
    document.body.classList.remove("files-resizing");
    const width = Number(localStorage.getItem("searchAgentFilesPanelWidth") || 0);
    if (width) scheduleUiConfigSave({ files_panel_width: width });
    handle.releasePointerCapture(event.pointerId);
  });

  handle.addEventListener("pointercancel", () => {
    resizing = false;
    document.body.classList.remove("files-resizing");
  });
}

function applyFilesPanelWidth(width, options = {}) {
  const value = Math.round(Number(width) || 0);
  if (!value) return;
  document.documentElement.style.setProperty("--files-panel-width", `${value}px`);
  localStorage.setItem("searchAgentFilesPanelWidth", String(value));
  if (options.persist) scheduleUiConfigSave({ files_panel_width: value });
}

initFilesPanelResize();
