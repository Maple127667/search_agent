let token = localStorage.getItem("searchAgentToken") || "";
let currentNode = null;
let latestWorkspace = null;
let latestStats = null;
let pendingFiles = [];
let llmDefaultApplied = false;
let chatHistory = [];

const $ = id => document.getElementById(id);

const tabLabels = {
  dashboard: ["概览", "知识库状态"],
  ask: ["聊天", "统一聊天入口"],
  search: ["检索", "多路证据检索"],
  files: ["文件", "文件树与镜像编辑"],
  memory: ["记忆", "Agent 记忆与主动保存"],
  inspect: ["证据", "证据结构查看"],
  jobs: ["任务", "后台任务"],
  settings: ["设置", "接口与访问设置"]
};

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

function renderChips(items, extraClass = "") {
  return (items || []).slice(0, 8).map(item => `<span class="chip ${extraClass}">${escapeHtml(item)}</span>`).join("");
}

document.querySelectorAll(".nav button").forEach(button => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".nav button").forEach(item => item.classList.toggle("active", item === button));
    document.querySelectorAll(".pane").forEach(pane => pane.classList.toggle("active", pane.id === button.dataset.tab));
    const [eyebrow, title] = tabLabels[button.dataset.tab] || ["", ""];
    $("pageEyebrow").textContent = eyebrow;
    $("pageTitle").textContent = title;
    if (button.dataset.tab === "jobs") refreshJobs();
  });
});

async function refreshDashboard() {
  const out = $("dashboardOutput");
  try {
    const [workspace, stats, jobs] = await Promise.all([api("/api/workspace"), api("/api/stats"), api("/api/jobs")]);
    latestWorkspace = workspace;
    latestStats = stats;
    renderMetrics(stats, jobs);
    renderWorkspace(workspace, stats);
    renderRecentJobs(jobs.jobs || []);
    showJson(out, { workspace, stats, recent_jobs: (jobs.jobs || []).slice(0, 5) });
    await applyLlmDefault();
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
    $("askUseLlm").checked = enabled;
    $("askUseLlmLabel").textContent = enabled
      ? `使用 LLM 分流与回答（已启用：${config.deepseek.answer_model || config.deepseek.model || "answer"}）`
      : `使用 LLM 分流与回答（${config.deepseek?.api_key_error || "未配置 API Key"}）`;
    if ($("askUseWeb")) {
      $("askUseWeb").checked = Boolean(config.web_search?.enabled);
      $("askUseWebLabel").textContent = config.web_search?.enabled
        ? `启用 WebSearch 工具（${config.web_search.provider || "duckduckgo"}）`
        : "启用 WebSearch 工具（未启用）";
    }
    llmDefaultApplied = true;
  } catch (_err) {
    $("askUseLlmLabel").textContent = "使用 LLM 分流与回答（配置未读取）";
    if ($("askUseWebLabel")) $("askUseWebLabel").textContent = "启用 WebSearch 工具（配置未读取）";
  }
}

function renderMetrics(stats, jobs) {
  const items = [
    ["data/files 文件", stats.source_file_count, "files"],
    ["镜像文件", stats.normalized_file_count, "normalized"],
    ["证据块", stats.chunk_count, "chunks"],
    ["后台任务", jobs.count, "jobs"]
  ];
  $("metrics").innerHTML = items.map(([label, value, tag]) => `
    <div class="metric">
      <b>${tag}</b>
      <strong>${Number(value || 0).toLocaleString()}</strong>
      <span>${label}</span>
    </div>
  `).join("");
}

function renderWorkspace(workspace, stats) {
  const rows = [
    ["data 数据根目录", workspace.data_root || "自定义分离目录"],
    ["data/files 文件树", workspace.files_root || workspace.source_root],
    ["data/normalized 镜像库", workspace.normalized_root],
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
  await refreshJobs();
  return job;
}

async function uploadFiles(fileList) {
  stageFiles(fileList);
}

function stageFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  pendingFiles.push(...files);
  renderUploadStatus(pendingFiles.map(file => ({
    label: `等待发送：${file.name}`,
    detail: `${file.size} bytes`
  })));
  $("answerOutput").className = "answer-box";
  $("answerOutput").textContent = `已暂存 ${pendingFiles.length} 个文件。写好文本后点击“发送”，文件会和文本一起进入 Agent。`;
  $("answerMeta").textContent = "附件已暂存";
}

async function uploadPendingFiles() {
  const files = pendingFiles.slice();
  if (!files.length) return [];
  const statuses = files.map(file => ({ label: `等待上传：${file.name}`, detail: `${file.size} bytes` }));
  renderUploadStatus(statuses);
  const uploaded = [];
  for (let index = 0; index < files.length; index += 1) {
    const file = files[index];
    statuses[index] = { label: `正在上传：${file.name}`, detail: "读取文件" };
    renderUploadStatus(statuses);
    try {
      const content = await fileToBase64(file);
      const data = await api("/api/uploads", {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          content_base64: content,
          tags: ["drag_upload"],
          llm_normalize: $("askUseLlm").checked
        })
      });
      uploaded.push(data);
      statuses[index] = { label: `已加入索引：${file.name}`, detail: data.source_path };
    } catch (err) {
      statuses[index] = { label: `上传失败：${file.name}`, detail: err.message || String(err) };
    }
    renderUploadStatus(statuses);
  }
  if (uploaded.length) {
    pendingFiles = [];
    $("fileInput").value = "";
    $("answerOutput").className = "answer-box";
    $("answerOutput").textContent = `已上传 ${uploaded.length} 个文件，并完成归一化与索引。正在继续处理文本消息。`;
    $("answerMeta").textContent = "文件已上传";
    renderToolCalls([{ name: "upload_file", args: { files: uploaded.map(item => item.source_path) } }], "upload_file", { uploads: uploaded });
    await refreshDashboard();
  }
  return uploaded;
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || "").split(",", 2)[1] || "");
    reader.onerror = () => reject(reader.error || new Error("读取文件失败"));
    reader.readAsDataURL(file);
  });
}

async function askQuestion() {
  const out = $("answerOutput");
  out.className = "answer-box";
  out.textContent = "正在判断意图并调用工具...";
  $("answerMeta").textContent = "处理中";
  renderEmpty($("toolCallOutput"), "正在分流...");
  try {
    const uploaded = await uploadPendingFiles();
    const uploadContext = uploaded.length
      ? `\n\n已上传文件：${uploaded.map(item => `${item.filename}（${item.source_path}）`).join("、")}。请把这些文件作为本次问题的证据。`
      : "";
    const message = `${$("question").value}${uploadContext}`.trim() || "请总结刚才上传的文件。";
    const data = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message,
        limit: Number($("askLimit").value || 8),
        use_llm: $("askUseLlm").checked,
        use_web_search: $("askUseWeb")?.checked || false,
        history: chatHistory.slice(-8)
      })
    });
    const result = data.result || {};
    chatHistory.push({ role: "user", content: message });
    chatHistory.push({ role: "assistant", content: data.message || "", action: data.action, result });
    chatHistory = chatHistory.slice(-12);
    out.textContent = data.message || "";
    $("answerMeta").textContent = `${actionLabel(data.action)} · ${(result.citations || []).length} 条引用 · ${(result.hits || []).length} 条命中`;
    renderToolCalls(data.tool_calls || [], data.action, result);
    renderCitations(result.citations || []);
    if ((result.files || []).length) {
      renderFileCandidates($("hitOutput"), result.files || []);
    } else {
      renderHits($("hitOutput"), result.hits || []);
    }
    if (data.action === "save_memory") await refreshMemory();
    if (data.action === "save_secret") await refreshSecrets();
  } catch (err) {
    showError(out, err);
  }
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
    compose_message: "原生回答",
    llm_config_warning: "模型配置提示",
    plan_queries: "规划查询",
    retrieve: "检索证据",
    read_evidence: "读取证据",
    compose_answer: "组织答案",
    build_index: "重建索引"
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

async function runSearch() {
  const out = $("searchOutput");
  out.innerHTML = `<div class="empty-state">正在搜索...</div>`;
  try {
    const data = await api("/api/search", {
      method: "POST",
      body: JSON.stringify({
        query: $("searchQuery").value,
        limit: Number($("searchLimit").value || 12),
        evidence_type: $("searchEvidence").value || null,
        file_type: $("searchFileType").value || null
      })
    });
    renderHits(out, data.hits || []);
  } catch (err) {
    showError(out, err);
  }
}

async function loadTree() {
  const list = $("treeList");
  list.innerHTML = `<div class="empty-state">正在加载文件树...</div>`;
  try {
    const kind = $("treeKind").value;
    const path = $("treePath").value || "";
    const data = await api(`/api/files/tree?kind=${encodeURIComponent(kind)}&path=${encodeURIComponent(path)}`);
    if (!(data.entries || []).length) {
      renderEmpty(list, "当前目录没有文件。");
      return;
    }
    list.innerHTML = "";
    for (const entry of data.entries || []) {
      const btn = document.createElement("button");
      btn.innerHTML = `<strong>${entry.type === "folder" ? "目录" : "文件"}</strong> ${escapeHtml(entry.path)}<br><span>${escapeHtml(entry.suffix || "")} ${entry.size ? `${entry.size} bytes` : ""}</span>`;
      btn.onclick = () => loadNode(kind, entry.path);
      list.appendChild(btn);
    }
  } catch (err) {
    list.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

async function loadNode(kind, path) {
  currentNode = null;
  $("nodeEditor").value = "";
  $("saveNode").disabled = true;
  try {
    const data = await api(`/api/files/node?kind=${encodeURIComponent(kind)}&path=${encodeURIComponent(path)}&max_chars=200000`);
    currentNode = data;
    const meta = { ...data };
    delete meta.content;
    showJson($("nodeMeta"), meta);
    $("nodeEditor").value = data.content || "";
    $("nodeEditor").readOnly = !data.editable;
    $("saveNode").disabled = !data.editable;
    $("nodeEditHint").textContent = data.editable ? "当前镜像文件可编辑" : "当前节点只读";
  } catch (err) {
    showError($("nodeMeta"), err);
  }
}

async function saveCurrentNode() {
  if (!currentNode) return;
  try {
    const data = await api("/api/files/node", {
      method: "PUT",
      body: JSON.stringify({ kind: currentNode.kind, path: currentNode.path, content: $("nodeEditor").value })
    });
    showJson($("nodeMeta"), data);
    await loadNode(currentNode.kind, currentNode.path);
  } catch (err) {
    showError($("nodeMeta"), err);
  }
}

async function inspectPath() {
  const out = $("inspectOutput");
  out.innerHTML = `<div class="empty-state">正在读取证据结构...</div>`;
  try {
    const data = await api(`/api/inspect?path=${encodeURIComponent($("inspectPath").value)}`);
    out.innerHTML = `
      <article class="panel">
        <div class="panel-title"><h3>Manifest</h3><span>${escapeHtml(data.manifest_path || "")}</span></div>
        <pre class="json-panel compact">${escapeHtml(JSON.stringify(data.manifest, null, 2))}</pre>
      </article>
      <article class="panel">
        <div class="panel-title"><h3>Attributes</h3><span>${(data.attributes?.chunks || []).length} chunks</span></div>
        <pre class="json-panel compact">${escapeHtml(JSON.stringify(data.attributes, null, 2))}</pre>
      </article>
    `;
  } catch (err) {
    out.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

function splitTags(value) {
  return String(value || "")
    .split(/[,，]/)
    .map(item => item.trim())
    .filter(Boolean);
}

async function saveMemory() {
  const out = $("memoryOutput");
  try {
    const item = await api("/api/memory", {
      method: "POST",
      body: JSON.stringify({
        title: $("memoryTitle").value,
        kind: $("memoryKind").value || "note",
        tags: splitTags($("memoryTags").value),
        content: $("memoryContent").value
      })
    });
    showJson(out, item);
    await refreshMemory();
  } catch (err) {
    showError(out, err);
  }
}

async function saveAgentFile() {
  const out = $("memoryOutput");
  try {
    const item = await api("/api/agent-files", {
      method: "POST",
      body: JSON.stringify({
        path: $("agentFilePath").value,
        tags: splitTags($("agentFileTags").value),
        content: $("agentFileContent").value
      })
    });
    showJson(out, item);
  } catch (err) {
    showError(out, err);
  }
}

async function saveSecret() {
  const out = $("memoryOutput");
  try {
    const item = await api("/api/secrets", {
      method: "POST",
      body: JSON.stringify({
        name: $("secretName").value,
        value: $("secretValue").value,
        scope: $("secretScope").value || "general",
        tags: splitTags($("secretTags").value)
      })
    });
    $("secretValue").value = "";
    showJson(out, item);
    await refreshSecrets();
  } catch (err) {
    showError(out, err);
  }
}

async function refreshSecrets() {
  const list = $("secretList");
  try {
    const data = await api("/api/secrets");
    if (!(data.items || []).length) {
      renderEmpty(list, "暂无敏感信息。");
      return;
    }
    list.innerHTML = data.items.map(item => `
      <div class="evidence-card">
        <header>
          <h4>${escapeHtml(item.name)}</h4>
          <span class="chip amber">${escapeHtml(item.scope)}</span>
        </header>
        <div class="chip-row">${renderChips(item.tags || [], "gray")}</div>
        <p><strong>明文：</strong><code>${escapeHtml(item.value || "")}</code></p>
        <p><strong>低权限显示：</strong><code>${escapeHtml(item.masked_value || "")}</code></p>
      </div>
    `).join("");
  } catch (err) {
    list.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

async function refreshMemory() {
  const list = $("memoryList");
  try {
    const data = await api("/api/memory");
    if (!(data.items || []).length) {
      renderEmpty(list, "暂无记忆。");
      return;
    }
    list.innerHTML = data.items.map(item => `
      <div class="evidence-card">
        <header>
          <h4>${escapeHtml(item.title)}</h4>
          <span class="chip">${escapeHtml(item.kind)}</span>
        </header>
        <div class="chip-row">${renderChips(item.tags || [], "gray")}</div>
        <p>${escapeHtml(item.summary || "")}</p>
        <p><code>${escapeHtml(item.path || "")}</code></p>
      </div>
    `).join("");
  } catch (err) {
    list.innerHTML = `<div class="error-text">${escapeHtml(err.message || err)}</div>`;
  }
}

async function refreshJobs() {
  const list = $("jobList");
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
      $("askUseLlmLabel").textContent = `使用 LLM 分流与回答（已启用：${config.deepseek.answer_model || config.deepseek.model || "answer"}）`;
      llmDefaultApplied = true;
    }
    if ($("askUseWeb")) {
      $("askUseWeb").checked = Boolean(config.web_search?.enabled);
      $("askUseWebLabel").textContent = config.web_search?.enabled
        ? `启用 WebSearch 工具（${config.web_search.provider || "duckduckgo"}）`
        : "启用 WebSearch 工具（未启用）";
    }
    $("modelConfigStatus").textContent = `配置文件：${config.env_file}。API Key 不会回显；填写新 key 才会覆盖。`;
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
  $("apiTokenTop").value = token;
  refreshDashboard();
}

$("refreshDashboard").onclick = refreshDashboard;
$("startSync").onclick = () => submitJob("sync", { llm_normalize: $("syncLlm").checked }).then(refreshDashboard);
$("startIndex").onclick = () => submitJob("index").then(refreshDashboard);
$("quickSync").onclick = () => submitJob("sync", {}).then(refreshDashboard);
$("quickIndex").onclick = () => submitJob("index", {}).then(refreshDashboard);
$("quickBenchmark").onclick = () => submitJob("benchmark", { summary_only: false }).then(refreshDashboard);
$("askButton").onclick = askQuestion;
$("pickFiles").onclick = () => $("fileInput").click();
$("fileInput").onchange = event => uploadFiles(event.target.files);
$("searchButton").onclick = runSearch;
$("loadTree").onclick = loadTree;
$("saveNode").onclick = saveCurrentNode;
$("inspectButton").onclick = inspectPath;
$("saveMemory").onclick = saveMemory;
$("saveAgentFile").onclick = saveAgentFile;
$("refreshMemory").onclick = refreshMemory;
$("saveSecret").onclick = saveSecret;
$("refreshSecrets").onclick = refreshSecrets;
$("refreshJobs").onclick = refreshJobs;
$("refreshSettings").onclick = refreshSettings;
$("saveToken").onclick = () => saveTokenFrom($("apiToken").value);
$("saveTokenTop").onclick = () => saveTokenFrom($("apiTokenTop").value);
$("loadModelConfig").onclick = loadModelConfig;
$("saveModelConfig").onclick = saveModelConfig;
$("loadCapabilities").onclick = loadCapabilities;

$("apiToken").value = token;
$("apiTokenTop").value = token;
if (!token) setConnection("warn", "需要令牌");
refreshDashboard();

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
