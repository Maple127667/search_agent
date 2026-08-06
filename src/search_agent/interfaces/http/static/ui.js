const viewNames = {
  query: ["EVIDENCE-FIRST QUERY", "检索问答"],
  corpus: ["NORMALIZED KNOWLEDGE", "知识数据"],
  memory: ["TIERED RETENTION", "助手记忆"],
  system: ["RUNTIME & MAINTENANCE", "系统状态"],
};

export function bindNavigation() {
  const buttons = [...document.querySelectorAll("[data-view]")];
  for (const button of buttons) {
    button.addEventListener("click", () => {
      const name = button.dataset.view;
      for (const item of buttons) {
        item.classList.toggle("is-active", item === button);
      }
      for (const view of document.querySelectorAll(".view")) {
        const visible = view.id === `view-${name}`;
        view.hidden = !visible;
        view.classList.toggle("is-visible", visible);
      }
      document.querySelector("#view-eyebrow").textContent = viewNames[name][0];
      document.querySelector("#view-title").textContent = viewNames[name][1];
    });
  }
}

export function setConnection(online, label) {
  const dot = document.querySelector("#connection-dot");
  dot.className = `status-dot ${online ? "is-online" : "is-offline"}`;
  document.querySelector("#connection-label").textContent = label;
  document.querySelector("#system-api-status").textContent = online ? "Online" : "Offline";
}

export function setLoading(button, loading) {
  button.disabled = loading;
  button.classList.toggle("is-loading", loading);
  button.setAttribute("aria-busy", String(loading));
}

export function notify(message, error = false) {
  const toast = document.createElement("div");
  toast.className = `toast${error ? " is-error" : ""}`;
  toast.textContent = message;
  document.querySelector("#toast-region").append(toast);
  window.setTimeout(() => toast.remove(), 4200);
}

export function operationResult(target, message, error = false) {
  target.className = `operation-result ${error ? "is-error" : "is-success"}`;
  target.textContent = message;
}

export function renderFiles(files, onRemove) {
  const container = document.querySelector("#selected-files");
  container.replaceChildren();
  files.forEach((file, index) => {
    const row = element("div", "file-row");
    row.append(
      element("strong", "", file.name),
      element("span", "", formatBytes(file.size)),
    );
    const remove = element("button", "file-remove", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", `移除 ${file.name}`);
    remove.addEventListener("click", () => onRemove(index));
    row.append(remove);
    container.append(row);
  });
}

export function renderQueryResult(result) {
  const answerCard = document.querySelector("#answer-card");
  const status = document.querySelector("#answer-status");
  const answer = result.answer || {};
  const answered = answer.status === "answered";
  answerCard.hidden = false;
  status.textContent = statusLabel(answer.status);
  status.className = `status-badge ${answered ? "is-passed" : "is-refused"}`;
  document.querySelector("#answer-text").textContent = answer.text || "没有返回回答文本。";
  renderClaims(answer.draft?.claims || []);
  renderTimings(result.timing || {});
  renderEvidence(result.prepared?.evidence || []);
}

function renderClaims(claims) {
  const container = document.querySelector("#answer-claims");
  container.replaceChildren();
  for (const claim of claims) {
    const row = element("div", "claim-row", claim.text);
    for (const citation of claim.citations || []) {
      row.append(element("span", "citation-chip", shortId(citation.evidence_id)));
    }
    container.append(row);
  }
}

function renderTimings(timing) {
  const container = document.querySelector("#timing-strip");
  container.replaceChildren();
  const entries = [
    ["召回", timing.retrieval_ms],
    ["证据", timing.evidence_ms],
    ["回答", timing.answering_ms],
    ["总计", timing.total_ms],
  ];
  for (const [name, value] of entries) {
    if (Number.isFinite(value)) {
      container.append(element("span", "", `${name} ${formatDuration(value)}`));
    }
  }
}

function renderEvidence(evidence) {
  const list = document.querySelector("#evidence-list");
  const empty = document.querySelector("#evidence-empty");
  document.querySelector("#evidence-count").textContent = String(evidence.length);
  list.replaceChildren();
  empty.hidden = evidence.length > 0;
  evidence.forEach((item, index) => {
    const view = item.view || {};
    const locator = view.locator || {};
    const card = element("article", "evidence-card");
    const meta = element("div", "evidence-meta");
    meta.append(
      element("span", "", `E${String(index + 1).padStart(2, "0")} · ${shortId(item.evidence_id)}`),
      element("span", "", `score ${number(item.score)}`),
    );
    card.append(
      meta,
      element("h3", "", view.title || filename(locator.uri) || "未命名来源"),
      element("p", "", view.text || ""),
      element("div", "locator", locatorText(locator)),
    );
    list.append(card);
  });
}

function locatorText(locator) {
  const parts = [locator.uri || "unknown source"];
  if (Array.isArray(locator.section_path) && locator.section_path.length) {
    parts.push(locator.section_path.join(" › "));
  }
  if (locator.page_number) {
    parts.push(`page ${locator.page_number}`);
  }
  if (locator.line_start) {
    parts.push(locator.line_end && locator.line_end !== locator.line_start
      ? `lines ${locator.line_start}–${locator.line_end}`
      : `line ${locator.line_start}`);
  }
  return parts.join(" · ");
}

function statusLabel(status) {
  return {
    answered: "引用已验证",
    need_more_evidence: "证据不足",
    refused: "安全拒答",
  }[status] || status || "未知状态";
}

function filename(uri = "") {
  try {
    return decodeURIComponent(uri.split("/").pop());
  } catch {
    return uri.split("/").pop();
  }
}

function shortId(value = "") {
  return value.length > 13 ? `${value.slice(0, 10)}…` : value;
}

function number(value) {
  return Number.isFinite(value) ? value.toFixed(3) : "—";
}

function formatDuration(value) {
  return value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${value.toFixed(1)}ms`;
}

function formatBytes(value) {
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 ** 2).toFixed(1)} MB`;
}

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== "") node.textContent = text;
  return node;
}
