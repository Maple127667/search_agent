import {
  filename,
  formatDuration,
  formatScore,
  shortId,
} from "/assets/formatting.js";
import { element } from "/assets/ui.js";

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
      element("span", "", `score ${formatScore(item.score)}`),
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
