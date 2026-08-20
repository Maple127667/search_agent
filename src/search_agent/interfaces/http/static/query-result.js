import { buildDetails } from "/assets/answer-details.js";
import {
  buildEvidencePanel,
  buildEvidenceToggle,
  revealEvidence,
} from "/assets/evidence.js";
import { element } from "/assets/ui.js";

export function projectResult(result) {
  return {
    answer: result.answer || {},
    evidence: result.prepared?.evidence || [],
    timing: result.timing || {},
  };
}

export function renderThread(messages, container) {
  container.replaceChildren();
  for (const message of messages) {
    container.append(buildMessage(message));
  }
  container.lastElementChild?.scrollIntoView({ block: "end" });
}

export function buildMessage(message) {
  if (message.role === "user") {
    const row = element("div", "message-row is-user");
    row.append(element("div", "user-bubble", message.text || ""));
    return row;
  }
  return buildAssistantMessage(message.result);
}

export function buildTyping() {
  const row = element("div", "message-row is-assistant");
  const typing = element("div", "typing");
  typing.setAttribute("role", "status");
  typing.setAttribute("aria-label", "正在检索并回答");
  typing.append(element("span"), element("span"), element("span"));
  row.append(typing);
  return row;
}

function buildAssistantMessage(result) {
  const answer = result?.answer || {};
  const evidence = result?.evidence || [];
  const row = element("div", "message-row is-assistant");
  const body = element("div", "assistant-message");
  if (answer.status && answer.status !== "answered") {
    body.append(buildNotice(answer));
  }
  const panel = evidence.length ? buildEvidencePanel(evidence) : null;
  const toggle = panel ? buildEvidenceToggle(panel, evidence.length) : null;
  const text = element("p", "answer-text");
  linkCitations(text, answer.text || "没有返回回答文本。", evidence.length, (index) => {
    revealEvidence(panel, toggle, index);
  });
  body.append(text);
  const meta = element("div", "message-meta");
  meta.append(buildStatusBadge(answer.status));
  if (toggle) meta.append(toggle);
  body.append(meta);
  if (panel) body.append(panel);
  body.append(buildDetails(answer, result?.timing || {}, evidence));
  row.append(body);
  return row;
}

function linkCitations(target, text, evidenceCount, onReveal) {
  for (const part of text.split(/(\[\d{1,2}\])/)) {
    const match = part.match(/^\[(\d{1,2})\]$/);
    const index = match ? Number(match[1]) - 1 : -1;
    if (index >= 0 && index < evidenceCount) {
      const chip = element("button", "citation-marker", match[1]);
      chip.type = "button";
      chip.setAttribute("aria-label", `查看证据 ${match[1]}`);
      chip.addEventListener("click", () => onReveal(index));
      target.append(chip);
    } else {
      target.append(document.createTextNode(part));
    }
  }
}

function buildNotice(answer) {
  const refused = answer.status === "refused";
  const notice = element("div", `answer-notice${refused ? " is-refused" : ""}`);
  notice.append(
    element("strong", "", refused ? "该请求已被安全策略拒答" : "现有证据不足以可靠回答"),
  );
  const reasons = answer.gate?.reasons || [];
  if (reasons.length) {
    const list = element("ul", "notice-reasons");
    for (const reason of reasons) list.append(element("li", "", reason));
    notice.append(list);
  }
  return notice;
}

function buildStatusBadge(status) {
  const modifier =
    status === "answered"
      ? "is-passed"
      : status === "refused"
        ? "is-refused"
        : "is-caution";
  return element("span", `status-badge ${modifier}`, statusLabel(status));
}

function statusLabel(status) {
  return {
    answered: "引用已验证",
    need_more_evidence: "证据不足",
    refused: "安全拒答",
  }[status] || status || "未知状态";
}
