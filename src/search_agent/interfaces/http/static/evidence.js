import { filename, formatScore } from "/assets/formatting.js";
import { element } from "/assets/ui.js";

let panelSequence = 0;

export function buildEvidencePanel(evidence) {
  panelSequence += 1;
  const panel = element("div", "evidence-panel");
  panel.id = `evidence-panel-${panelSequence}`;
  panel.hidden = true;
  evidence.forEach((item, index) => panel.append(buildEvidenceCard(item, index)));
  return panel;
}

export function buildEvidenceToggle(panel, count) {
  const toggle = element("button", "evidence-toggle", `证据 · ${count}`);
  toggle.type = "button";
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-controls", panel.id);
  toggle.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
  });
  return toggle;
}

export function revealEvidence(panel, toggle, index) {
  panel.hidden = false;
  toggle.setAttribute("aria-expanded", "true");
  const card = panel.querySelector(`[data-evidence-card="${index}"]`);
  if (!card) return;
  card.scrollIntoView({ block: "center", behavior: "smooth" });
  card.classList.add("is-highlighted");
  window.setTimeout(() => card.classList.remove("is-highlighted"), 1600);
}

function buildEvidenceCard(item, index) {
  const view = item.view || {};
  const locator = view.locator || {};
  const card = element("article", "evidence-card");
  card.dataset.evidenceCard = String(index);
  const head = element("div", "evidence-head");
  head.append(
    element("span", "evidence-index", `[${index + 1}]`),
    element("span", "evidence-score", `score ${formatScore(item.score)}`),
  );
  card.append(
    head,
    element("h3", "evidence-title", view.title || filename(locator.uri) || "未命名来源"),
    element("p", "evidence-text", view.text || ""),
    element("div", "evidence-locator", locatorText(locator)),
  );
  return card;
}

function locatorText(locator) {
  const parts = [locator.uri || "unknown source"];
  if (Array.isArray(locator.section_path) && locator.section_path.length) {
    parts.push(locator.section_path.join(" › "));
  }
  if (locator.page_number) {
    parts.push(`第 ${locator.page_number} 页`);
  }
  if (locator.line_start) {
    parts.push(
      locator.line_end && locator.line_end !== locator.line_start
        ? `第 ${locator.line_start}–${locator.line_end} 行`
        : `第 ${locator.line_start} 行`,
    );
  }
  return parts.join(" · ");
}
