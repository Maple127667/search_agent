import { formatDuration, shortId } from "/assets/formatting.js";
import { element } from "/assets/ui.js";

export function buildDetails(answer, timing, evidence) {
  const claims = answer.draft?.claims || [];
  const timings = timingEntries(timing);
  const details = element("details", "answer-details");
  details.append(element("summary", "", "声明与耗时"));
  if (!claims.length && !timings.length) {
    details.hidden = true;
    return details;
  }
  if (claims.length) {
    details.append(buildClaims(claims, evidence));
  }
  if (timings.length) {
    const strip = element("div", "timing-strip");
    for (const [name, value] of timings) {
      strip.append(element("span", "", `${name} ${formatDuration(value)}`));
    }
    details.append(strip);
  }
  return details;
}

function buildClaims(claims, evidence) {
  const list = element("div", "claims");
  for (const claim of claims) {
    const row = element("div", "claim-row", claim.text);
    for (const citation of claim.citations || []) {
      row.append(element("span", "citation-chip", citationLabel(citation, evidence)));
    }
    list.append(row);
  }
  return list;
}

function citationLabel(citation, evidence) {
  const index = evidence.findIndex((item) => item.evidence_id === citation.evidence_id);
  return index >= 0 ? `[${index + 1}]` : shortId(citation.evidence_id);
}

function timingEntries(timing) {
  return [
    ["召回", timing.retrieval_ms],
    ["证据", timing.evidence_ms],
    ["回答", timing.answering_ms],
    ["总计", timing.total_ms],
  ].filter(([, value]) => Number.isFinite(value));
}
