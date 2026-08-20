import { errorMessage } from "/assets/errors.js";
import { shortId } from "/assets/formatting.js";
import { element, setLoading } from "/assets/ui.js";

const PAGE_SIZE = 50;

export function bindCorpusOverview(api) {
  const refreshButton = document.querySelector("#refresh-corpus");
  const loadMoreButton = document.querySelector("#corpus-load-more");
  let nextOffset = null;
  let loading = false;

  async function load(reset = true) {
    if (loading || (!reset && nextOffset === null)) return;
    loading = true;
    setLoading(reset ? refreshButton : loadMoreButton, true);
    setState(reset ? "正在读取知识库…" : "正在加载更多文件…");
    try {
      const result = await api.corpusOverview(reset ? 0 : nextOffset, PAGE_SIZE);
      nextOffset = result.next_offset;
      renderCorpusOverview(result, !reset);
    } catch (error) {
      setState(errorMessage(error), "error");
    } finally {
      loading = false;
      setLoading(refreshButton, false);
      setLoading(loadMoreButton, false);
    }
  }

  refreshButton.addEventListener("click", () => load(true));
  loadMoreButton.addEventListener("click", () => load(false));
  void load(true);
  return { refresh: () => load(true) };
}

export function renderCorpusOverview(result, append = false) {
  const list = document.querySelector("#corpus-source-list");
  if (!append) list.replaceChildren();
  document.querySelector("#corpus-source-count").textContent = String(result.total_sources);
  document.querySelector("#corpus-node-count").textContent = String(result.total_nodes);
  document.querySelector("#corpus-snapshot").textContent = result.active_snapshot_id
    ? shortId(result.active_snapshot_id)
    : "未发布";

  for (const source of result.sources || []) {
    list.append(sourceRow(source));
  }
  document.querySelector("#corpus-load-more").hidden = result.next_offset === null;

  if (!result.total_sources) {
    setState("知识库还是空的。请从右侧选择文件并发布第一个快照。", "empty");
  } else if (!result.active_snapshot_id) {
    setState(
      "文件内容已经提取，但还没有可检索快照。请检查上次索引失败原因后重新发布。",
      "warning",
    );
  } else {
    const pending = list.querySelectorAll(".source-status.is-pending").length;
    if (pending) {
      setState(`${pending} 个来源的最新版本尚未进入当前快照。`, "warning");
    } else {
      setState("", "ready");
    }
  }
}

function sourceRow(source) {
  const row = element("article", "source-row");
  row.title = source.uri;
  const icon = element("span", "source-format", fileType(source.display_name));
  icon.setAttribute("aria-hidden", "true");
  const identity = element("div", "source-identity");
  identity.append(
    element("strong", "source-name", source.display_name),
    element(
      "span",
      "source-meta",
      `${mediaLabel(source.media_type)} · ${formatDate(source.latest_observed_at)}`,
    ),
  );
  const metrics = element("div", "source-metrics");
  metrics.append(
    element("span", "node-count", `${source.node_count} 节点`),
    element(
      "span",
      `source-status ${source.is_published ? "is-published" : "is-pending"}`,
      source.is_published ? "可检索" : "未发布",
    ),
  );
  row.append(icon, identity, metrics);
  return row;
}

function setState(message, status = "loading") {
  const state = document.querySelector("#corpus-list-state");
  state.textContent = message;
  state.className = `corpus-list-state is-${status}`;
  state.hidden = status === "ready";
}

function fileType(name = "") {
  const suffix = name.includes(".") ? name.split(".").pop() : "FILE";
  return suffix.slice(0, 4).toUpperCase();
}

function mediaLabel(mediaType = "") {
  if (mediaType.includes("wordprocessingml")) return "DOCX";
  if (mediaType.includes("spreadsheetml")) return "Excel";
  if (mediaType === "application/pdf") return "PDF";
  if (mediaType.includes("markdown")) return "Markdown";
  if (mediaType.includes("json")) return "JSON";
  if (mediaType.startsWith("text/")) return "文本";
  return mediaType || "未知格式";
}

function formatDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return "时间未知";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}
