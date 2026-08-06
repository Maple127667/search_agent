import { ApiError, SearchAgentApi, saveToken, storedToken } from "/assets/api.js";
import {
  bindNavigation,
  notify,
  operationResult,
  renderFiles,
  renderQueryResult,
  setConnection,
  setLoading,
} from "/assets/ui.js";

const api = new SearchAgentApi(storedToken());
const tokenInput = document.querySelector("#api-token");
const MAX_BROWSER_UPLOAD_BYTES = 20_000_000;
let selectedFiles = [];

tokenInput.value = storedToken();
bindNavigation();
bindConnection();
bindQuery();
bindCorpus();
bindMemory();
bindSystem();
checkHealth();

function bindConnection() {
  document.querySelector("#save-token").addEventListener("click", () => {
    saveToken(tokenInput.value);
    api.setToken(tokenInput.value);
    checkHealth();
  });
  document.querySelector("#check-health").addEventListener("click", checkHealth);
}

function bindQuery() {
  const form = document.querySelector("#query-form");
  const question = document.querySelector("#question");
  const button = document.querySelector("#ask-button");
  const historyField = document.querySelector("#history-field");
  document.querySelector("#toggle-history").addEventListener("click", () => {
    historyField.hidden = !historyField.hidden;
  });
  question.addEventListener("keydown", (event) => {
    if (event.ctrlKey && event.key === "Enter") {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    setLoading(button, true);
    try {
      const history = document.querySelector("#query-history").value
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
      const result = await api.ask({
        question: question.value.trim(),
        intent: document.querySelector("#query-intent").value,
        history,
        evidenceLimit: Number(document.querySelector("#evidence-limit").value),
      });
      renderQueryResult(result);
    } catch (error) {
      handleError(error, "查询失败");
    } finally {
      setLoading(button, false);
    }
  });
}

function bindCorpus() {
  const input = document.querySelector("#source-files");
  const dropZone = document.querySelector("#drop-zone");
  const form = document.querySelector("#corpus-form");
  const button = document.querySelector("#ingest-button");
  input.addEventListener("change", () => setFiles([...input.files]));
  for (const eventName of ["dragenter", "dragover"]) {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("is-dragging");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("is-dragging");
    });
  }
  dropZone.addEventListener("drop", (event) => setFiles([...event.dataTransfer.files]));
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedFiles.length) return;
    setLoading(button, true);
    const target = document.querySelector("#ingest-result");
    try {
      const totalBytes = selectedFiles.reduce((total, file) => total + file.size, 0);
      if (totalBytes > MAX_BROWSER_UPLOAD_BYTES) {
        throw new Error("单次浏览器导入总大小不能超过 20 MB；更大的文件请使用 CLI 导入");
      }
      const result = await api.ingest(
        selectedFiles,
        document.querySelector("#enqueue-graph").checked,
      );
      const created = (result.ingestions || []).filter((item) => item.status === "created").length;
      const unchanged = (result.ingestions || []).length - created;
      const warnings = (result.ingestions || []).flatMap((item) => item.warnings || []);
      operationResult(
        target,
        `快照已发布：${result.index?.snapshot?.snapshot_id || "unknown"}\n节点 ${result.index?.node_count ?? 0} · 新版本 ${created} · 未变化 ${unchanged}${warnings.length ? `\n提示：${warnings.join("；")}` : ""}`,
      );
      notify("知识文件已导入并发布");
      setFiles([]);
      input.value = "";
    } catch (error) {
      operationResult(target, errorMessage(error), true);
      handleError(error, "导入失败");
    } finally {
      setLoading(button, false);
      button.disabled = selectedFiles.length === 0;
    }
  });

  function setFiles(files) {
    const unique = new Map(files.map((file) => [`${file.name}:${file.size}:${file.lastModified}`, file]));
    selectedFiles = [...unique.values()];
    renderFiles(selectedFiles, (index) => {
      selectedFiles.splice(index, 1);
      renderFiles(selectedFiles, () => {});
      setFiles(selectedFiles);
    });
    button.disabled = selectedFiles.length === 0;
  }
}

function bindMemory() {
  const confidence = document.querySelector("#memory-confidence");
  const salience = document.querySelector("#memory-salience");
  confidence.addEventListener("input", () => {
    document.querySelector("#confidence-output").textContent = Number(confidence.value).toFixed(2);
  });
  salience.addEventListener("input", () => {
    document.querySelector("#salience-output").textContent = Number(salience.value).toFixed(2);
  });
  const form = document.querySelector("#memory-form");
  const button = document.querySelector("#remember-button");
  const target = document.querySelector("#memory-result");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    setLoading(button, true);
    try {
      const result = await api.remember({
        content: document.querySelector("#memory-content").value.trim(),
        kind: document.querySelector("#memory-kind").value,
        confidence: Number(confidence.value),
        salience: Number(salience.value),
        pinned: document.querySelector("#memory-pinned").checked,
      });
      operationResult(target, `已保存 ${result.kind} 记忆：${result.memory_id}`);
      document.querySelector("#memory-content").value = "";
      notify("记忆已保存");
    } catch (error) {
      operationResult(target, errorMessage(error), true);
      handleError(error, "记忆保存失败");
    } finally {
      setLoading(button, false);
    }
  });
  document.querySelector("#sweep-memory").addEventListener("click", async (event) => {
    const sweepButton = event.currentTarget;
    setLoading(sweepButton, true);
    try {
      const result = await api.sweepMemory();
      operationResult(
        target,
        `清扫完成：扫描 ${result.scanned ?? 0}，删除 ${(result.deleted_ids || []).length}`,
      );
    } catch (error) {
      operationResult(target, errorMessage(error), true);
    } finally {
      setLoading(sweepButton, false);
    }
  });
}

function bindSystem() {
  const button = document.querySelector("#run-worker");
  const target = document.querySelector("#worker-result");
  button.addEventListener("click", async () => {
    setLoading(button, true);
    try {
      const result = await api.runWorker();
      operationResult(target, result ? JSON.stringify(result, null, 2) : "当前没有待处理任务");
    } catch (error) {
      operationResult(target, errorMessage(error), true);
      handleError(error, "Worker 执行失败");
    } finally {
      setLoading(button, false);
    }
  });
}

async function checkHealth() {
  setConnection(false, "正在连接");
  try {
    await api.health();
    setConnection(true, "服务在线");
  } catch (error) {
    const unauthorized = error instanceof ApiError && error.status === 401;
    setConnection(false, unauthorized ? "需要 Token" : "服务离线");
    if (!unauthorized) handleError(error, "连接失败");
  }
}

function handleError(error, fallback) {
  notify(errorMessage(error, fallback), true);
}

function errorMessage(error, fallback = "操作失败") {
  return error instanceof Error && error.message ? error.message : fallback;
}
