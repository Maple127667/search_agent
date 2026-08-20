import { errorMessage, handleError } from "/assets/errors.js";
import { notify, operationResult, renderFiles, setLoading } from "/assets/ui.js";

const MAX_BROWSER_UPLOAD_BYTES = 20_000_000;

export function bindCorpus(api, refreshOverview = async () => {}) {
  const input = document.querySelector("#source-files");
  const dropZone = document.querySelector("#drop-zone");
  const form = document.querySelector("#corpus-form");
  const button = document.querySelector("#ingest-button");
  let selectedFiles = [];

  function setFiles(files) {
    const unique = new Map(
      files.map((file) => [`${file.name}:${file.size}:${file.lastModified}`, file]),
    );
    selectedFiles = [...unique.values()];
    document.querySelector("#selected-file-count").textContent =
      `${selectedFiles.length} 待导入`;
    renderFiles(selectedFiles, (index) => {
      selectedFiles.splice(index, 1);
      setFiles(selectedFiles);
    });
    button.disabled = selectedFiles.length === 0;
  }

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
      const ingestions = result.ingestions || [];
      const created = ingestions.filter((item) => item.status === "created").length;
      const warnings = ingestions.flatMap((item) => item.warnings || []);
      operationResult(
        target,
        resultMessage(result, created, ingestions.length - created, warnings),
      );
      notify("知识文件已导入并发布");
      setFiles([]);
      input.value = "";
      await refreshOverview();
    } catch (error) {
      operationResult(target, errorMessage(error), true);
      handleError(error, "导入失败");
    } finally {
      setLoading(button, false);
      button.disabled = selectedFiles.length === 0;
    }
  });
}

function resultMessage(result, created, unchanged, warnings) {
  const snapshot = result.index?.snapshot?.snapshot_id || "unknown";
  const nodes = result.index?.node_count ?? 0;
  const warningText = warnings.length ? `\n提示：${warnings.join("；")}` : "";
  return `快照已发布：${snapshot}\n节点 ${nodes} · 新版本 ${created} · 未变化 ${unchanged}${warningText}`;
}
