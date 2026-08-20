import { errorMessage, handleError } from "/assets/errors.js";
import { notify, operationResult, setLoading } from "/assets/ui.js";

export function bindMemory(api) {
  const confidence = document.querySelector("#memory-confidence");
  const salience = document.querySelector("#memory-salience");
  const form = document.querySelector("#memory-form");
  const button = document.querySelector("#remember-button");
  const target = document.querySelector("#memory-result");

  confidence.addEventListener("input", () => {
    document.querySelector("#confidence-output").textContent = Number(confidence.value).toFixed(2);
  });
  salience.addEventListener("input", () => {
    document.querySelector("#salience-output").textContent = Number(salience.value).toFixed(2);
  });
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
