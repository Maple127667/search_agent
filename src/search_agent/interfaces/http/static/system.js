import { errorMessage, handleError } from "/assets/errors.js";
import { operationResult, setLoading } from "/assets/ui.js";

export function bindSystem(api) {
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
