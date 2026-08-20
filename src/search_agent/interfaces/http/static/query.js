import { handleError } from "/assets/errors.js";
import { renderQueryResult } from "/assets/query-result.js";
import { setLoading } from "/assets/ui.js";

export function bindQuery(api) {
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
