import { handleError } from "/assets/errors.js";
import { buildTyping, projectResult } from "/assets/query-result.js";
import { setLoading } from "/assets/ui.js";

export function bindQuery(api, chat) {
  const form = document.querySelector("#query-form");
  const question = document.querySelector("#question");
  const intent = document.querySelector("#query-intent");
  const limit = document.querySelector("#evidence-limit");
  const button = document.querySelector("#ask-button");
  const thread = document.querySelector("#message-list");

  for (const chip of document.querySelectorAll(".suggestion-chip")) {
    chip.addEventListener("click", () => {
      question.value = chip.dataset.question || "";
      form.requestSubmit();
    });
  }
  question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = question.value.trim();
    if (!text) return;
    chat.appendMessage("user", text);
    question.value = "";
    setLoading(button, true);
    const typing = buildTyping();
    thread.append(typing);
    typing.scrollIntoView({ block: "end" });
    try {
      const result = await api.ask({
        question: text,
        intent: intent.value,
        history: chat.history().slice(0, -1),
        evidenceLimit: Number(limit.value),
      });
      chat.appendMessage("assistant", projectResult(result));
    } catch (error) {
      handleError(error, "查询失败");
    } finally {
      typing.remove();
      setLoading(button, false);
      question.focus();
    }
  });
}
