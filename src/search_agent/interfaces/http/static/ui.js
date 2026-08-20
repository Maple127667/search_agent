import { formatBytes } from "/assets/formatting.js";

const viewNames = {
  query: ["EVIDENCE-FIRST QUERY", "检索问答"],
  corpus: ["NORMALIZED KNOWLEDGE", "知识数据"],
  memory: ["TIERED RETENTION", "助手记忆"],
  system: ["RUNTIME & MAINTENANCE", "系统状态"],
};

export function bindNavigation() {
  const buttons = [...document.querySelectorAll("[data-view]")];
  for (const button of buttons) {
    button.addEventListener("click", () => {
      const name = button.dataset.view;
      for (const item of buttons) {
        item.classList.toggle("is-active", item === button);
      }
      for (const view of document.querySelectorAll(".view")) {
        const visible = view.id === `view-${name}`;
        view.hidden = !visible;
        view.classList.toggle("is-visible", visible);
      }
      document.querySelector("#view-eyebrow").textContent = viewNames[name][0];
      document.querySelector("#view-title").textContent = viewNames[name][1];
    });
  }
}

export function setConnection(online, label) {
  const dot = document.querySelector("#connection-dot");
  dot.className = `status-dot ${online ? "is-online" : "is-offline"}`;
  document.querySelector("#connection-label").textContent = label;
  document.querySelector("#system-api-status").textContent = online ? "Online" : "Offline";
}

export function setLoading(button, loading) {
  button.disabled = loading;
  button.classList.toggle("is-loading", loading);
  button.setAttribute("aria-busy", String(loading));
}

export function notify(message, error = false) {
  const toast = document.createElement("div");
  toast.className = `toast${error ? " is-error" : ""}`;
  toast.textContent = message;
  document.querySelector("#toast-region").append(toast);
  window.setTimeout(() => toast.remove(), 4200);
}

export function operationResult(target, message, error = false) {
  target.className = `operation-result ${error ? "is-error" : "is-success"}`;
  target.textContent = message;
}

export function renderFiles(files, onRemove) {
  const container = document.querySelector("#selected-files");
  container.replaceChildren();
  files.forEach((file, index) => {
    const row = element("div", "file-row");
    row.append(
      element("strong", "", file.name),
      element("span", "", formatBytes(file.size)),
    );
    const remove = element("button", "file-remove", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", `移除 ${file.name}`);
    remove.addEventListener("click", () => onRemove(index));
    row.append(remove);
    container.append(row);
  });
}

export function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== "") node.textContent = text;
  return node;
}
