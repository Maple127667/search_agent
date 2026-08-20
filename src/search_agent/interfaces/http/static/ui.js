import { formatBytes } from "/assets/formatting.js";

const VIEW_IDS = ["chat", "corpus", "memory", "system"];

export function bindNavigation() {
  for (const button of document.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => showView(button.dataset.view));
  }
}

export function showView(name) {
  if (!VIEW_IDS.includes(name)) return;
  for (const view of document.querySelectorAll(".view")) {
    const visible = view.id === `view-${name}`;
    view.hidden = !visible;
    view.classList.toggle("is-visible", visible);
  }
  for (const button of document.querySelectorAll("[data-view]")) {
    button.classList.toggle("is-active", button.dataset.view === name);
  }
}

export function setConnection(online, label) {
  const dot = document.querySelector("#connection-dot");
  dot.className = `status-dot ${online ? "is-online" : "is-offline"}`;
  document.querySelector("#connection-label").textContent = label;
  document.querySelector("#system-api-status").textContent = label;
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
