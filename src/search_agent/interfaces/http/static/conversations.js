import { buildMessage, renderThread } from "/assets/query-result.js";
import { element, showView } from "/assets/ui.js";

const STORE_KEY = "search-agent-conversations";
const MAX_CONVERSATIONS = 30;
const MAX_MESSAGES = 60;

export function bindConversations() {
  const listNode = document.querySelector("#conversation-list");
  const threadNode = document.querySelector("#message-list");
  const emptyNode = document.querySelector("#chat-empty");
  let conversations = loadConversations();
  let activeId = null;

  function active() {
    return conversations.find((item) => item.id === activeId) || null;
  }

  function persist() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(conversations));
    } catch {
      // localStorage 已满时只保留内存态，不打断当前对话
    }
  }

  function ensureActive() {
    let conversation = active();
    if (!conversation) {
      conversation = { id: newId(), title: "新对话", messages: [] };
      conversations.unshift(conversation);
      conversations = conversations.slice(0, MAX_CONVERSATIONS);
      activeId = conversation.id;
    }
    return conversation;
  }

  function appendMessage(role, payload) {
    const conversation = ensureActive();
    const message =
      role === "user" ? { role, text: payload } : { role, result: payload };
    conversation.messages.push(message);
    if (role === "user" && conversation.title === "新对话") {
      conversation.title = payload.length > 18 ? `${payload.slice(0, 18)}…` : payload;
    }
    conversation.messages = conversation.messages.slice(-MAX_MESSAGES);
    persist();
    renderList();
    emptyNode.hidden = true;
    const node = buildMessage(message);
    threadNode.append(node);
    node.scrollIntoView({ block: "end" });
  }

  function history() {
    const conversation = active();
    if (!conversation) return [];
    return conversation.messages
      .map((message) =>
        message.role === "user" ? message.text : message.result?.answer?.text || "",
      )
      .filter(Boolean);
  }

  function renderList() {
    listNode.replaceChildren();
    for (const conversation of conversations) {
      const selected = conversation.id === activeId;
      const item = element(
        "li",
        `conversation-item${selected ? " is-active" : ""}`,
      );
      const open = element("button", "conversation-open", conversation.title);
      open.type = "button";
      open.title = conversation.title;
      if (selected) open.setAttribute("aria-current", "true");
      open.addEventListener("click", () => {
        activeId = conversation.id;
        renderList();
        renderActive();
        showView("chat");
      });
      const remove = element("button", "conversation-delete", "×");
      remove.type = "button";
      remove.setAttribute("aria-label", `删除对话：${conversation.title}`);
      remove.addEventListener("click", () => {
        conversations = conversations.filter((item2) => item2.id !== conversation.id);
        if (activeId === conversation.id) activeId = null;
        persist();
        renderList();
        renderActive();
      });
      item.append(open, remove);
      listNode.append(item);
    }
  }

  function renderActive() {
    const conversation = active();
    const messages = conversation ? conversation.messages : [];
    emptyNode.hidden = messages.length > 0;
    renderThread(messages, threadNode);
  }

  function startNew() {
    activeId = null;
    renderList();
    renderActive();
    showView("chat");
  }

  document.querySelector("#new-chat").addEventListener("click", startNew);
  renderList();
  renderActive();
  return { appendMessage, history, startNew };
}

function newId() {
  return `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function loadConversations() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(isValidConversation) : [];
  } catch {
    return [];
  }
}

function isValidConversation(item) {
  return Boolean(item && typeof item.id === "string" && Array.isArray(item.messages));
}
