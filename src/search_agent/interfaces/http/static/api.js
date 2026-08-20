import { sourceFromFile } from "/assets/source-files.js";

const TOKEN_KEY = "search-agent-http-token";

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function storedToken() {
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

export function saveToken(token) {
  const normalized = token.trim();
  if (normalized) {
    sessionStorage.setItem(TOKEN_KEY, normalized);
  } else {
    sessionStorage.removeItem(TOKEN_KEY);
  }
}

export class SearchAgentApi {
  constructor(token = "") {
    this.token = token;
  }

  setToken(token) {
    this.token = token.trim();
  }

  async request(path, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("Accept", "application/json");
    if (options.body !== undefined) {
      headers.set("Content-Type", "application/json");
    }
    if (this.token) {
      headers.set("Authorization", `Bearer ${this.token}`);
    }
    let response;
    try {
      response = await fetch(path, { ...options, headers });
    } catch (error) {
      throw new ApiError(`无法连接服务：${error.message}`);
    }
    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new ApiError("服务返回了无法解析的响应", response.status);
    }
    if (!response.ok) {
      throw new ApiError(payload.error || `请求失败 (${response.status})`, response.status);
    }
    return payload;
  }

  health() {
    return this.request("/health");
  }

  ask({ question, intent, history, evidenceLimit }) {
    return this.request("/v1/query", {
      method: "POST",
      body: JSON.stringify({
        question,
        intent,
        history,
        evidence_limit: evidenceLimit,
      }),
    });
  }

  async ingest(files, enqueueGraph = true) {
    const sources = [];
    for (const file of files) {
      sources.push(await sourceFromFile(file));
    }
    return this.request("/v1/corpus/sources", {
      method: "POST",
      body: JSON.stringify({
        sources,
        activate: true,
        build_vector: true,
        enqueue_graph: enqueueGraph,
      }),
    });
  }

  corpusOverview(offset = 0, limit = 100) {
    const query = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    return this.request(`/v1/corpus/overview?${query}`);
  }

  remember({ content, kind, confidence, salience, pinned }) {
    return this.request("/v1/memories", {
      method: "POST",
      body: JSON.stringify({
        content,
        kind,
        provenance: "user_asserted",
        confidence,
        salience,
        priority_weight: 1.0,
        pinned,
      }),
    });
  }

  sweepMemory() {
    return this.request("/v1/memory/sweep", { method: "POST", body: "{}" });
  }

  runWorker() {
    return this.request("/v1/worker/run-once", { method: "POST", body: "{}" });
  }
}
