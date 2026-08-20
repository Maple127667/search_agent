export function filename(uri = "") {
  try {
    return decodeURIComponent(uri.split("/").pop());
  } catch {
    return uri.split("/").pop();
  }
}

export function shortId(value = "") {
  return value.length > 13 ? `${value.slice(0, 10)}…` : value;
}

export function formatScore(value) {
  return Number.isFinite(value) ? value.toFixed(3) : "—";
}

export function formatDuration(value) {
  return value >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${value.toFixed(1)}ms`;
}

export function formatBytes(value) {
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 ** 2).toFixed(1)} MB`;
}
