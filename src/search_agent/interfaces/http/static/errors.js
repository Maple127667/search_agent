import { notify } from "/assets/ui.js";

export function errorMessage(error, fallback = "操作失败") {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function handleError(error, fallback) {
  notify(errorMessage(error, fallback), true);
}
