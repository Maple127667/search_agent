import { ApiError, saveToken, storedToken } from "/assets/api.js";
import { handleError } from "/assets/errors.js";
import { setConnection } from "/assets/ui.js";

export function bindConnection(api) {
  const tokenInput = document.querySelector("#api-token");
  tokenInput.value = storedToken();
  updateTokenStatus();
  document.querySelector("#save-token").addEventListener("click", () => {
    saveToken(tokenInput.value);
    api.setToken(tokenInput.value);
    updateTokenStatus();
    checkHealth(api);
  });
  document.querySelector("#check-health").addEventListener("click", () => checkHealth(api));
  checkHealth(api);
}

function updateTokenStatus() {
  document.querySelector("#token-status").textContent = storedToken()
    ? "已配置"
    : "未配置";
}

async function checkHealth(api) {
  setConnection(false, "正在连接");
  try {
    await api.health();
    setConnection(true, "服务在线");
  } catch (error) {
    const unauthorized = error instanceof ApiError && error.status === 401;
    setConnection(false, unauthorized ? "需要 Token" : "服务离线");
    if (!unauthorized) handleError(error, "连接失败");
  }
}
