from __future__ import annotations

import base64
from pathlib import Path
import time

from fastapi.testclient import TestClient

from search_agent.normalizer import sync_tree
from search_agent.web.app import create_app


def test_web_health_workspace_stats_search_ask_and_inspect(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "driver.py").write_text("def send_torque(torque):\n    return torque\n", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    assert client.get("/api/health").status_code == 401
    assert client.get("/api/health", headers=_auth()).json()["ok"] is True
    workspace = client.get("/api/workspace", headers=_auth()).json()
    stats = client.get("/api/stats", headers=_auth()).json()
    search = client.post("/api/search", json={"query": "send_torque", "limit": 5}, headers=_auth()).json()
    answer = client.post("/api/ask", json={"question": "send_torque", "limit": 5}, headers=_auth()).json()
    inspected = client.get("/api/inspect?path=driver.py", headers=_auth()).json()

    assert workspace["token_enabled"] is True
    assert stats["chunk_count"] >= 1
    assert search["hits"][0]["source_path"] == "driver.py"
    assert answer["citations"][0]["source_path"] == "driver.py"
    assert inspected["manifest"]["source_path"] == "driver.py"


def test_web_file_tree_node_edit_and_path_safety(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "note.txt").write_text("original source", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized))

    tree = client.get("/api/files/tree?kind=source").json()
    source_node = client.get("/api/files/node?kind=source&path=note.txt").json()
    normalized_node = client.get("/api/files/node?kind=normalized&path=note.txt.md").json()

    assert tree["entries"][0]["path"] == "note.txt"
    assert source_node["readable"] is True
    assert source_node["editable"] is False
    assert normalized_node["editable"] is True

    rejected = client.put(
        "/api/files/node",
        json={"kind": "source", "path": "note.txt", "content": "bad"},
    )
    assert rejected.status_code == 403

    saved = client.put(
        "/api/files/node",
        json={"kind": "normalized", "path": "note.txt.md", "content": "# Edited\n"},
    )
    assert saved.status_code == 200
    assert (normalized / "note.txt.md").read_text(encoding="utf-8") == "# Edited\n"

    escape = client.get("/api/files/node?kind=normalized&path=../outside.txt")
    assert escape.status_code == 400


def test_web_jobs_run_sync_and_index(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "guide.md").write_text("IMU calibration guide", encoding="utf-8")
    client = TestClient(create_app(source_root=source, normalized_root=normalized))

    sync_job = client.post("/api/jobs", json={"type": "sync", "options": {}}).json()
    sync_done = _wait_job(client, sync_job["job_id"])
    assert sync_done["status"] == "completed"
    assert (normalized / "index.sqlite").exists()

    (normalized / "index.sqlite").unlink()
    index_job = client.post("/api/jobs", json={"type": "index", "options": {}}).json()
    index_done = _wait_job(client, index_job["job_id"])
    assert index_done["status"] == "completed"
    assert (normalized / "index.sqlite").exists()
    jobs = client.get("/api/jobs").json()
    assert jobs["count"] == 2


def test_web_token_rejects_invalid_token(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    missing = client.get("/api/workspace")
    invalid = client.get("/api/workspace", headers={"Authorization": "Bearer wrong"})
    static = client.get("/")

    assert missing.status_code == 401
    assert invalid.status_code == 403
    assert static.status_code == 200
    assert "Search Agent" in static.text


def test_web_model_config_masks_secrets_and_updates_env(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    env_file = tmp_path / ".env"
    source.mkdir()
    env_file.write_text("DEEPSEEK_API_KEY=old-secret\nDEEPSEEK_MODEL=old-model\n", encoding="utf-8")
    client = TestClient(create_app(source_root=source, normalized_root=normalized, env_file=env_file, api_token="secret"))

    before = client.get("/api/config/model", headers=_auth()).json()
    assert before["deepseek"]["api_key_configured"] is True
    assert "old-secret" not in str(before)

    updated = client.put(
        "/api/config/model",
        headers=_auth(),
        json={
            "deepseek_api_key": "new-secret",
            "deepseek_base_url": "https://example.test",
            "deepseek_model": "answer-model",
            "deepseek_planner_model": "planner-model",
            "vision_model": "vision-model",
        },
    )
    assert updated.status_code == 200
    data = updated.json()
    assert data["deepseek"]["api_key_configured"] is True
    assert data["deepseek"]["base_url"] == "https://example.test"
    assert data["deepseek"]["model"] == "answer-model"
    assert "new-secret" not in str(data)

    text = env_file.read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=new-secret" in text
    assert "DEEPSEEK_PLANNER_MODEL=planner-model" in text
    assert "VISION_MODEL=vision-model" in text


def test_web_memory_and_agent_files_are_saved_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    memory = client.post(
        "/api/memory",
        headers=_auth(),
        json={
            "title": "IMU 安装偏好",
            "kind": "preference",
            "tags": ["IMU", "安装"],
            "content": "用户希望优先保留 IMU 安装方向和线缆走向的证据。",
        },
    )
    assert memory.status_code == 200
    memory_data = memory.json()
    assert memory_data["path"].startswith("_agent_workspace/memory/")

    listed = client.get("/api/memory", headers=_auth()).json()
    assert listed["items"][0]["title"] == "IMU 安装偏好"

    agent_file = client.post(
        "/api/agent-files",
        headers=_auth(),
        json={
            "path": "plans/imu_plan.md",
            "tags": ["计划"],
            "content": "# IMU Plan\n\n保留安装方向证据。",
        },
    )
    assert agent_file.status_code == 200
    assert agent_file.json()["path"] == "_agent_workspace/files/plans/imu_plan.md"

    search = client.post("/api/search", headers=_auth(), json={"query": "线缆走向", "limit": 5}).json()
    assert search["hits"][0]["evidence_type"] == "memory"
    assert search["hits"][0]["source_path"].startswith("_agent_workspace/memory/")


def test_web_secrets_are_masked_and_not_indexed_as_memory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    rejected = client.post(
        "/api/memory",
        headers=_auth(),
        json={"title": "key", "content": "帮我记一下我的 apikey 是 sk-abc123456789", "tags": []},
    )
    assert rejected.status_code == 400

    saved = client.post(
        "/api/secrets",
        headers=_auth(),
        json={
            "name": "我的 OpenAI API Key",
            "scope": "openai",
            "tags": ["api"],
            "value": "sk-abc123456789",
        },
    )
    assert saved.status_code == 200
    data = saved.json()
    assert data["masked_value"].startswith("sk-a")
    assert "sk-abc123456789" not in str(data)

    listed = client.get("/api/secrets", headers=_auth()).json()
    assert listed["count"] == 1
    assert listed["permission"] == "high"
    assert "sk-abc123456789" in str(listed)

    low = client.get("/api/public/secrets", headers=_auth()).json()
    assert low["permission"] == "low"
    assert "sk-abc123456789" not in str(low)
    assert "masked_value" in low["items"][0]

    search = client.post("/api/search", headers=_auth(), json={"query": "abc123456789", "limit": 5}).json()
    assert search["count"] == 0


def test_web_chat_single_entry_routes_tools(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "imu.md").write_text("IMU 校准流程和安装方向检查。", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    secret = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "帮我记一下我的 apikey 是 sk-chat123456789", "limit": 5},
    )
    assert secret.status_code == 200
    assert secret.json()["action"] == "save_secret"
    assert "sk-chat123456789" in str(client.get("/api/secrets", headers=_auth()).json())
    no_leak = client.post("/api/search", headers=_auth(), json={"query": "chat123456789", "limit": 5}).json()
    assert no_leak["count"] == 0

    memory = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "记住 IMU 安装方向要优先检查线缆朝向", "limit": 5},
    )
    assert memory.status_code == 200
    assert memory.json()["action"] == "save_memory"
    memory_search = client.post("/api/search", headers=_auth(), json={"query": "线缆朝向", "limit": 5}).json()
    assert memory_search["count"] >= 1

    search = client.post("/api/chat", headers=_auth(), json={"message": "搜索 IMU 校准", "limit": 5}).json()
    assert search["action"] == "search"
    assert search["result"]["count"] >= 1

    sent = client.post("/api/chat", headers=_auth(), json={"message": "发送文件 IMU", "limit": 5}).json()
    assert sent["action"] == "send_file"
    assert sent["result"]["files"][0]["source_path"] == "imu.md"

    answer = client.post("/api/chat", headers=_auth(), json={"message": "IMU 怎么校准？", "limit": 5}).json()
    assert answer["action"] == "answer"
    assert any(item["source_path"] == "imu.md" for item in answer["result"]["citations"])


def test_web_uploads_are_stored_in_agent_inbox_and_indexed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    content = "拖拽上传的 IMU 接线说明，红线接 VIN，黑线接 GND。".encode("utf-8")
    uploaded = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "接线说明.txt",
            "content_base64": base64.b64encode(content).decode("ascii"),
            "tags": ["拖拽", "上传"],
        },
    )
    assert uploaded.status_code == 200
    data = uploaded.json()
    assert data["stored_path"].startswith("_agent_workspace/uploads/originals/")
    assert data["source_path"].startswith("_agent_workspace/uploads/originals/")
    assert (normalized / data["stored_path"]).exists()
    assert not (source / "接线说明.txt").exists()

    search = client.post("/api/search", headers=_auth(), json={"query": "红线 VIN", "limit": 5}).json()
    assert search["count"] >= 1
    assert search["hits"][0]["source_path"] == data["source_path"]


def _auth() -> dict[str, str]:
    return {"Authorization": "Bearer secret"}


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(50):
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in {"completed", "failed", "cancelled"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job_id}")
