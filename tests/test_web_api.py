from __future__ import annotations

import base64
import json
from pathlib import Path
import sqlite3
import tomllib
import time

import pytest
from fastapi.testclient import TestClient

from search_agent.cli import migrate_legacy_web_source_root, resolve_web_roots
from search_agent.indexer import build_index
from search_agent.normalizer import sync_tree
from search_agent.token_usage import record_token_usage
from search_agent.web.app import create_app
from search_agent.web_search import WebSearchResult
from search_agent.benchmark import BENCHMARK_THRESHOLD, benchmark_scope_check_count


class FakeWebSearchClient:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, *, limit: int = 5) -> list[WebSearchResult]:
        self.queries.append(query)
        return [
            WebSearchResult(
                title="External Manual",
                url="https://example.com/manual",
                snippet="ExternalOnlyTerm public reference.",
            )
        ][:limit]


class FakeVisionUploadClient:
    model = "fake-upload-vision"

    def chat(self, messages, *, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        return json.dumps(
            {
                "summary": "上传图片中可见 IMU 安装标签。",
                "description": "图像包含 IMU 模块、方向标识和上传测试文字。",
                "ocr": "UPLOAD-IMAGE-OCR IMU FRONT",
                "tags": ["upload_image", "ocr", "imu"],
                "objects": ["IMU module", "label"],
                "visible_text": ["UPLOAD-IMAGE-OCR", "IMU FRONT"],
                "segments": [{"time": "image", "description": "上传图片的静态 OCR 与可见对象。"}],
            },
            ensure_ascii=False,
        )


class FakeRouterTitleClient:
    def chat(self, messages, *, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        system = str(messages[0].get("content") or "")
        if "会话命名器" in system:
            return json.dumps({"title": "IMU 安装资料"}, ensure_ascii=False)
        return json.dumps({"action": "conversation", "args": {"message": "你好"}}, ensure_ascii=False)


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


def test_web_stats_returns_llm_token_usage_by_task_and_model(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))
    record_token_usage(
        normalized,
        task_category="qa",
        model="answer-model",
        stage="answer",
        usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    )
    record_token_usage(
        normalized,
        task_category="normalization",
        model="vision-model",
        stage="normalize",
        usage={"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
    )

    stats = client.get("/api/stats", headers=_auth()).json()

    usage = stats["token_usage"]
    assert usage["total"]["total_tokens"] == 40
    assert usage["by_task"]["qa"]["total_tokens"] == 14
    assert usage["by_task"]["normalization"]["total_tokens"] == 26
    assert usage["by_model"]["vision-model"]["total_tokens"] == 26
    assert usage["by_task_model"]["normalization"]["vision-model"]["calls"] == 1


def test_web_capabilities_expose_contract_for_external_clients(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    unauthorized = client.get("/api/capabilities")
    capabilities = client.get("/api/capabilities", headers=_auth()).json()

    assert unauthorized.status_code == 401
    assert capabilities["interfaces"]["chat"] == "/api/chat"
    assert capabilities["interfaces"]["stateless_ask"] == "/api/chat"
    assert capabilities["context_policy"]["stateless_chat"].startswith("POST /api/chat never auto-injects")
    assert capabilities["storage_model"]["source_policy"] == "read_only"
    assert "benchmark" in capabilities["storage_model"]["background_jobs"]
    assert {
        "select_entry",
        "compose_message",
        "save_secret",
        "save_memory",
        "save_file",
        "save_query_expansion",
        "build_index",
        "retrieve",
        "read_evidence",
        "compose_answer",
        "llm_config_warning",
    }.issubset(set(capabilities["chat_tools"]))
    assert ".pdf" in capabilities["supported_inputs"]["documents"]
    assert ".docx" in capabilities["supported_inputs"]["documents"]
    assert ".docm" in capabilities["supported_inputs"]["documents"]
    assert ".pptm" in capabilities["supported_inputs"]["documents"]
    assert ".xlsx" in capabilities["supported_inputs"]["spreadsheets"]
    assert ".xltx" in capabilities["supported_inputs"]["spreadsheets"]
    assert ".xls" in capabilities["supported_inputs"]["spreadsheets"]
    assert ".html" in capabilities["supported_inputs"]["web_pages"]
    assert ".htm" in capabilities["supported_inputs"]["web_pages"]
    assert ".dockerignore" in capabilities["supported_inputs"]["config"]
    assert ".jsonl" in capabilities["supported_inputs"]["structured_data"]
    assert ".ndjson" in capabilities["supported_inputs"]["structured_data"]
    assert ".ipynb" in capabilities["supported_inputs"]["notebooks"]
    assert ".zip" in capabilities["supported_inputs"]["archives"]
    assert ".tar.gz" in capabilities["supported_inputs"]["archives"]
    assert "AcroForm form fields" in capabilities["normalization"]["pdf"]
    assert "tables" in capabilities["normalization"]["pdf"]
    assert "text annotations" in capabilities["normalization"]["pdf"]
    assert "tracked changes" in capabilities["normalization"]["word"]
    assert "content controls" in capabilities["normalization"]["word"]
    assert "comments" in capabilities["normalization"]["presentation"]
    assert "hidden sheet states" in capabilities["normalization"]["excel"]
    assert "data validations" in capabilities["normalization"]["excel"]
    assert "pivot tables" in capabilities["normalization"]["excel"]
    assert "charts" in capabilities["normalization"]["excel"]
    assert "defined names" in capabilities["normalization"]["excel"]
    assert "defined range previews" in capabilities["normalization"]["excel"]
    assert "5 second frame sampling by default" in capabilities["normalization"]["video"]
    assert capabilities["benchmark"]["threshold"] == BENCHMARK_THRESHOLD
    assert capabilities["benchmark"]["current_scope_checks"] == benchmark_scope_check_count()


def test_web_static_console_is_not_cached(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    index = client.get("/")
    script = client.get("/assets/app.js")
    health = client.get("/api/health", headers=_auth())

    assert index.status_code == 200
    assert script.status_code == 200
    assert index.headers["cache-control"] == "no-store, max-age=0"
    assert script.headers["cache-control"] == "no-store, max-age=0"
    assert health.headers.get("cache-control") != "no-store, max-age=0"


def test_web_default_roots_are_isolated_under_data_folder(tmp_path: Path) -> None:
    source_root, normalized_root = resolve_web_roots(data_root=tmp_path / "data")
    assert source_root == tmp_path / "data" / "files"
    assert normalized_root == tmp_path / "data" / "normalized"

    client = TestClient(create_app(source_root=source_root, normalized_root=normalized_root))
    workspace = client.get("/api/workspace").json()

    assert Path(workspace["source_root"]) == source_root.resolve()
    assert Path(workspace["files_root"]) == source_root.resolve()
    assert Path(workspace["normalized_root"]) == normalized_root.resolve()
    assert Path(workspace["data_root"]) == (tmp_path / "data").resolve()
    assert source_root.exists()
    assert normalized_root.exists()


def test_web_migrates_legacy_data_source_to_files_root(tmp_path: Path) -> None:
    data = tmp_path / "data"
    legacy_source = data / "source"
    legacy_source.mkdir(parents=True)
    (legacy_source / "note.txt").write_text("legacy input", encoding="utf-8")

    files_root, _normalized_root = resolve_web_roots(data_root=data)
    migrate_legacy_web_source_root(data, files_root)

    assert files_root == data / "files"
    assert not legacy_source.exists()
    assert (files_root / "note.txt").read_text(encoding="utf-8") == "legacy input"


def test_web_resolve_roots_uses_config_current_root_and_shortcuts(tmp_path: Path) -> None:
    data = tmp_path / "data"
    current = tmp_path / "current_docs"
    config_file = tmp_path / "config.toml"
    current.mkdir()
    config_file.write_text(
        "\n".join(
            [
                "[workspace]",
                f"data_root = {json.dumps(str(data))}",
                f"current_root = {json.dumps(str(current))}",
                f"roots = [{json.dumps(str(data / 'files'))}, {json.dumps(str(current))}]",
            ]
        ),
        encoding="utf-8",
    )

    source_root, normalized_root = resolve_web_roots(config_file=config_file)

    assert source_root == current
    assert normalized_root.parent == data / "normalized" / "workspaces"


def test_web_rejects_nested_source_and_normalized_roots(tmp_path: Path) -> None:
    source = tmp_path / "data" / "source"
    nested_normalized = source / "normalized"
    with pytest.raises(ValueError, match="normalized_root must not be inside source_root"):
        create_app(source_root=source, normalized_root=nested_normalized)

    normalized = tmp_path / "data" / "normalized"
    nested_source = normalized / "source"
    with pytest.raises(ValueError, match="source_root must not be inside normalized_root"):
        create_app(source_root=nested_source, normalized_root=normalized)


def test_web_file_tree_node_edit_and_path_safety(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "note.txt").write_text("original source", encoding="utf-8")
    sync_tree(source, normalized)
    (source / "note.txt.manifest.json").write_text("{}", encoding="utf-8")
    (source / "note.txt.md").write_text("# generated mirror sidecar\n", encoding="utf-8")
    client = TestClient(create_app(source_root=source, normalized_root=normalized))

    tree = client.get("/api/files/tree?kind=source").json()
    files_tree = client.get("/api/files/tree?kind=files").json()
    source_node = client.get("/api/files/node?kind=source&path=note.txt").json()
    files_node = client.get("/api/files/node?kind=files&path=note.txt").json()
    normalized_node = client.get("/api/files/node?kind=normalized&path=note.txt.md").json()
    merged_node = client.get("/api/files/merged-node?path=note.txt").json()

    assert tree["entries"][0]["path"] == "note.txt"
    assert files_tree["entries"][0]["path"] == "note.txt"
    assert [entry["path"] for entry in tree["entries"]] == ["note.txt"]
    assert [entry["path"] for entry in files_tree["entries"]] == ["note.txt"]
    assert files_tree["entries"][0]["normalization_status"] == "normalized"
    assert files_tree["entries"][0]["normalization_label"] == "已归一化"
    assert files_tree["entries"][0]["normalized_path"] == "note.txt.md"
    assert source_node["readable"] is True
    assert files_node["readable"] is True
    assert source_node["editable"] is False
    assert files_node["editable"] is False
    assert normalized_node["editable"] is True
    assert merged_node["path"] == "note.txt"
    assert merged_node["source_node"]["content"] == "original source"
    assert merged_node["manifest"]["source_path"] == "note.txt"
    assert merged_node["normalized_node"]["path"] == "note.txt.md"
    assert merged_node["normalized_node"]["editable"] is True
    assert merged_node["attributes"]["source_path"] == "note.txt"
    assert merged_node["editable_kind"] == "normalized"
    assert merged_node["editable_path"] == "note.txt.md"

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

    delete_folder = client.delete("/api/files/node?path=.")
    assert delete_folder.status_code == 400

    deleted = client.delete("/api/files/node?path=note.txt")
    assert deleted.status_code == 200
    deleted_data = deleted.json()
    assert deleted_data["path"] == "note.txt"
    assert deleted_data["deleted_count"] >= 4
    assert not (source / "note.txt").exists()
    assert not (source / "note.txt.manifest.json").exists()
    assert not (source / "note.txt.md").exists()
    assert not (normalized / "note.txt.md").exists()
    assert not (normalized / "note.txt.manifest.json").exists()
    assert not (normalized / "attributes" / "note.txt.attributes.json").exists()
    assert client.get("/api/inspect?path=note.txt").status_code == 404
    search = client.post("/api/search", json={"query": "original source", "limit": 5}).json()
    assert search["count"] == 0


def test_web_source_tree_shows_project_dotfiles_but_hides_dot_directories(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / ".env.example").write_text("DOTFILE_WEB_TOKEN=enabled\n", encoding="utf-8")
    (source / ".gitignore").write_text("build/\n", encoding="utf-8")
    (source / ".git").mkdir()
    (source / ".git" / "config").write_text("hidden", encoding="utf-8")
    client = TestClient(create_app(source_root=source, normalized_root=normalized))

    tree = client.get("/api/files/tree?kind=source").json()
    paths = {item["path"] for item in tree["entries"]}
    env_node = client.get("/api/files/node?kind=source&path=.env.example").json()

    assert {".env.example", ".gitignore"}.issubset(paths)
    assert ".git" not in paths
    assert env_node["readable"] is True
    assert "DOTFILE_WEB_TOKEN" in env_node["content"]


def test_web_file_tree_reports_normalization_statuses(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "ok.txt").write_text("ok", encoding="utf-8")
    (source / "broken.txt").write_text("broken", encoding="utf-8")
    (source / "raw.txt").write_text("raw", encoding="utf-8")
    (source / "panel.png").write_bytes(_minimal_png_bytes())
    sync_tree(source, normalized)
    manifest_path = normalized / "broken.txt.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "failed"
    manifest["error"] = "test failure"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (normalized / "raw.txt.manifest.json").unlink()

    client = TestClient(create_app(source_root=source, normalized_root=normalized))
    tree = client.get("/api/files/tree?kind=files").json()
    statuses = {entry["path"]: entry for entry in tree["entries"]}

    assert statuses["ok.txt"]["normalization_status"] == "normalized"
    assert statuses["panel.png"]["normalization_status"] == "pending"
    assert statuses["panel.png"]["normalization_label"] == "待视觉归一化"
    assert statuses["broken.txt"]["normalization_status"] == "failed"
    assert statuses["broken.txt"]["normalization_error"] == "test failure"
    assert statuses["raw.txt"]["normalization_status"] == "missing"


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


def test_web_sync_defaults_to_llm_auto_and_falls_back_to_pending_media(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "panel.png").write_bytes(_minimal_png_bytes())
    client = TestClient(create_app(source_root=source, normalized_root=normalized, env_file=tmp_path / "missing.env"))

    sync_job = client.post("/api/jobs", json={"type": "sync", "options": {}}).json()
    sync_done = _wait_job(client, sync_job["job_id"])

    assert sync_done["status"] == "completed"
    assert sync_done["result"]["llm_normalize_effective"] is False
    assert sync_done["result"]["llm_status"]["mode"] == "auto_disabled_unconfigured"
    inspected = client.get("/api/inspect?path=panel.png").json()
    assert inspected["manifest"]["status"] == "pending"
    assert inspected["attributes"]["status"] == "pending"


def test_web_file_node_resync_rewrites_single_mirror_and_index(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "guide.md").write_text("# Guide\n\nFreshResyncToken\n", encoding="utf-8")
    sync_tree(source, normalized)
    (normalized / "guide.md.md").write_text("# stale mirror\n\nStaleMirrorToken\n", encoding="utf-8")
    build_index(normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized))

    job = client.post("/api/files/resync", json={"path": "guide.md", "llm_normalize": False}).json()
    done = _wait_job(client, job["job_id"])

    assert job["type"] == "resync_file"
    assert done["status"] == "completed"
    assert done["result"]["source_path"] == "guide.md"
    assert "FreshResyncToken" in (normalized / "guide.md.md").read_text(encoding="utf-8")
    assert client.post("/api/search", json={"query": "FreshResyncToken", "limit": 5}).json()["count"] == 1
    assert client.post("/api/search", json={"query": "StaleMirrorToken", "limit": 5}).json()["count"] == 0


def test_web_jobs_can_run_capability_benchmark(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    monkeypatch.setattr(
        "search_agent.web.app._run_benchmark_job",
        lambda _options: {"ok": True, "passed": 103, "total": 103, "pass_rate": 1.0, "threshold": 0.95},
    )
    client = TestClient(create_app(source_root=source, normalized_root=normalized))

    job = client.post("/api/jobs", json={"type": "benchmark", "options": {"summary_only": True}}).json()
    done = _wait_job(client, job["job_id"])

    assert job["type"] == "benchmark"
    assert done["status"] == "completed"
    assert done["result"]["ok"] is True
    assert done["result"]["passed"] == 103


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
            "web_search_enabled": "true",
            "web_search_provider": "duckduckgo",
            "web_search_timeout_seconds": "9",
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
    assert "WEB_SEARCH_ENABLED=true" in text
    assert "WEB_SEARCH_PROVIDER=duckduckgo" in text
    assert "WEB_SEARCH_TIMEOUT_SECONDS=9" in text


def test_web_model_config_persists_to_config_toml(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    env_file = tmp_path / ".env"
    config_file = tmp_path / "config.toml"
    source.mkdir()
    env_file.write_text("DEEPSEEK_API_KEY=env-secret\nDEEPSEEK_MODEL=env-model\n", encoding="utf-8")
    client = TestClient(create_app(source_root=source, normalized_root=normalized, env_file=env_file, config_file=config_file, api_token="secret"))

    updated = client.put(
        "/api/config/model",
        headers=_auth(),
        json={
            "deepseek_api_key": "toml-secret",
            "deepseek_base_url": "https://toml.example",
            "deepseek_model": "toml-model",
            "deepseek_planner_model": "toml-planner",
            "deepseek_answer_model": "toml-answer",
            "vision_model": "toml-vision",
            "web_search_enabled": "true",
            "web_search_provider": "duckduckgo",
            "web_search_timeout_seconds": "13",
        },
    )

    assert updated.status_code == 200
    data = updated.json()
    assert data["config_file"] == str(config_file.resolve())
    assert data["persistent_target"] == str(config_file.resolve())
    assert data["deepseek"]["model"] == "toml-model"
    assert data["deepseek"]["answer_model"] == "toml-answer"
    assert data["vision"]["model"] == "toml-vision"
    assert data["web_search"]["enabled"] is True
    assert "toml-secret" not in str(data)

    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert config["models"]["deepseek"]["api_key"] == "toml-secret"
    assert config["models"]["deepseek"]["base_url"] == "https://toml.example"
    assert config["models"]["deepseek"]["planner_model"] == "toml-planner"
    assert config["models"]["vision"]["model"] == "toml-vision"
    assert config["web_search"]["enabled"] is True
    assert config["web_search"]["timeout_seconds"] == 13
    assert "toml-secret" not in env_file.read_text(encoding="utf-8")


def test_web_ui_config_persists_to_config_toml(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    config_file = tmp_path / "config.toml"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, config_file=config_file, api_token="secret"))

    saved = client.put(
        "/api/config/ui",
        headers=_auth(),
        json={
            "theme": "pink-white",
            "files_panel_width": 640,
            "process_center": {"left": 120, "top": 360},
        },
    )

    assert saved.status_code == 200
    data = saved.json()
    assert data["persistent"] is True
    assert data["ui"]["theme"] == "pink-white"
    assert data["ui"]["files_panel_width"] == 640
    assert data["ui"]["process_center"]["left"] == 120
    assert data["ui"]["process_center"]["top"] == 360

    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert config["ui"]["theme"] == "pink-white"
    assert config["ui"]["files_panel_width"] == 640
    assert config["ui"]["process_center"]["left"] == 120
    assert config["ui"]["process_center"]["top"] == 360

    loaded = client.get("/api/config/ui", headers=_auth()).json()
    assert loaded["ui"] == data["ui"]


def test_web_config_toml_is_generated_on_startup(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    source = data_root / "files"
    normalized = data_root / "normalized"
    env_file = tmp_path / ".env"
    config_file = tmp_path / "config.toml"
    source.mkdir(parents=True)
    assert not config_file.exists()

    client = TestClient(
        create_app(
            source_root=source,
            normalized_root=normalized,
            env_file=env_file,
            config_file=config_file,
            api_token="secret",
            host="127.0.0.1",
            port=9090,
        )
    )
    workspace = client.get("/api/workspace", headers=_auth()).json()

    assert config_file.exists()
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert config["server"]["host"] == "127.0.0.1"
    assert config["server"]["port"] == 9090
    assert config["server"]["api_token"] == "secret"
    assert Path(config["workspace"]["data_root"]) == data_root.resolve()
    assert Path(config["workspace"]["current_root"]) == source.resolve()
    assert [Path(item) for item in config["workspace"]["roots"]] == [source.resolve()]
    assert "source_root" not in config["workspace"]
    assert "normalized_root" not in config["workspace"]
    assert "default_source_root" not in config["workspace"]
    assert "normalized_base_root" not in config["workspace"]
    assert config["ui"]["theme"] == "gradient-white"
    assert config["ui"]["files_panel_width"] == 520
    assert config["models"]["deepseek"]["model"] == "deepseek-v4-pro"
    assert config["web_search"]["provider"] == "duckduckgo"
    assert workspace["config_file"] == str(config_file.resolve())


def test_web_invalid_llm_key_degrades_to_json_warning(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    env_file = tmp_path / ".env"
    source.mkdir()
    (source / "note.md").write_text("Search Agent token 是 local-dev-token。", encoding="utf-8")
    env_file.write_text(
        "DEEPSEEK_API_KEY=https://ai-gateway.example/v1\n"
        "DEEPSEEK_BASE_URL=https://ai-gateway.example/v1\n"
        "DEEPSEEK_ANSWER_MODEL=reasoner\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, env_file=env_file, api_token="secret"))

    config = client.get("/api/config/model", headers=_auth()).json()
    assert config["deepseek"]["api_key_configured"] is False
    assert "looks like a URL" in config["deepseek"]["api_key_error"]

    response = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "Search Agent token 是什么？", "limit": 5, "use_llm": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["action"] == "answer"
    assert data["llm_warnings"]
    assert any(item["name"] == "llm_config_warning" for item in data["tool_calls"])
    assert "local-dev-token" in data["message"]


def test_web_trace_logs_capture_chat_and_search_for_agent_debugging(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "imu.md").write_text("IMU 校准流程和安装方向检查。", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    chat_response = client.post("/api/chat", headers=_auth(), json={"message": "IMU 怎么校准？", "limit": 5})
    search_response = client.post("/api/search", headers=_auth(), json={"query": "IMU 校准", "limit": 5})
    traces = client.get("/api/logs/traces?limit=5", headers=_auth()).json()

    assert chat_response.status_code == 200
    assert search_response.status_code == 200
    assert traces["count"] >= 2
    assert traces["path"].endswith("_agent_workspace\\logs\\chat_traces.jsonl") or traces["path"].endswith("_agent_workspace/logs/chat_traces.jsonl")
    kinds = [item["kind"] for item in traces["items"]]
    assert "chat" in kinds
    assert "search" in kinds
    chat_trace = next(item for item in traces["items"] if item["kind"] == "chat")
    search_trace = next(item for item in traces["items"] if item["kind"] == "search")
    assert chat_trace["request"]["message"] == "IMU 怎么校准？"
    assert chat_trace["summary"]["tool_sequence"]
    assert chat_trace["response"]["tool_calls"]
    assert chat_trace["summary"]["hit_count"] >= 1
    assert search_trace["request"]["query"] == "IMU 校准"
    assert search_trace["response"]["hits"][0]["source_path"] == "imu.md"
    assert (normalized / "_agent_workspace" / "logs" / "chat_traces.jsonl").exists()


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


def test_web_workspace_root_can_be_switched_at_runtime(tmp_path: Path) -> None:
    source_a = tmp_path / "source_a"
    source_b = tmp_path / "source_b"
    normalized = tmp_path / "normalized"
    source_a.mkdir()
    source_b.mkdir()
    (source_b / "root_note.txt").write_text("DynamicRootNeedle lives here.", encoding="utf-8")
    client = TestClient(create_app(source_root=source_a, normalized_root=normalized, api_token="secret"))

    switched = client.put(
        "/api/workspace/root",
        headers=_auth(),
        json={"source_root": str(source_b)},
    )
    assert switched.status_code == 200
    workspace = switched.json()
    assert Path(workspace["source_root"]) == source_b.resolve()
    assert Path(workspace["current_root"]) == source_b.resolve()
    assert source_a.resolve() in [Path(item) for item in workspace["roots"]]
    assert source_b.resolve() in [Path(item) for item in workspace["roots"]]
    assert Path(workspace["normalized_root"]).parent.name == "workspaces"

    tree = client.get("/api/files/tree?kind=files", headers=_auth()).json()
    assert any(item["path"] == "root_note.txt" for item in tree["entries"])

    uploaded = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "chat.txt",
            "content_base64": base64.b64encode("Switched root upload".encode("utf-8")).decode("ascii"),
            "tags": [],
        },
    ).json()
    assert (source_b / uploaded["stored_path"]).exists()
    assert not (source_a / uploaded["stored_path"]).exists()
    assert (Path(workspace["normalized_root"]) / f"{uploaded['source_path']}.md").exists()


def test_web_workspace_root_switch_persists_to_config_toml(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    source_a = data_root / "files"
    source_b = tmp_path / "source_b"
    normalized = data_root / "normalized"
    config_file = tmp_path / "config.toml"
    source_a.mkdir(parents=True)
    source_b.mkdir()
    client = TestClient(create_app(source_root=source_a, normalized_root=normalized, config_file=config_file, api_token="secret"))

    switched = client.put(
        "/api/workspace/root",
        headers=_auth(),
        json={"source_root": str(source_b)},
    )

    assert switched.status_code == 200
    workspace = switched.json()
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    assert Path(config["workspace"]["data_root"]) == data_root.resolve()
    assert Path(config["workspace"]["current_root"]) == source_b.resolve()
    assert source_a.resolve() in [Path(item) for item in config["workspace"]["roots"]]
    assert source_b.resolve() in [Path(item) for item in config["workspace"]["roots"]]
    assert "source_root" not in config["workspace"]
    assert "normalized_root" not in config["workspace"]
    assert Path(workspace["normalized_root"]).parent.name == "workspaces"


def test_web_dynamic_directory_routes_memory_and_agent_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    chat_saved = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "帮我记一下我喜欢吃火锅", "limit": 5, "storage_directory": "饮食偏好"},
    )
    assert chat_saved.status_code == 200
    assert chat_saved.json()["result"]["path"].startswith("_agent_workspace/memory/饮食偏好/")

    direct_memory = client.post(
        "/api/memory",
        headers=_auth(),
        json={
            "title": "周报偏好",
            "kind": "note",
            "category": "周报资料",
            "tags": [],
            "content": "用户希望周报按自然周整理。",
        },
    )
    assert direct_memory.status_code == 200
    assert direct_memory.json()["path"].startswith("_agent_workspace/memory/周报资料/")

    agent_file = client.post(
        "/api/agent-files",
        headers=_auth(),
        json={"path": "summary.md", "directory": "周报资料", "content": "# Summary\n\n周报资料归档。", "tags": []},
    )
    assert agent_file.status_code == 200
    assert agent_file.json()["path"] == "_agent_workspace/files/周报资料/summary.md"


def test_web_secrets_are_masked_and_not_indexed_as_memory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    rejected = client.post(
        "/api/memory",
        headers=_auth(),
        json={"title": "key", "content": "帮我记一下我的 apikey 是 " + "sk-" + "abc123456789", "tags": []},
    )
    assert rejected.status_code == 400

    saved = client.post(
        "/api/secrets",
        headers=_auth(),
        json={
            "name": "我的 OpenAI API Key",
            "scope": "openai",
            "tags": ["api"],
            "value": "sk-" + "abc123456789",
        },
    )
    assert saved.status_code == 200
    data = saved.json()
    assert data["masked_value"].startswith("sk-a")
    assert "sk-" + "abc123456789" not in str(data)

    listed = client.get("/api/secrets", headers=_auth()).json()
    assert listed["count"] == 1
    assert listed["permission"] == "high"
    assert "sk-" + "abc123456789" in str(listed)

    low = client.get("/api/public/secrets", headers=_auth()).json()
    assert low["permission"] == "low"
    assert "sk-" + "abc123456789" not in str(low)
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

    hello = client.post("/api/chat", headers=_auth(), json={"message": "你好", "limit": 5}).json()
    assert hello["action"] == "conversation"
    assert [item["name"] for item in hello["tool_calls"]] == [
        "select_entry",
        "agent_entry_tool_request",
        "compose_message",
        "agent_entry_tool_executed",
    ]
    assert hello["tool_calls"][1]["result"]["tool_requests"][0]["tool"] == "conversation"
    assert hello["tool_calls"][-1]["result"]["tool"] == "conversation"
    assert hello["tool_calls"][0]["result"]["entry"] == "native_chat"
    assert hello["result"]["citations"] == []
    assert hello["result"]["answer"]
    assert "short_answer" not in hello["result"]
    assert "detail_answer" not in hello["result"]

    raw_secret = "sk-" + "chat123456789"
    secret = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "帮我记一下我的 apikey 是 " + raw_secret, "limit": 5},
    )
    assert secret.status_code == 200
    assert secret.json()["action"] == "save_secret"
    assert raw_secret not in str(secret.json()["tool_calls"])
    assert any(item["name"] == "agent_entry_tool_executed" for item in secret.json()["tool_calls"])
    assert raw_secret in str(client.get("/api/secrets", headers=_auth()).json())
    assert raw_secret not in str(client.get("/api/context", headers=_auth()).json())
    assert raw_secret not in str(client.get("/api/logs/traces?limit=5", headers=_auth()).json())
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
    assert search["tool_calls"][-1]["name"] == "agent_entry_tool_executed"
    assert search["tool_calls"][-1]["result"]["tool"] == "search"

    sent = client.post("/api/chat", headers=_auth(), json={"message": "发送文件 IMU", "limit": 5}).json()
    assert sent["action"] == "send_file"
    assert sent["result"]["files"][0]["source_path"] == "imu.md"
    assert sent["tool_calls"][-1]["name"] == "agent_entry_tool_executed"
    assert sent["tool_calls"][-1]["result"]["tool"] == "send_file"

    uploaded_style = client.post(
        "/api/chat",
        headers=_auth(),
        json={
            "message": "请找一下这个文件里的校准结论。\n\n已上传文件：imu.md（imu.md）。请把这些文件作为本次问题的证据。",
            "limit": 5,
        },
    ).json()
    assert uploaded_style["action"] == "answer"
    assert uploaded_style["result"]["citations"]
    tool_names = [item["name"] for item in uploaded_style["tool_calls"]]
    assert uploaded_style["tool_calls"][0]["name"] == "select_entry"
    assert uploaded_style["tool_calls"][0]["result"]["entry"] == "file_qa"
    assert tool_names.count("retrieve") >= 2
    assert "project_map" in tool_names
    assert "plan_queries" in tool_names
    assert "expand_queries" in tool_names
    assert "rank_evidence" in tool_names
    assert "verify_evidence" in tool_names
    assert "read_evidence" in tool_names
    assert "compose_answer" in tool_names

    answer = client.post("/api/chat", headers=_auth(), json={"message": "IMU 怎么校准？", "limit": 5}).json()
    assert answer["action"] == "answer"
    assert any(item["source_path"] == "imu.md" for item in answer["result"]["citations"])
    assert answer["tool_calls"][-1]["name"] == "agent_entry_tool_executed"
    assert answer["tool_calls"][-1]["result"]["tool"] == "answer"
    assert answer["result"]["answer"]
    assert answer["elapsed_ms"] >= 0
    assert answer["result"]["timing"]["request_total_ms"] >= 0
    assert answer["result"]["timing"]["agent_total_ms"] >= 0
    assert answer["result"]["timing"]["collection_ms"] >= 0
    assert answer["result"]["timing"]["file_read_ms"] >= 0
    assert answer["result"]["timing"]["compose_ms"] >= 0
    assert answer["result"]["timing"]["planning_llm_ms"] >= 0
    assert answer["result"]["timing"]["compose_llm_ms"] >= 0
    assert answer["result"]["timing"]["llm_ms"] >= 0
    assert answer["result"]["timing"]["llm_ms"] == (
        answer["result"]["timing"]["planning_llm_ms"] + answer["result"]["timing"]["compose_llm_ms"]
    )
    analyze_call = next(item for item in answer["tool_calls"] if item["name"] == "analyze_question")
    plan_call = next(item for item in answer["tool_calls"] if item["name"] == "plan_queries")
    assert analyze_call["result"]["llm_elapsed_ms"] >= 0
    assert plan_call["result"]["llm_elapsed_ms"] >= 0
    compose_call = next(item for item in answer["tool_calls"] if item["name"] == "compose_answer")
    assert compose_call["result"]["elapsed_ms"] >= 0
    assert compose_call["result"]["llm_elapsed_ms"] >= 0
    assert "short_answer" not in answer["result"]
    assert "detail_answer" not in answer["result"]
    assert "steps" in answer["result"]["evidence_chain"]


def test_web_chat_auto_classifies_saved_memory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    saved = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "记住我喜欢吃火锅", "limit": 5},
    ).json()

    assert saved["action"] == "save_memory"
    assert saved["result"]["category"] == "preferences"
    assert saved["result"]["path"].startswith("_agent_workspace/memory/preferences/")
    assert any(item["name"] == "storage_plan" for item in saved["tool_calls"])
    search = client.post("/api/search", headers=_auth(), json={"query": "火锅", "limit": 5}).json()
    assert search["hits"][0]["source_path"].startswith("_agent_workspace/memory/preferences/")


def test_web_chat_followup_uses_history_context(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "driver.py").write_text("def send_torque(value):\n    return value\n", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    first = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "Where is send_torque defined?", "limit": 5},
    ).json()
    followup = client.post(
        "/api/chat",
        headers=_auth(),
        json={
            "message": "Where is it defined exactly?",
            "limit": 5,
            "history": [
                {"role": "user", "content": "Where is send_torque defined?"},
                {
                    "role": "assistant",
                    "content": first["message"],
                    "action": first["action"],
                    "result": first["result"],
                },
            ],
        },
    ).json()

    assert followup["action"] == "answer"
    assert any(item["name"] == "conversation_context" for item in followup["tool_calls"])
    assert "send_torque" in followup["message"]
    assert "driver.py" in followup["message"]
    assert any(item["source_path"] == "driver.py" for item in followup["result"]["citations"])


def test_web_chat_is_stateless_and_context_must_be_passed_explicitly(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text("def apply_limit(value):\n    return min(value, 10)\n", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    first = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "Where is apply_limit defined?", "limit": 5},
    ).json()
    assert first["context"]["source"] == "context.sqlite"

    stored_context = client.get("/api/context", headers=_auth()).json()
    assert stored_context["count"] == 2
    assert stored_context["source"] == "context.sqlite"
    assert stored_context["policy"] == "stateless_chat_explicit_context"
    assert any("apply_limit" in item["content"] for item in stored_context["items"])

    followup = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "Where is it defined exactly?", "limit": 5},
    ).json()
    assert not any(item["name"] == "conversation_context" for item in followup["tool_calls"])

    contextual_followup = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "Where is it defined exactly?", "limit": 5, "history": stored_context["items"]},
    ).json()

    assert contextual_followup["action"] == "answer"
    assert any(item["name"] == "conversation_context" for item in contextual_followup["tool_calls"])
    assert "apply_limit" in contextual_followup["message"]
    assert any(item["source_path"] == "control.py" for item in contextual_followup["result"]["citations"])


def test_web_chat_sessions_are_isolated_and_persisted_in_sqlite(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "driver.py").write_text("def send_torque(value):\n    return value\n", encoding="utf-8")
    (source / "control.py").write_text("def apply_limit(value):\n    return min(value, 10)\n", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    session_a = client.post("/api/sessions", headers=_auth(), json={"title": "扭矩会话"}).json()
    session_b = client.post("/api/sessions", headers=_auth(), json={"title": "限幅会话"}).json()
    assert session_a["session_id"] != session_b["session_id"]

    client.post(
        "/api/chat",
        headers=_auth(),
        json={"session_id": session_a["session_id"], "message": "Where is send_torque defined?", "limit": 5},
    )
    client.post(
        "/api/chat",
        headers=_auth(),
        json={"session_id": session_b["session_id"], "message": "Where is apply_limit defined?", "limit": 5},
    )

    context_a = client.get(f"/api/context?session_id={session_a['session_id']}", headers=_auth()).json()
    context_b = client.get(f"/api/context?session_id={session_b['session_id']}", headers=_auth()).json()
    assert context_a["count"] == 2
    assert context_b["count"] == 2
    assert any("send_torque" in item["content"] for item in context_a["items"])
    assert not any("apply_limit" in item["content"] for item in context_a["items"])
    assert any("apply_limit" in item["content"] for item in context_b["items"])
    assert not any("send_torque" in item["content"] for item in context_b["items"])

    db_path = normalized / "_agent_workspace" / "context.sqlite"
    assert db_path.exists()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0] >= 2
        assert conn.execute("SELECT COUNT(*) FROM chat_context WHERE session_id = ?", (session_a["session_id"],)).fetchone()[0] == 2

    reopened = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))
    persisted = reopened.get(f"/api/context?session_id={session_a['session_id']}", headers=_auth()).json()
    assert persisted["count"] == 2
    assert persisted["session"]["title"] == "扭矩会话"


def test_web_chat_uses_llm_to_title_new_session(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    env_file = tmp_path / ".env"
    source.mkdir()
    sync_tree(source, normalized)
    env_file.write_text("DEEPSEEK_API_KEY=fake-key\n", encoding="utf-8")
    monkeypatch.setattr("search_agent.web.app._planner_client", lambda *_args, **_kwargs: FakeRouterTitleClient())
    monkeypatch.setattr("search_agent.web.app._answer_client", lambda *_args, **_kwargs: FakeRouterTitleClient())
    client = TestClient(create_app(source_root=source, normalized_root=normalized, env_file=env_file, api_token="secret"))
    session = client.post("/api/sessions", headers=_auth(), json={"title": "新会话"}).json()

    response = client.post(
        "/api/chat",
        headers=_auth(),
        json={"session_id": session["session_id"], "message": "帮我分析 IMU 安装资料", "use_llm": True},
    ).json()

    assert response["context"]["session"]["title"] == "IMU 安装资料"


def test_web_chat_accepts_explicit_context_list(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "driver.py").write_text("def send_torque(value):\n    return value\n", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    response = client.post(
        "/api/chat",
        headers=_auth(),
        json={
            "message": "Where is it defined exactly?",
            "limit": 5,
            "context": [
                {"role": "user", "content": "Where is send_torque defined?"},
                {"role": "assistant", "content": "send_torque is in driver.py."},
            ],
        },
    ).json()

    assert response["action"] == "answer"
    assert any(item["name"] == "conversation_context" for item in response["tool_calls"])
    assert any(item["source_path"] == "driver.py" for item in response["result"]["citations"])
    persisted = client.get("/api/context", headers=_auth()).json()
    assert persisted["source"] == "context.sqlite"
    assert persisted["count"] == 2


def test_web_chat_can_save_retrieval_knowledge_and_reuse_it(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "robot.py").write_text("def open_gripper():\n    return True\n", encoding="utf-8")
    sync_tree(source, normalized)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    saved = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "以后把 夹爪 当作 gripper 搜索", "limit": 5},
    ).json()
    answer = client.post("/api/chat", headers=_auth(), json={"message": "夹爪控制在哪里？", "limit": 5}).json()

    assert saved["action"] == "save_knowledge"
    assert saved["result"]["path"] == "_agent_workspace/knowledge/query_expansions.json"
    assert any(item["name"] == "save_query_expansion" for item in saved["tool_calls"])
    assert "gripper" in " ".join(
        next(item for item in answer["tool_calls"] if item["name"] == "expand_queries")["result"]["queries"]
    ).casefold()
    assert any(item["source_path"] == "robot.py" for item in answer["result"]["citations"])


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
    assert data["stored_path"].endswith("/接线说明.txt")
    assert data["source_path"].endswith("/接线说明.txt")
    assert (source / data["stored_path"]).exists()
    assert (normalized / f"{data['source_path']}.md").exists()
    assert not (source / "接线说明.txt").exists()

    search = client.post("/api/search", headers=_auth(), json={"query": "红线 VIN", "limit": 5}).json()
    assert search["count"] >= 1
    assert search["hits"][0]["source_path"] == data["source_path"]


def test_web_upload_preserves_original_filename_and_dedupes_conflicts(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    first = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "周报_2026-04-17.md",
            "content_base64": base64.b64encode("第一版周报".encode("utf-8")).decode("ascii"),
            "storage_directory": "周报资料",
        },
    ).json()
    duplicate = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "周报_2026-04-17.md",
            "content_base64": base64.b64encode("第一版周报".encode("utf-8")).decode("ascii"),
            "storage_directory": "周报资料",
        },
    ).json()
    conflict = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "周报_2026-04-17.md",
            "content_base64": base64.b64encode("第二版周报".encode("utf-8")).decode("ascii"),
            "storage_directory": "周报资料",
        },
    ).json()

    assert first["stored_path"].endswith("/周报资料/周报_2026-04-17.md")
    assert first["stored_path"] == duplicate["stored_path"]
    assert conflict["stored_path"].startswith("_agent_workspace/uploads/originals/周报资料/周报_2026-04-17_")
    assert conflict["stored_path"].endswith(".md")


def test_web_uploads_preserve_gb18030_chinese_text(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    text = "中文上传验收：红线接 VIN，黑线接 GND，备注是周报资料。"
    response = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "中文说明_gbk.txt",
            "content_base64": base64.b64encode(text.encode("gb18030")).decode("ascii"),
            "tags": ["中文", "编码"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    inspected = client.get(f"/api/inspect?path={data['source_path']}", headers=_auth()).json()
    attrs = inspected["attributes"]
    assert "encoding:gb18030" in attrs["tags"]
    assert any("中文上传验收" in chunk["text"] for chunk in attrs["chunks"])

    merged = client.get(f"/api/files/merged-node?path={data['source_path']}", headers=_auth()).json()
    assert "中文上传验收" in merged["source_node"]["content"]
    assert merged["source_node"]["encoding"] == "gb18030"
    assert "中文上传验收" in merged["normalized_node"]["content"]

    search = client.post("/api/search", headers=_auth(), json={"query": "中文上传验收 黑线 GND", "limit": 5}).json()
    assert search["count"] >= 1
    assert search["hits"][0]["source_path"] == data["source_path"]


def test_web_chat_accepts_text_and_file_attachments_together(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    response = client.post(
        "/api/chat",
        headers=_auth(),
        json={
            "message": "这份文件是第 12 周周报，请回答里面的关键数字。",
            "limit": 5,
            "storage_directory": "周报资料",
            "attachments": [
                {
                    "filename": "weekly.txt",
                    "content_base64": base64.b64encode("第 12 周周报：完成 7 个任务，遗留 2 个风险。".encode("utf-8")).decode("ascii"),
                    "tags": ["周报"],
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["attachments"][0]["stored_path"].startswith("_agent_workspace/uploads/originals/周报资料/")
    assert any(item["name"] == "receive_attachments" for item in data["tool_calls"])
    assert (source / data["attachments"][0]["stored_path"]).exists()

    inspected = client.get(f"/api/inspect?path={data['attachments'][0]['source_path']}", headers=_auth()).json()
    chunks = inspected["attributes"]["chunks"]
    assert any("用户随附件提交的文字指导" in chunk["text"] for chunk in chunks)
    assert any("第 12 周周报" in chunk["text"] for chunk in chunks)


def test_web_uploads_are_auto_classified_by_file_type(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    uploaded = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "metrics.csv",
            "content_base64": base64.b64encode(b"name,value\nactive,42\n").decode("ascii"),
            "tags": [],
        },
    ).json()

    assert uploaded["category"] == "spreadsheets"
    assert uploaded["stored_path"].startswith("_agent_workspace/uploads/originals/spreadsheets/")
    assert "spreadsheets" in uploaded["tags"]


def test_web_uploads_can_use_dynamic_storage_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    uploaded = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "note.txt",
            "content_base64": base64.b64encode("周报第 12 周内容".encode("utf-8")).decode("ascii"),
            "tags": [],
            "storage_directory": "周报资料",
        },
    ).json()

    assert uploaded["category"] == "周报资料"
    assert uploaded["stored_path"].startswith("_agent_workspace/uploads/originals/周报资料/")
    assert "周报资料" in uploaded["tags"]


def test_web_image_upload_with_llm_normalize_is_ocr_searchable(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    monkeypatch.setattr(
        "search_agent.web.app.OpenAICompatibleClient.from_env",
        staticmethod(lambda **_kwargs: FakeVisionUploadClient()),
    )
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    uploaded = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "panel.png",
            "content_base64": base64.b64encode(_minimal_png_bytes()).decode("ascii"),
            "tags": ["panel"],
            "llm_normalize": True,
        },
    )

    assert uploaded.status_code == 200
    data = uploaded.json()
    assert data["status"] == "active"
    assert "llm_normalized" in data["tags"]
    search = client.post("/api/search", headers=_auth(), json={"query": "UPLOAD-IMAGE-OCR", "limit": 5}).json()
    assert search["count"] >= 1
    assert search["hits"][0]["source_path"] == data["source_path"]
    assert search["hits"][0]["evidence_type"] == "media"
    inspected = client.get(f"/api/inspect?path={data['source_path']}", headers=_auth()).json()
    assert inspected["attributes"]["ocr"] == "UPLOAD-IMAGE-OCR IMU FRONT"


def test_web_image_upload_uses_llm_by_default_when_configured(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    monkeypatch.setattr(
        "search_agent.web.app.OpenAICompatibleClient.from_env",
        staticmethod(lambda **_kwargs: FakeVisionUploadClient()),
    )
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    uploaded = client.post(
        "/api/uploads",
        headers=_auth(),
        json={
            "filename": "panel.png",
            "content_base64": base64.b64encode(_minimal_png_bytes()).decode("ascii"),
            "tags": ["panel"],
        },
    )

    assert uploaded.status_code == 200
    data = uploaded.json()
    assert data["status"] == "active"
    assert "llm_normalized" in data["tags"]
    assert client.post("/api/search", headers=_auth(), json={"query": "UPLOAD-IMAGE-OCR", "limit": 5}).json()["count"] >= 1


def test_web_chat_counts_uploaded_documents_with_generic_aggregation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    for day in ("2026-04-17", "2026-04-24", "2026-05-31"):
        content = f"# 本周工作概览\n\n{day} 完成了核心功能。\n\n# 项目进展\n\n- 进展记录\n".encode("utf-8")
        response = client.post(
            "/api/uploads",
            headers=_auth(),
            json={
                "filename": f"{day}.md",
                "content_base64": base64.b64encode(content).decode("ascii"),
                "tags": ["weekly"],
            },
        )
        assert response.status_code == 200

    answer = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "我一共有几周的周报", "limit": 10},
    ).json()

    assert answer["action"] == "answer"
    assert " 3 " in answer["message"]
    tool_names = [item["name"] for item in answer["tool_calls"]]
    assert "analyze_question" in tool_names
    assert "project_map" in tool_names
    assert "expand_queries" in tool_names
    assert "rank_evidence" in tool_names
    assert "verify_evidence" in tool_names
    assert "aggregate_evidence" in tool_names
    assert "aggregate_evidence" in answer["result"]["hits"][0]["reason"]


def test_web_chat_can_use_web_search_tool(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    env_file = tmp_path / ".env"
    source.mkdir()
    env_file.write_text("WEB_SEARCH_ENABLED=true\n", encoding="utf-8")
    sync_tree(source, normalized)
    fake = FakeWebSearchClient()
    monkeypatch.setattr("search_agent.web.app.web_search_client_from_env", lambda _env_file: fake)
    client = TestClient(create_app(source_root=source, normalized_root=normalized, env_file=env_file, api_token="secret"))

    answer = client.post(
        "/api/chat",
        headers=_auth(),
        json={"message": "ExternalOnlyTerm 是什么？", "limit": 5, "use_web_search": True},
    ).json()

    assert fake.queries
    assert answer["action"] == "answer"
    assert answer["result"]["web_citations"][0]["url"] == "https://example.com/manual"
    assert [item["args"]["stage"] for item in answer["tool_calls"] if item["name"] == "web_search"] == [
        "expand_queries",
        "compose_answer",
    ]


def test_web_chat_job_exposes_live_tool_events(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="secret"))

    submitted = client.post(
        "/api/chat/jobs",
        headers=_auth(),
        json={"message": "你好", "limit": 5},
    ).json()
    completed = _wait_chat_job(client, submitted["job_id"])

    assert completed["status"] == "completed"
    assert completed["type"] == "chat"
    assert completed["result"]["action"] == "conversation"
    tool_events = [event for event in completed["events"] if event["type"] == "tool_call"]
    tool_names = [event["tool_call"]["name"] for event in tool_events]
    assert "select_entry" in tool_names
    assert "compose_message" in tool_names
    assert completed["logs"]


def _auth() -> dict[str, str]:
    return {"Authorization": "Bearer secret"}


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(50):
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in {"completed", "failed", "cancelled"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job_id}")


def _wait_chat_job(client: TestClient, job_id: str) -> dict:
    for _ in range(50):
        data = client.get(f"/api/chat/jobs/{job_id}", headers=_auth()).json()
        if data["status"] in {"completed", "failed", "cancelled"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"chat job did not finish: {job_id}")


def _minimal_png_bytes() -> bytes:
    return bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082"
    )
