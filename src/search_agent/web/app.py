from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal
import base64
import binascii
import json
import os
import re
import sqlite3
from threading import RLock

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..chat_agent import chat as run_chat
from ..indexer import INDEX_FILENAME, build_index, inspect_path
from ..llm import OpenAICompatibleClient
from ..models import stable_id, write_json
from ..memory import list_memories, save_agent_file, save_memory
from ..normalizer import (
    ARCHIVE_EXTENSIONS,
    CODE_EXTENSIONS,
    CONFIG_EXTENSIONS,
    DELIMITED_TABLE_EXTENSIONS,
    DOC_EXTENSIONS,
    HTML_EXTENSIONS,
    IMAGE_EXTENSIONS,
    JSONL_EXTENSIONS,
    MARKDOWN_EXTENSIONS,
    NOTEBOOK_EXTENSIONS,
    PROJECT_DOTFILE_NAMES,
    SHEET_EXTENSIONS,
    SUBTITLE_EXTENSIONS,
    SyncOptions,
    TEXT_EXTENSIONS,
    VIDEO_EXTENSIONS,
    normalize_file,
    sync_tree,
)
from ..retrieval import ask, retrieve
from ..secrets import list_secrets, save_secret
from ..web_search import web_search_client_from_env
from .jobs import JobManager


EditableKind = Literal["source", "files", "normalized"]


class WorkspaceConfig(BaseModel):
    data_root: str | None = None
    default_source_root: str | None = None
    files_root: str | None = None
    source_root: str
    normalized_root: str
    normalized_base_root: str | None = None
    workspace_id: str = "default"
    dynamic_root_enabled: bool = True
    env_file: str | None = None
    host: str = "127.0.0.1"
    port: int = 8787
    token_enabled: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    limit: int = Field(default=8, ge=1, le=50)
    use_llm: bool = False


class ChatAttachment(BaseModel):
    filename: str = Field(min_length=1)
    content_base64: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    llm_normalize: bool = False


class ContextItem(BaseModel):
    role: Literal["user", "assistant", "system"] = "user"
    content: str = Field(default="", max_length=4000)
    result: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    message: str = ""
    limit: int = Field(default=8, ge=1, le=50)
    use_llm: bool = False
    use_web_search: bool = False
    storage_directory: str | None = None
    attachments: list[ChatAttachment] = Field(default_factory=list, max_length=10)
    context: list[ContextItem] = Field(default_factory=list, max_length=8)
    use_server_context: bool = True
    remember_context: bool = True
    history: list[dict[str, Any]] = Field(default_factory=list)


class ContextRequest(BaseModel):
    items: list[ContextItem] = Field(default_factory=list, max_length=8)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=12, ge=1, le=100)
    file_type: str | None = None
    evidence_type: str | None = None


class SaveNodeRequest(BaseModel):
    kind: EditableKind
    path: str
    content: str


class JobRequest(BaseModel):
    type: Literal["sync", "index", "benchmark"]
    options: dict[str, Any] = Field(default_factory=dict)


class WorkspaceRootRequest(BaseModel):
    source_root: str = Field(min_length=1)
    normalized_root: str | None = None


class MemoryRequest(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    kind: str = "note"
    category: str | None = None


class AgentFileRequest(BaseModel):
    path: str = Field(min_length=1)
    content: str
    tags: list[str] = Field(default_factory=list)
    directory: str | None = None


class SecretRequest(BaseModel):
    name: str = Field(min_length=1)
    value: str = Field(min_length=1)
    scope: str = "general"
    tags: list[str] = Field(default_factory=list)


class UploadRequest(BaseModel):
    filename: str = Field(min_length=1)
    content_base64: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    llm_normalize: bool = False
    storage_directory: str | None = None


class ModelConfigUpdate(BaseModel):
    deepseek_api_key: str | None = None
    deepseek_base_url: str | None = None
    deepseek_model: str | None = None
    deepseek_planner_model: str | None = None
    deepseek_answer_model: str | None = None
    vision_api_key: str | None = None
    vision_base_url: str | None = None
    vision_model: str | None = None
    web_search_enabled: str | None = None
    web_search_provider: str | None = None
    web_search_timeout_seconds: str | None = None


def create_app(
    *,
    source_root: str | Path,
    normalized_root: str | Path,
    env_file: str | Path | None = ".env",
    api_token: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> FastAPI:
    source = Path(source_root).resolve()
    normalized = Path(normalized_root).resolve()
    _validate_workspace_roots(source, normalized)
    default_source = source
    normalized_base = normalized
    workspace_lock = RLock()
    context_lock = RLock()
    server_context: list[dict[str, Any]] = []
    env = str(Path(env_file).resolve()) if env_file else None
    source.mkdir(parents=True, exist_ok=True)
    normalized.mkdir(parents=True, exist_ok=True)
    manager = JobManager()
    app = FastAPI(title="Search Agent API", version="0.1.0")
    workspace = _workspace_config(
        source,
        normalized,
        default_source=default_source,
        normalized_base=normalized_base,
        env=env,
        host=host,
        port=port,
        api_token=api_token,
    )
    app.state.workspace = workspace
    app.state.jobs = manager

    def current_roots() -> tuple[Path, Path]:
        with workspace_lock:
            return source, normalized

    def current_workspace() -> WorkspaceConfig:
        with workspace_lock:
            return workspace

    def switch_workspace_root(requested_source: str, requested_normalized: str | None = None) -> WorkspaceConfig:
        nonlocal source, normalized, workspace, server_context
        new_source = Path(requested_source).expanduser().resolve()
        if requested_normalized:
            new_normalized = Path(requested_normalized).expanduser().resolve()
        elif new_source == default_source:
            new_normalized = normalized_base
        else:
            new_normalized = _derived_normalized_root(normalized_base, new_source)
        _validate_workspace_roots(new_source, new_normalized)
        new_source.mkdir(parents=True, exist_ok=True)
        new_normalized.mkdir(parents=True, exist_ok=True)
        with workspace_lock:
            source = new_source
            normalized = new_normalized
            workspace = _workspace_config(
                source,
                normalized,
                default_source=default_source,
                normalized_base=normalized_base,
                env=env,
                host=host,
                port=port,
                api_token=api_token,
            )
            app.state.workspace = workspace
            with context_lock:
                server_context = []
            return workspace

    def get_server_context(limit: int = 8) -> list[dict[str, Any]]:
        with context_lock:
            return [dict(item) for item in server_context[-limit:]]

    def set_server_context(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal server_context
        cleaned = _clean_context_items(items)
        with context_lock:
            server_context = cleaned[-8:]
            return [dict(item) for item in server_context]

    def append_server_context(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal server_context
        cleaned = _clean_context_items(items)
        with context_lock:
            server_context = [*server_context, *cleaned][-8:]
            return [dict(item) for item in server_context]

    @app.middleware("http")
    async def no_store_static_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not api_token:
            return
        if authorization is None:
            raise HTTPException(status_code=401, detail="Missing Authorization bearer token")
        expected = f"Bearer {api_token}"
        if authorization != expected:
            raise HTTPException(status_code=403, detail="Invalid API token")

    @app.get("/api/health", dependencies=[Depends(require_token)])
    def health() -> dict:
        return {"ok": True, "service": "search-agent", "version": "0.1.0"}

    @app.get("/api/workspace", dependencies=[Depends(require_token)])
    def get_workspace() -> dict:
        return _model_to_dict(current_workspace())

    @app.get("/api/context", dependencies=[Depends(require_token)])
    def context_get(limit: int = Query(default=8, ge=1, le=8)) -> dict:
        items = get_server_context(limit=limit)
        return {"items": items, "count": len(items), "limit": 8, "policy": "last_user_message_overrides_context"}

    @app.put("/api/context", dependencies=[Depends(require_token)])
    def context_put(payload: ContextRequest) -> dict:
        items = set_server_context([_model_to_dict(item) for item in payload.items])
        return {"items": items, "count": len(items), "limit": 8, "policy": "last_user_message_overrides_context"}

    @app.delete("/api/context", dependencies=[Depends(require_token)])
    def context_clear() -> dict:
        items = set_server_context([])
        return {"items": items, "count": 0, "limit": 8, "policy": "last_user_message_overrides_context"}

    @app.put("/api/workspace/root", dependencies=[Depends(require_token)])
    def update_workspace_root(payload: WorkspaceRootRequest) -> dict:
        try:
            updated = switch_workspace_root(payload.source_root, payload.normalized_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _model_to_dict(updated)

    @app.get("/api/stats", dependencies=[Depends(require_token)])
    def stats() -> dict:
        source, normalized = current_roots()
        return workspace_stats(source, normalized)

    @app.get("/api/capabilities", dependencies=[Depends(require_token)])
    def capabilities() -> dict:
        return capability_report()

    @app.get("/api/config/model", dependencies=[Depends(require_token)])
    def get_model_config() -> dict:
        if env is None:
            raise HTTPException(status_code=400, detail="env_file is not configured")
        return read_model_config(Path(env))

    @app.put("/api/config/model", dependencies=[Depends(require_token)])
    def update_model_config(payload: ModelConfigUpdate) -> dict:
        if env is None:
            raise HTTPException(status_code=400, detail="env_file is not configured")
        updates = {
            "DEEPSEEK_API_KEY": payload.deepseek_api_key,
            "DEEPSEEK_BASE_URL": payload.deepseek_base_url,
            "DEEPSEEK_MODEL": payload.deepseek_model,
            "DEEPSEEK_PLANNER_MODEL": payload.deepseek_planner_model,
            "DEEPSEEK_ANSWER_MODEL": payload.deepseek_answer_model,
            "VISION_API_KEY": payload.vision_api_key,
            "VISION_BASE_URL": payload.vision_base_url,
            "VISION_MODEL": payload.vision_model,
            "WEB_SEARCH_ENABLED": payload.web_search_enabled,
            "WEB_SEARCH_PROVIDER": payload.web_search_provider,
            "WEB_SEARCH_TIMEOUT_SECONDS": payload.web_search_timeout_seconds,
        }
        write_env_updates(Path(env), updates)
        return read_model_config(Path(env))

    @app.post("/api/ask", dependencies=[Depends(require_token)])
    def ask_endpoint(payload: AskRequest) -> dict:
        _source, normalized = current_roots()
        client = _answer_client(env) if payload.use_llm else None
        result = ask(normalized, payload.question, client=client, limit=payload.limit)
        return result.to_dict()

    @app.post("/api/chat", dependencies=[Depends(require_token)])
    def chat_endpoint(payload: ChatRequest) -> dict:
        router_client, router_error = _optional_client(_planner_client, env) if payload.use_llm else (None, None)
        answer_client, answer_error = _optional_client(_answer_client, env) if payload.use_llm else (None, None)
        web_search_client, web_search_error = _optional_client(_web_search_client, env) if payload.use_web_search else (None, None)
        source, normalized = current_roots()
        try:
            message = payload.message.strip()
            request_context = _merge_context_items(
                get_server_context() if payload.use_server_context else [],
                [_model_to_dict(item) for item in payload.context],
                payload.history,
            )
            uploaded = _save_chat_attachments(source, normalized, payload, env_file=env)
            if uploaded:
                build_index(normalized)
                upload_context = (
                    "\n\n聊天附件："
                    + "、".join(f"{item['filename']}（{item['source_path']}）" for item in uploaded)
                    + "。这些附件已经按本条消息的文字指导完成归一化，请作为本轮问题的证据。"
                )
                message = f"{message or '请总结这些附件。'}{upload_context}"
            result = run_chat(
                normalized,
                message,
                source_root=source,
                router_client=router_client,
                answer_client=answer_client,
                web_search_client=web_search_client,
                storage_directory=payload.storage_directory,
                history=request_context,
                limit=payload.limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = result.to_dict()
        if uploaded:
            data["attachments"] = uploaded
            data["tool_calls"].insert(
                0,
                {
                    "round": 0,
                    "name": "receive_attachments",
                    "args": {"count": len(uploaded)},
                    "result": {"attachments": uploaded},
                },
            )
            for index, item in enumerate(data["tool_calls"]):
                item["round"] = index
            if isinstance(data.get("result"), dict):
                data["result"]["attachments"] = uploaded
                data["result"]["tool_calls"] = data["tool_calls"]
        warnings = [item for item in (router_error, answer_error, web_search_error) if item]
        if warnings:
            data["llm_warnings"] = warnings
            data["tool_calls"].append(
                {
                    "round": len(data["tool_calls"]),
                    "name": "llm_config_warning",
                    "args": {"use_llm": payload.use_llm},
                    "result": {"warnings": warnings},
                }
            )
            if isinstance(data.get("result"), dict):
                data["result"]["llm_warnings"] = warnings
                data["result"]["tool_calls"] = data["tool_calls"]
        if payload.remember_context:
            updated_context = append_server_context(
                [
                    {"role": "user", "content": payload.message or message},
                    {"role": "assistant", "content": data.get("message") or "", "result": data.get("result") if isinstance(data.get("result"), dict) else None},
                ]
            )
            data["context"] = {"count": len(updated_context), "items": updated_context[-8:], "limit": 8}
        return data

    @app.post("/api/search", dependencies=[Depends(require_token)])
    def search_endpoint(payload: SearchRequest) -> dict:
        _source, normalized = current_roots()
        hits = retrieve(normalized, payload.query, limit=max(payload.limit * 3, payload.limit))
        filtered = []
        for hit in hits:
            if payload.evidence_type and hit.evidence_type != payload.evidence_type:
                continue
            if payload.file_type and not hit.source_path.casefold().endswith(f".{payload.file_type.casefold().lstrip('.')}"):
                continue
            filtered.append(asdict(hit))
            if len(filtered) >= payload.limit:
                break
        return {"hits": filtered, "count": len(filtered)}

    @app.get("/api/memory", dependencies=[Depends(require_token)])
    def memory_list(limit: int = Query(default=100, ge=1, le=500)) -> dict:
        _source, normalized = current_roots()
        return list_memories(normalized, limit=limit)

    @app.post("/api/memory", dependencies=[Depends(require_token)])
    def memory_save(payload: MemoryRequest) -> dict:
        _source, normalized = current_roots()
        try:
            item = save_memory(
                normalized,
                title=payload.title,
                content=payload.content,
                tags=payload.tags,
                kind=payload.kind,
                category=payload.category or "notes",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        build_index(normalized)
        return item

    @app.post("/api/agent-files", dependencies=[Depends(require_token)])
    def agent_file_save(payload: AgentFileRequest) -> dict:
        _source, normalized = current_roots()
        try:
            item = save_agent_file(
                normalized,
                relative_path=_agent_file_path_with_directory(payload.path, payload.directory),
                content=payload.content,
                tags=_dedupe([_safe_dynamic_directory(payload.directory), *payload.tags]) if payload.directory else payload.tags,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        build_index(normalized)
        return item

    @app.get("/api/secrets", dependencies=[Depends(require_token)])
    def secrets_list() -> dict:
        _source, normalized = current_roots()
        return list_secrets(normalized, reveal=True)

    @app.get("/api/public/secrets", dependencies=[Depends(require_token)])
    def secrets_list_low_privilege() -> dict:
        _source, normalized = current_roots()
        return list_secrets(normalized, reveal=False)

    @app.post("/api/secrets", dependencies=[Depends(require_token)])
    def secret_save(payload: SecretRequest) -> dict:
        _source, normalized = current_roots()
        try:
            return save_secret(
                normalized,
                name=payload.name,
                value=payload.value,
                scope=payload.scope,
                tags=payload.tags,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/uploads", dependencies=[Depends(require_token)])
    def upload_file(payload: UploadRequest) -> dict:
        source, normalized = current_roots()
        try:
            item = save_uploaded_file(source, normalized, payload, env_file=env)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        build_index(normalized)
        return item

    @app.get("/api/inspect", dependencies=[Depends(require_token)])
    def inspect_endpoint(path: str = Query(min_length=1)) -> dict:
        _source, normalized = current_roots()
        try:
            return inspect_path(normalized, path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/files/tree", dependencies=[Depends(require_token)])
    def file_tree(kind: EditableKind, path: str = "") -> dict:
        source, normalized = current_roots()
        root = source if kind in {"source", "files"} else normalized
        base = _safe_child(root, path)
        if base is None:
            raise HTTPException(status_code=400, detail="Path escapes locked root")
        if not base.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        excluded = [normalized] if kind == "source" else []
        return list_tree(root, base, kind=kind, excluded_roots=excluded)

    @app.get("/api/files/node", dependencies=[Depends(require_token)])
    def file_node(kind: EditableKind, path: str, max_chars: int = Query(default=80_000, ge=100, le=500_000)) -> dict:
        source, normalized = current_roots()
        root = source if kind in {"source", "files"} else normalized
        target = _safe_child(root, path)
        if target is None:
            raise HTTPException(status_code=400, detail="Path escapes locked root")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        excluded = [normalized] if kind == "source" else []
        return read_node(root, target, kind=kind, max_chars=max_chars, excluded_roots=excluded)

    @app.put("/api/files/node", dependencies=[Depends(require_token)])
    def save_node(payload: SaveNodeRequest) -> dict:
        _source, normalized = current_roots()
        if payload.kind != "normalized":
            raise HTTPException(status_code=403, detail="Source files are read-only")
        target = _safe_child(normalized, payload.path)
        if target is None:
            raise HTTPException(status_code=400, detail="Path escapes normalized root")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Path not found")
        if target.suffix.lower() not in {".md", ".json", ".txt"}:
            raise HTTPException(status_code=400, detail="Only .md, .json, and .txt mirror files are editable")
        if target.suffix.lower() == ".json":
            try:
                json.loads(payload.content or "{}")
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON content") from exc
        target.write_text(payload.content, encoding="utf-8")
        return {"path": target.relative_to(normalized).as_posix(), "bytes": len(payload.content.encode("utf-8"))}

    @app.post("/api/jobs", dependencies=[Depends(require_token)])
    def create_job(payload: JobRequest) -> dict:
        source, normalized = current_roots()
        if payload.type == "sync":
            job = manager.submit(
                "sync",
                lambda: _run_sync_job(source, normalized, env, payload.options),
                options=payload.options,
            )
        elif payload.type == "index":
            job = manager.submit(
                "index",
                lambda: {"index_path": str(build_index(normalized))},
                options=payload.options,
            )
        else:
            job = manager.submit(
                "benchmark",
                lambda: _run_benchmark_job(payload.options),
                options=payload.options,
            )
        return job.to_dict()

    @app.get("/api/jobs", dependencies=[Depends(require_token)])
    def list_jobs() -> dict:
        jobs = [job.to_dict() for job in manager.list_jobs()]
        return {"jobs": jobs, "count": len(jobs)}

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
    def get_job(job_id: str) -> dict:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_token)])
    def cancel_job(job_id: str) -> dict:
        job = manager.cancel(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

    static_dir = Path(__file__).parent / "static"
    app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    @app.get("/")
    def index(_request: Request) -> FileResponse:
        return FileResponse(static_dir / "index.html")

    return app


def workspace_stats(source: Path, normalized: Path) -> dict:
    index_path = normalized / INDEX_FILENAME
    stats = {
        "source_exists": source.exists(),
        "normalized_exists": normalized.exists(),
        "index_exists": index_path.exists(),
        "source_file_count": _count_files(source, excluded_roots=[normalized]),
        "normalized_file_count": _count_files(normalized),
        "manifest_count": len(list(normalized.rglob("*.manifest.json"))) if normalized.exists() else 0,
        "attribute_count": len(list((normalized / "attributes").glob("*.attributes.json"))) if (normalized / "attributes").exists() else 0,
        "chunk_count": 0,
        "symbol_count": 0,
        "tag_count": 0,
    }
    if index_path.exists():
        conn = None
        try:
            conn = sqlite3.connect(index_path)
            stats["chunk_count"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            stats["symbol_count"] = conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
            stats["tag_count"] = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
        except sqlite3.Error:
            stats["index_error"] = "Unable to read index.sqlite"
        finally:
            if conn is not None:
                conn.close()
    return stats


def capability_report() -> dict:
    from ..benchmark import BENCHMARK_THRESHOLD, benchmark_scope_check_count

    return {
        "version": "0.1.0",
        "storage_model": {
            "data_root_layout": "data/files for original inputs and uploaded files, data/normalized for mirrors, attributes, memory, secrets, and index.sqlite",
            "source_policy": "read_only",
            "normalized_editable_suffixes": [".md", ".json", ".txt"],
            "background_jobs": ["sync", "index", "benchmark"],
        },
        "interfaces": {
            "chat": "/api/chat",
            "search": "/api/search",
            "inspect": "/api/inspect",
            "files": ["/api/files/tree", "/api/files/node"],
            "jobs": ["/api/jobs", "/api/jobs/{job_id}", "/api/jobs/{job_id}/cancel"],
            "context": ["/api/context", "/api/chat context", "/api/chat use_server_context"],
            "openapi": ["/docs", "/openapi.json"],
        },
        "context_policy": {
            "max_items": 8,
            "server_context": "GET/PUT/DELETE /api/context stores short-lived backend context outside the knowledge index.",
            "request_context": "POST /api/chat accepts context:[{role,content,result?}] for external chat clients.",
            "priority": "The latest user message is authoritative; context is reference only and is injected for contextual follow-ups.",
        },
        "chat_tools": [
            "select_entry",
            "compose_message",
            "save_secret",
            "save_memory",
            "save_file",
            "save_query_expansion",
            "build_index",
            "conversation_context",
            "analyze_question",
            "project_map",
            "plan_queries",
            "expand_queries",
            "retrieve",
            "source_grep",
            "read_mentioned_files",
            "list_candidate_files",
            "read_adjacent_chunks",
            "aggregate_evidence",
            "rank_evidence",
            "verify_evidence",
            "read_evidence",
            "read_only_command",
            "web_search",
            "llm_config_warning",
            "compose_answer",
        ],
        "supported_inputs": _supported_input_contract(),
        "normalization": {
            "artifacts": ["Markdown mirror", "attributes JSON", "manifest JSON", "SQLite FTS index"],
            "pdf": ["page text citations", "tables", "metadata", "outline", "link annotations", "text annotations", "AcroForm form fields", "attachments", "vision fallback for scanned pages when LLM normalization is enabled"],
            "word": ["DOCX body", "tables", "headers", "footers", "footnotes", "comments", "tracked changes", "content controls", "hyperlinks", "OOXML metadata", "alt text", "PowerPoint comments", "legacy DOC text fallback", "RTF"],
            "excel": ["multi-sheet previews", "hidden sheet states", "data validations", "pivot tables", "charts", "mixed cell types", "formulas", "comments", "hyperlinks", "merged-cell expansion", "defined names", "defined range previews", "table definitions", "legacy XLS"],
            "presentation": ["slides", "speaker notes", "comments", "hyperlinks", "OOXML metadata", "alt text"],
            "video": ["5 second frame sampling by default", "60 frame cap", "10 minute duration cap", "subtitle timeline evidence"],
        },
        "benchmark": {
            "command": "agent-kb benchmark --json",
            "threshold": BENCHMARK_THRESHOLD,
            "current_scope_checks": benchmark_scope_check_count(),
            "last_known_pass_rate": 1.0,
        },
    }


def _supported_input_contract() -> dict[str, list[str]]:
    plain_text = (TEXT_EXTENSIONS - CODE_EXTENSIONS - CONFIG_EXTENSIONS - DELIMITED_TABLE_EXTENSIONS - MARKDOWN_EXTENSIONS - HTML_EXTENSIONS)
    return {
        "text": _sorted_suffixes(plain_text | MARKDOWN_EXTENSIONS),
        "code": _sorted_suffixes(CODE_EXTENSIONS),
        "config": _sorted_suffixes(CONFIG_EXTENSIONS | PROJECT_DOTFILE_NAMES),
        "documents": _sorted_suffixes(DOC_EXTENSIONS),
        "spreadsheets": _sorted_suffixes(SHEET_EXTENSIONS | DELIMITED_TABLE_EXTENSIONS),
        "structured_data": _sorted_suffixes(JSONL_EXTENSIONS),
        "web_pages": _sorted_suffixes(HTML_EXTENSIONS),
        "media": _sorted_suffixes(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
        "transcripts": _sorted_suffixes(SUBTITLE_EXTENSIONS),
        "archives": _sorted_suffixes(ARCHIVE_EXTENSIONS),
        "notebooks": _sorted_suffixes(NOTEBOOK_EXTENSIONS),
    }


def _sorted_suffixes(values: set[str]) -> list[str]:
    return sorted(values, key=lambda item: (item.lstrip(".").casefold(), item))


def _validate_workspace_roots(source: Path, normalized: Path) -> None:
    if source == normalized:
        raise ValueError("source_root and normalized_root must be separate directories")
    if _is_relative_to(normalized, source):
        raise ValueError("normalized_root must not be inside source_root; use a separate data/normalized directory")
    if _is_relative_to(source, normalized):
        raise ValueError("source_root must not be inside normalized_root; use a separate data/files directory")


def _workspace_data_root(source: Path, normalized: Path) -> str | None:
    if source.parent == normalized.parent:
        return str(source.parent)
    return None


def _workspace_config(
    source: Path,
    normalized: Path,
    *,
    default_source: Path,
    normalized_base: Path,
    env: str | None,
    host: str,
    port: int,
    api_token: str | None,
) -> WorkspaceConfig:
    return WorkspaceConfig(
        data_root=_workspace_data_root(source, normalized),
        default_source_root=str(default_source),
        files_root=str(source),
        source_root=str(source),
        normalized_root=str(normalized),
        normalized_base_root=str(normalized_base),
        workspace_id=_workspace_id_for_source(default_source, source),
        dynamic_root_enabled=True,
        env_file=env,
        host=host,
        port=port,
        token_enabled=bool(api_token),
    )


def _workspace_id_for_source(default_source: Path, source: Path) -> str:
    if source == default_source:
        return "default"
    safe_name = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", source.name or "workspace").strip("_") or "workspace"
    return f"{safe_name[:40]}_{stable_id(str(source), prefix='')[:10]}"


def _derived_normalized_root(normalized_base: Path, source: Path) -> Path:
    return normalized_base / "workspaces" / _workspace_id_for_source(Path(""), source)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def list_tree(root: Path, base: Path, *, kind: str, max_entries: int = 1000, excluded_roots: list[Path] | None = None) -> dict:
    entries = []
    if base.is_file():
        children = [base]
    else:
        excluded_roots = excluded_roots or []
        children = [
            item
            for item in base.iterdir()
            if not _is_ignored_path(root, item, excluded_roots=excluded_roots)
        ]
        children = sorted(children, key=lambda item: (not item.is_dir(), item.name.casefold()))
    for child in children[:max_entries]:
        stat = child.stat()
        entries.append(
            {
                "path": child.relative_to(root).as_posix(),
                "name": child.name,
                "type": "folder" if child.is_dir() else "file",
                "size": 0 if child.is_dir() else stat.st_size,
                "suffix": child.suffix.lower() if child.is_file() else "",
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {
        "kind": kind,
        "root": str(root),
        "path": base.relative_to(root).as_posix() if base != root else "",
        "entries": entries,
        "count": len(entries),
        "truncated": len(children) > max_entries,
    }


def read_node(root: Path, target: Path, *, kind: str, max_chars: int, excluded_roots: list[Path] | None = None) -> dict:
    stat = target.stat()
    result: dict[str, Any] = {
        "kind": kind,
        "path": target.relative_to(root).as_posix(),
        "absolute_path": str(target),
        "type": "folder" if target.is_dir() else "file",
        "size": 0 if target.is_dir() else stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "editable": False,
        "content": "",
    }
    if target.is_dir():
        result["children"] = list_tree(root, target, kind=kind, excluded_roots=excluded_roots or [])["entries"]
        return result
    preview = _read_text_preview(target, max_chars=max_chars)
    result.update(preview)
    result["editable"] = kind == "normalized" and target.suffix.lower() in {".md", ".json", ".txt"} and preview["readable"]
    return result


def _run_sync_job(source: Path, normalized: Path, env_file: str | None, options: dict[str, Any]) -> dict:
    llm_normalize = bool(options.get("llm_normalize", False))
    client = OpenAICompatibleClient.from_env(env_file=env_file) if llm_normalize else None
    result = sync_tree(
        source,
        normalized,
        options=SyncOptions(
            llm_normalize=llm_normalize,
            env_file=env_file,
            llm_limit=_optional_int(options.get("llm_limit")),
            video_sample_interval_seconds=int(options.get("video_sample_interval_seconds", 5)),
            video_max_frames=int(options.get("video_max_frames", 60)),
            video_max_duration_seconds=int(options.get("video_max_duration_seconds", 600)),
        ),
        vision_client=client,
    )
    return asdict(result)


def _run_benchmark_job(options: dict[str, Any]) -> dict:
    from ..benchmark import run_capability_benchmark

    report = run_capability_benchmark()
    if options.get("summary_only"):
        return {
            "ok": report.get("ok"),
            "passed": report.get("passed"),
            "total": report.get("total"),
            "pass_rate": report.get("pass_rate"),
            "threshold": report.get("threshold"),
        }
    return report


def _planner_client(env_file: str | None) -> OpenAICompatibleClient:
    return OpenAICompatibleClient.from_env(
        env_file=env_file,
        key_prefix="DEEPSEEK",
        fallback_prefix="DEEPSEEK",
        model_key="DEEPSEEK_PLANNER_MODEL",
    )


def _answer_client(env_file: str | None) -> OpenAICompatibleClient:
    return OpenAICompatibleClient.from_env(
        env_file=env_file,
        key_prefix="DEEPSEEK",
        fallback_prefix="DEEPSEEK",
        model_key="DEEPSEEK_ANSWER_MODEL",
    )


def _web_search_client(env_file: str | None):
    client = web_search_client_from_env(env_file)
    if client is None:
        raise RuntimeError("WEB_SEARCH_ENABLED is not configured")
    return client


def _optional_client(factory: Any, env_file: str | None) -> tuple[Any | None, str | None]:
    try:
        return factory(env_file), None
    except RuntimeError as exc:
        return None, str(exc)


def _save_chat_attachments(
    source: Path,
    normalized: Path,
    payload: ChatRequest,
    *,
    env_file: str | None = None,
) -> list[dict]:
    uploaded: list[dict] = []
    for attachment in payload.attachments:
        upload = UploadRequest(
            filename=attachment.filename,
            content_base64=attachment.content_base64,
            tags=_dedupe(["chat_attachment", *attachment.tags]),
            llm_normalize=attachment.llm_normalize,
            storage_directory=payload.storage_directory,
        )
        uploaded.append(save_uploaded_file(source, normalized, upload, env_file=env_file, guidance=payload.message))
    return uploaded


def save_uploaded_file(
    source: Path,
    normalized: Path,
    payload: UploadRequest,
    *,
    env_file: str | None = None,
    guidance: str | None = None,
) -> dict:
    try:
        content = base64.b64decode(payload.content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 file content") from exc
    max_bytes = 25 * 1024 * 1024
    if len(content) > max_bytes:
        raise ValueError("File is too large; maximum size is 25 MB")

    original_name = Path(payload.filename).name.strip()
    if not original_name:
        raise ValueError("filename cannot be empty")
    safe_name = _safe_upload_name(original_name, content)
    category = _safe_dynamic_directory(payload.storage_directory) if payload.storage_directory else _upload_category(original_name, payload.tags)
    upload_dir = source / "_agent_workspace" / "uploads" / "originals" / category
    upload_dir.mkdir(parents=True, exist_ok=True)
    uploaded_path = upload_dir / safe_name
    uploaded_path.write_bytes(content)

    client = OpenAICompatibleClient.from_env(env_file=env_file) if payload.llm_normalize else None
    manifest = normalize_file(
        source,
        normalized,
        uploaded_path,
        llm_normalize=payload.llm_normalize,
        vision_client=client,
    )
    tags = _dedupe(["upload", "chat_upload", category, *payload.tags, *manifest.tags])
    manifest.tags = tags
    manifest_file = normalized / f"{manifest.source_path}.manifest.json"
    attributes_path = normalized / manifest.attributes_path
    if attributes_path.exists():
        attributes = json.loads(attributes_path.read_text(encoding="utf-8"))
        attributes["tags"] = _dedupe(["upload", "chat_upload", category, *payload.tags, *attributes.get("tags", [])])
        for chunk in attributes.get("chunks", []):
            chunk["tags"] = _dedupe(["upload", "chat_upload", category, *payload.tags, *chunk.get("tags", [])])
        guidance_chunk_id = _append_chat_attachment_guidance(
            normalized,
            manifest=manifest,
            attributes=attributes,
            guidance=guidance,
            tags=tags,
        )
        if guidance_chunk_id and guidance_chunk_id not in manifest.chunk_ids:
            manifest.chunk_ids.append(guidance_chunk_id)
        write_json(attributes_path, attributes)
    write_json(manifest_file, manifest.to_dict())
    return {
        "filename": original_name,
        "category": category,
        "stored_path": uploaded_path.relative_to(source).as_posix(),
        "source_path": manifest.source_path,
        "normalized_path": manifest.normalized_path,
        "manifest_path": manifest_file.relative_to(normalized).as_posix(),
        "attributes_path": manifest.attributes_path,
        "status": manifest.status,
        "summary": manifest.summary,
        "tags": tags,
        "bytes": len(content),
    }


def _append_chat_attachment_guidance(
    normalized: Path,
    *,
    manifest: Any,
    attributes: dict[str, Any],
    guidance: str | None,
    tags: list[str],
) -> str | None:
    text = str(guidance or "").strip()
    if not text:
        return None
    chunk_id = stable_id(f"chat_attachment:{manifest.source_path}:{text}", prefix="chunk_")
    guidance_tags = _dedupe(["chat_attachment", "upload_guidance", *tags])
    guidance_text = f"用户随附件提交的文字指导：{text}"
    chunks = attributes.setdefault("chunks", [])
    if not any(str(chunk.get("chunk_id") or "") == chunk_id for chunk in chunks if isinstance(chunk, dict)):
        chunks.append(
            {
                "chunk_id": chunk_id,
                "source_path": manifest.source_path,
                "normalized_path": manifest.normalized_path,
                "span": "chat attachment guidance",
                "text": guidance_text,
                "summary": text[:240],
                "tags": guidance_tags,
                "evidence_type": "generic",
            }
        )
    attributes["inferences"] = _dedupe([*attributes.get("inferences", []), guidance_text])
    attributes["tags"] = _dedupe([*attributes.get("tags", []), "chat_attachment", "upload_guidance"])

    markdown_path = normalized / manifest.normalized_path
    if markdown_path.exists():
        marker = "## 聊天附件上下文"
        markdown = markdown_path.read_text(encoding="utf-8")
        if guidance_text not in markdown:
            markdown_path.write_text(f"{markdown.rstrip()}\n\n{marker}\n\n{guidance_text}\n", encoding="utf-8")
    return chunk_id


def _safe_upload_name(filename: str, content: bytes) -> str:
    name = Path(filename).name
    suffix = Path(name).suffix[:16]
    stem = Path(name).stem or "upload"
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "upload"
    safe_suffix = re.sub(r"[^A-Za-z0-9.]+", "", suffix)
    digest = stable_id(f"{filename}:{len(content)}:{content[:4096].hex()}", prefix="")
    return f"{safe_stem[:80]}_{digest[:10]}{safe_suffix.lower()}"


def _upload_category(filename: str, tags: list[str]) -> str:
    lowered_tags = {str(tag).casefold() for tag in tags}
    for candidate in ("documents", "images", "videos", "spreadsheets", "code", "archives", "audio", "text"):
        if candidate in lowered_tags:
            return candidate
    suffix = Path(filename).suffix.casefold()
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}:
        return "images"
    if suffix in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
        return "videos"
    if suffix in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}:
        return "audio"
    if suffix in {".xlsx", ".xls", ".csv", ".tsv"}:
        return "spreadsheets"
    if suffix in {".docx", ".doc", ".pdf", ".rtf", ".pptx", ".html", ".htm"}:
        return "documents"
    if suffix in {".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".kt", ".lua", ".sql"}:
        return "code"
    if suffix in {".zip", ".tar", ".gz", ".tgz", ".7z", ".rar"}:
        return "archives"
    if suffix in {".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini"}:
        return "text"
    return "other"


def _safe_dynamic_directory(value: str | None) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(value or "")).strip("._-")
    if not clean:
        raise ValueError("storage directory cannot be empty")
    return clean[:48]


def _agent_file_path_with_directory(path: str, directory: str | None) -> str:
    clean_path = str(path or "").strip().replace("\\", "/").lstrip("/")
    if not directory:
        return clean_path
    category = _safe_dynamic_directory(directory)
    parts = [part for part in clean_path.split("/") if part]
    if not parts or any(part == ".." for part in parts):
        raise ValueError("agent file path cannot escape its directory")
    if parts[0] == category:
        return "/".join(parts)
    return f"{category}/{'/'.join(parts)}"


def _safe_child(root: Path, relative_path: str) -> Path | None:
    clean = str(relative_path or "").strip().lstrip("/\\")
    candidate = (root / clean).resolve()
    if root not in (candidate, *candidate.parents):
        return None
    return candidate


def _read_text_preview(path: Path, *, max_chars: int) -> dict:
    byte_limit = min(max(max_chars * 4, 4096), 2 * 1024 * 1024)
    chunk = path.read_bytes()[: byte_limit + 1]
    sample = chunk[:8192]
    binary = b"\x00" in sample
    if binary:
        return {"readable": False, "binary": True, "content": "", "truncated": len(chunk) > byte_limit}
    text = chunk[:byte_limit].decode("utf-8", errors="replace")
    truncated = len(chunk) > byte_limit
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    return {"readable": True, "binary": False, "content": text, "truncated": truncated}


def _count_files(root: Path, *, excluded_roots: list[Path] | None = None) -> int:
    if not root.exists():
        return 0
    excluded_roots = excluded_roots or []
    return sum(1 for item in root.rglob("*") if item.is_file() and not _is_ignored_path(root, item, excluded_roots=excluded_roots))


def _is_ignored_path(root: Path, path: Path, *, excluded_roots: list[Path]) -> bool:
    resolved = path.resolve()
    for excluded in excluded_roots:
        excluded_resolved = excluded.resolve()
        if excluded_resolved in (resolved, *resolved.parents):
            return True
    try:
        parts = resolved.relative_to(root).parts
    except ValueError:
        return True
    ignored = {".git", ".pytest_cache", ".temp", ".venv", "__pycache__", "node_modules"}
    for index, part in enumerate(parts):
        if part in ignored:
            return True
        if part.startswith(".") and index < len(parts) - 1:
            return True
    return False


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _model_to_dict(model: BaseModel) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _clean_context_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for item in items[-8:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").casefold()
        if role not in {"user", "assistant", "system"}:
            continue
        content = str(item.get("content") or item.get("message") or "").strip()
        if not content:
            continue
        entry: dict[str, Any] = {"role": role, "content": content[:4000]}
        result = item.get("result")
        if isinstance(result, dict):
            entry["result"] = result
        cleaned.append(entry)
    return cleaned[-8:]


def _merge_context_items(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for group in groups:
        for item in _clean_context_items(group):
            key = (str(item.get("role") or ""), str(item.get("content") or ""))
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
    return merged[-8:]


def read_model_config(env_path: Path) -> dict:
    values = _read_env_values(env_path)
    deepseek_key = values.get("DEEPSEEK_API_KEY", "").strip()
    vision_key = values.get("VISION_API_KEY", "").strip()
    return {
        "env_file": str(env_path),
        "exists": env_path.exists(),
        "deepseek": {
            "api_key_configured": _valid_api_key_configured(deepseek_key),
            "api_key_error": _api_key_error(deepseek_key),
            "base_url": values.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            "model": values.get("DEEPSEEK_MODEL", "deepseek-v4-pro"),
            "planner_model": values.get("DEEPSEEK_PLANNER_MODEL", "deepseek-v4-flash"),
            "answer_model": values.get("DEEPSEEK_ANSWER_MODEL", values.get("DEEPSEEK_MODEL", "deepseek-v4-pro")),
        },
        "vision": {
            "api_key_configured": _valid_api_key_configured(vision_key),
            "api_key_error": _api_key_error(vision_key),
            "base_url": values.get("VISION_BASE_URL", values.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")),
            "model": values.get("VISION_MODEL", values.get("DEEPSEEK_MODEL", "deepseek-v4-pro")),
        },
        "web_search": {
            "enabled": str(values.get("WEB_SEARCH_ENABLED", "")).strip().casefold() in {"1", "true", "yes", "on"},
            "provider": values.get("WEB_SEARCH_PROVIDER", "duckduckgo"),
            "timeout_seconds": values.get("WEB_SEARCH_TIMEOUT_SECONDS", "12"),
        },
        "secret_policy": "API keys are never returned. Provide a non-empty key to overwrite it.",
    }


def write_env_updates(env_path: Path, updates: dict[str, str | None]) -> None:
    env_path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines = env_path.read_text(encoding="utf-8-sig").splitlines() if env_path.exists() else []
    normalized_updates = {
        key: value.strip()
        for key, value in updates.items()
        if value is not None and value.strip()
    }
    if not normalized_updates:
        return

    seen: set[str] = set()
    output: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            output.append(line)
            continue
        key, _value = line.split("=", 1)
        clean_key = key.strip()
        if clean_key in normalized_updates:
            output.append(f"{clean_key}={_quote_env_value(normalized_updates[clean_key])}")
            seen.add(clean_key)
        else:
            output.append(line)
    for key, value in normalized_updates.items():
        if key not in seen:
            output.append(f"{key}={_quote_env_value(value)}")
    env_path.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")


def _read_env_values(env_path: Path) -> dict[str, str]:
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _quote_env_value(value: str) -> str:
    if not value or any(char.isspace() for char in value) or "#" in value:
        return json.dumps(value, ensure_ascii=False)
    return value


def _valid_api_key_configured(value: str) -> bool:
    return bool(value and not value.startswith(("http://", "https://")))


def _api_key_error(value: str) -> str | None:
    if value.startswith(("http://", "https://")):
        return "API key looks like a URL. Put the URL in Base URL and the real key in API Key."
    return None


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result
