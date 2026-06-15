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
import time
from threading import RLock

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..chat_agent import chat as run_chat
from ..config import ensure_config, model_patch_from_env_updates, read_config, read_runtime_env, replace_config_section, ui_config, ui_patch, update_config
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
from ..secrets import list_secrets, looks_like_secret, redact_secret_text, save_secret
from ..token_usage import record_token_usage, token_usage_summary
from ..web_search import web_search_client_from_env
from .jobs import Job, JobManager


EditableKind = Literal["source", "files", "normalized"]


class WorkspaceConfig(BaseModel):
    data_root: str | None = None
    current_root: str | None = None
    roots: list[str] = Field(default_factory=list)
    default_source_root: str | None = None
    files_root: str | None = None
    source_root: str
    normalized_root: str
    normalized_base_root: str | None = None
    workspace_id: str = "default"
    dynamic_root_enabled: bool = True
    env_file: str | None = None
    config_file: str | None = None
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
    llm_normalize: bool | None = None


class ContextItem(BaseModel):
    role: Literal["user", "assistant", "system"] = "user"
    content: str = Field(default="", max_length=4000)
    result: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    message: str = ""
    session_id: str | None = None
    limit: int = Field(default=8, ge=1, le=50)
    use_llm: bool = False
    use_web_search: bool = False
    storage_directory: str | None = None
    attachments: list[ChatAttachment] = Field(default_factory=list, max_length=10)
    context: list[ContextItem] = Field(default_factory=list, max_length=8)
    history: list[dict[str, Any]] = Field(default_factory=list)


class SessionCreateRequest(BaseModel):
    title: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=12, ge=1, le=100)
    file_type: str | None = None
    evidence_type: str | None = None


class SaveNodeRequest(BaseModel):
    kind: EditableKind
    path: str
    content: str


class ResyncNodeRequest(BaseModel):
    path: str = Field(min_length=1)
    llm_normalize: bool | None = None


class JobRequest(BaseModel):
    type: Literal["sync", "index", "benchmark"]
    options: dict[str, Any] = Field(default_factory=dict)


class WorkspaceRootRequest(BaseModel):
    source_root: str = Field(min_length=1)
    normalized_root: str | None = None


class UiConfigUpdate(BaseModel):
    theme: str | None = None
    files_panel_width: int | None = Field(default=None, ge=320, le=1200)
    process_center: dict[str, float] | None = None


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
    llm_normalize: bool | None = None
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
    config_file: str | Path | None = None,
    api_token: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8787,
    default_source_root: str | Path | None = None,
    normalized_base_root: str | Path | None = None,
) -> FastAPI:
    source = Path(source_root).resolve()
    normalized = Path(normalized_root).resolve()
    _validate_workspace_roots(source, normalized)
    default_source = Path(default_source_root).resolve() if default_source_root else source
    normalized_base = Path(normalized_base_root).resolve() if normalized_base_root else normalized
    workspace_lock = RLock()
    env = str(Path(env_file).resolve()) if env_file else None
    config = str(Path(config_file).resolve()) if config_file else None
    source.mkdir(parents=True, exist_ok=True)
    default_source.mkdir(parents=True, exist_ok=True)
    normalized_base.mkdir(parents=True, exist_ok=True)
    normalized.mkdir(parents=True, exist_ok=True)
    if config is not None:
        existing_config = read_config(config)
        ensure_config(
            Path(config),
            _default_config(
                source,
                normalized,
                default_source=default_source,
                normalized_base=normalized_base,
                env=env,
                host=host,
                port=port,
                api_token=api_token,
                existing_config=existing_config,
            ),
        )
        replace_config_section(Path(config), "workspace", _compact_workspace_config(source, default_source, normalized_base, env=env, existing_config=existing_config))
    manager = JobManager()
    chat_manager = JobManager(worker_count=2)
    app = FastAPI(title="Search Agent API", version="0.1.0")
    workspace = _workspace_config(
        source,
        normalized,
        default_source=default_source,
        normalized_base=normalized_base,
        env=env,
        config_file=config,
        host=host,
        port=port,
        api_token=api_token,
    )
    app.state.workspace = workspace
    app.state.jobs = manager
    app.state.chat_jobs = chat_manager

    def current_roots() -> tuple[Path, Path]:
        with workspace_lock:
            return source, normalized

    def current_workspace() -> WorkspaceConfig:
        with workspace_lock:
            return workspace

    def switch_workspace_root(requested_source: str, requested_normalized: str | None = None) -> WorkspaceConfig:
        nonlocal source, normalized, workspace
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
                config_file=config,
                host=host,
                port=port,
                api_token=api_token,
            )
            app.state.workspace = workspace
            return workspace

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

    @app.get("/api/sessions", dependencies=[Depends(require_token)])
    def sessions_get() -> dict:
        _source, normalized = current_roots()
        items = list_context_sessions(normalized)
        return {
            "items": items,
            "count": len(items),
            "source": "context.sqlite",
            "path": str(context_db_path(normalized)),
        }

    @app.post("/api/sessions", dependencies=[Depends(require_token)])
    def sessions_create(payload: SessionCreateRequest | None = None) -> dict:
        _source, normalized = current_roots()
        title = (payload.title if payload else None) or "新会话"
        return create_context_session(normalized, title=title)

    @app.get("/api/context", dependencies=[Depends(require_token)])
    def context_get(limit: int = Query(default=8, ge=1, le=8), session_id: str | None = Query(default=None)) -> dict:
        _source, normalized = current_roots()
        try:
            clean_session_id = _safe_session_id(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        items = read_context_items(normalized, limit=limit, session_id=clean_session_id)
        session = get_context_session(normalized, clean_session_id)
        return {
            "items": items,
            "count": len(items),
            "limit": limit,
            "session": session,
            "session_id": clean_session_id,
            "source": "context.sqlite",
            "path": str(context_db_path(normalized)),
            "policy": "stateless_chat_explicit_context",
        }

    @app.put("/api/workspace/root", dependencies=[Depends(require_token)])
    def update_workspace_root(payload: WorkspaceRootRequest) -> dict:
        nonlocal workspace
        try:
            updated = switch_workspace_root(payload.source_root, payload.normalized_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if config is not None:
            replace_config_section(Path(config), "workspace", _compact_workspace_config(source, default_source, normalized_base, env=env, existing_config=read_config(config)))
            with workspace_lock:
                workspace = _workspace_config(
                    source,
                    normalized,
                    default_source=default_source,
                    normalized_base=normalized_base,
                    env=env,
                    config_file=config,
                    host=host,
                    port=port,
                    api_token=api_token,
                )
                app.state.workspace = workspace
                updated = workspace
        return _model_to_dict(updated)

    @app.get("/api/stats", dependencies=[Depends(require_token)])
    def stats() -> dict:
        source, normalized = current_roots()
        data = workspace_stats(source, normalized)
        data["token_usage"] = token_usage_summary(normalized)
        return data

    @app.get("/api/capabilities", dependencies=[Depends(require_token)])
    def capabilities() -> dict:
        return capability_report()

    @app.get("/api/config/model", dependencies=[Depends(require_token)])
    def get_model_config() -> dict:
        if env is None and config is None:
            raise HTTPException(status_code=400, detail="env_file or config_file is not configured")
        return read_model_config(Path(env) if env else None, Path(config) if config else None)

    @app.put("/api/config/model", dependencies=[Depends(require_token)])
    def update_model_config(payload: ModelConfigUpdate) -> dict:
        if env is None and config is None:
            raise HTTPException(status_code=400, detail="env_file or config_file is not configured")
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
        if config is not None:
            update_config(Path(config), model_patch_from_env_updates(updates))
        else:
            write_env_updates(Path(env), updates)
        return read_model_config(Path(env) if env else None, Path(config) if config else None)

    @app.get("/api/config/ui", dependencies=[Depends(require_token)])
    def get_ui_config() -> dict:
        data = read_config(config) if config else {}
        return {
            "config_file": config,
            "persistent": config is not None,
            "ui": ui_config(data),
        }

    @app.put("/api/config/ui", dependencies=[Depends(require_token)])
    def update_ui_config(payload: UiConfigUpdate) -> dict:
        if config is None:
            raise HTTPException(status_code=400, detail="config_file is not configured")
        data = update_config(Path(config), ui_patch(_model_to_dict(payload)))
        return {
            "config_file": config,
            "persistent": True,
            "ui": ui_config(data),
        }

    @app.post("/api/ask", dependencies=[Depends(require_token)])
    def ask_endpoint(payload: AskRequest) -> dict:
        _source, normalized = current_roots()
        started = time.perf_counter()
        client = _answer_client(env, normalized, config) if payload.use_llm else None
        result = ask(normalized, payload.question, client=client, limit=payload.limit)
        data = result.to_dict()
        write_trace_log(
            normalized,
            kind="ask",
            request={"question": payload.question, "limit": payload.limit, "use_llm": payload.use_llm},
            response=data,
            elapsed_ms=_elapsed_ms(started),
        )
        return data

    def execute_chat_payload(
        payload: ChatRequest,
        *,
        source: Path,
        normalized: Path,
        started: float,
        progress_callback=None,
    ) -> dict:
        agent_client, agent_error = _optional_client(lambda env_file: _answer_client(env_file, normalized, config), env) if payload.use_llm else (None, None)
        web_search_client, web_search_error = _optional_client(lambda env_file: _web_search_client(env_file, config), env) if payload.use_web_search else (None, None)
        uploaded: list[dict] = []
        try:
            if progress_callback:
                progress_callback({"type": "stage", "summary": "正在准备聊天上下文。", "status": "running"})
            message = payload.message.strip()
            session_id = _safe_session_id(payload.session_id)
            request_context = _merge_context_items(
                [_model_to_dict(item) for item in payload.context],
                payload.history,
            )
            if progress_callback:
                progress_callback(
                    {
                        "type": "stage",
                        "summary": f"已载入 {len(request_context)} 条显式上文，正在处理附件。",
                        "status": "running",
                    }
                )
            uploaded = _save_chat_attachments(source, normalized, payload, env_file=env, config_file=config)
            if uploaded:
                build_index(normalized)
                upload_context = (
                    "\n\n聊天附件："
                    + "、".join(f"{item['filename']}（{item['source_path']}）" for item in uploaded)
                    + "。这些附件已经按本条消息的文字指导完成归一化，请作为本轮问题的证据。"
                )
                message = f"{message or '请总结这些附件。'}{upload_context}"
                if progress_callback:
                    progress_callback(
                        {
                            "type": "tool_call",
                            "tool_call": {
                                "round": 0,
                                "name": "receive_attachments",
                                "args": {"count": len(uploaded)},
                                "result": {"attachments": uploaded},
                            },
                        }
                    )
            if progress_callback:
                progress_callback({"type": "stage", "summary": "已提交给 Agent，等待模型分流和工具调用。", "status": "running"})
            result = run_chat(
                normalized,
                message,
                source_root=source,
                router_client=agent_client,
                answer_client=agent_client,
                web_search_client=web_search_client,
                storage_directory=payload.storage_directory,
                history=request_context,
                limit=payload.limit,
                progress_callback=progress_callback,
            )
        except ValueError as exc:
            write_trace_log(
                normalized,
                kind="chat",
                request=_chat_trace_request(payload),
                response={},
                elapsed_ms=_elapsed_ms(started),
                error=str(exc),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = result.to_dict()
        session_id = _safe_session_id(payload.session_id)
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
        warnings = [item for item in (agent_error, web_search_error) if item]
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
        _attach_request_timing(data, _elapsed_ms(started))
        existing_session = get_context_session(normalized, session_id)
        session_title = _title_for_session(
            payload.message.strip() or message,
            existing_session,
            agent_client if payload.use_llm else None,
        )
        session = write_context_turn(
            normalized,
            session_id=session_id,
            title=session_title,
            user_message=payload.message.strip() or message,
            assistant_message=str(data.get("message") or ""),
            action=str(data.get("action") or result.action),
            result=data.get("result") if isinstance(data.get("result"), dict) else {},
        )
        data["context"] = {
            "stored": True,
            "source": "context.sqlite",
            "query": "/api/context",
            "session": session,
            "session_id": session_id,
            "policy": "chat_is_stateless_context_must_be_passed_explicitly",
        }
        write_trace_log(
            normalized,
            kind="chat",
            request={**_chat_trace_request(payload), "attachments": uploaded},
            response=data,
            elapsed_ms=_elapsed_ms(started),
        )
        return data

    @app.post("/api/chat", dependencies=[Depends(require_token)])
    def chat_endpoint(payload: ChatRequest) -> dict:
        started = time.perf_counter()
        source, normalized = current_roots()
        return execute_chat_payload(payload, source=source, normalized=normalized, started=started)

    @app.post("/api/chat/jobs", dependencies=[Depends(require_token)])
    def create_chat_job(payload: ChatRequest) -> dict:
        source, normalized = current_roots()

        def run_chat_job(job: Job) -> dict:
            started = time.perf_counter()
            _append_chat_progress_event(job, {"type": "stage", "summary": "聊天任务已开始。", "status": "running"})
            try:
                data = execute_chat_payload(
                    payload,
                    source=source,
                    normalized=normalized,
                    started=started,
                    progress_callback=lambda event: _append_chat_progress_event(job, event),
                )
            except Exception as exc:
                _append_chat_progress_event(job, {"type": "error", "summary": str(exc), "status": "failed"})
                raise
            _append_chat_progress_event(
                job,
                {
                    "type": "stage",
                    "summary": f"回答完成：{len(data.get('tool_calls') or [])} 次工具调用。",
                    "status": "completed",
                },
            )
            return data

        job = chat_manager.submit_with_job("chat", run_chat_job, options=_chat_trace_request(payload))
        return job.to_dict()

    @app.get("/api/chat/jobs/{job_id}", dependencies=[Depends(require_token)])
    def get_chat_job(job_id: str) -> dict:
        job = chat_manager.get(job_id)
        if job is None or job.type != "chat":
            raise HTTPException(status_code=404, detail="Chat job not found")
        return job.to_dict()

    @app.post("/api/search", dependencies=[Depends(require_token)])
    def search_endpoint(payload: SearchRequest) -> dict:
        _source, normalized = current_roots()
        started = time.perf_counter()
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
        data = {"hits": filtered, "count": len(filtered)}
        write_trace_log(
            normalized,
            kind="search",
            request=payload.model_dump(),
            response=data,
            elapsed_ms=_elapsed_ms(started),
        )
        return data

    @app.get("/api/logs/traces", dependencies=[Depends(require_token)])
    def recent_traces(limit: int = Query(default=20, ge=1, le=200)) -> dict:
        _source, normalized = current_roots()
        traces = read_trace_logs(normalized, limit=limit)
        return {"items": traces, "count": len(traces), "path": str(trace_log_path(normalized))}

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
            item = save_uploaded_file(source, normalized, payload, env_file=env, config_file=config)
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
        statuses = _normalization_statuses(normalized) if kind in {"source", "files"} else None
        return list_tree(root, base, kind=kind, excluded_roots=excluded, normalization_statuses=statuses)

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

    @app.get("/api/files/merged-node", dependencies=[Depends(require_token)])
    def merged_file_node(path: str, max_chars: int = Query(default=80_000, ge=100, le=500_000)) -> dict:
        source, normalized = current_roots()
        target = _safe_child(source, path)
        if target is None:
            raise HTTPException(status_code=400, detail="Path escapes locked root")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        return read_merged_node(source, normalized, target, max_chars=max_chars)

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

    @app.delete("/api/files/node", dependencies=[Depends(require_token)])
    def delete_file_node(path: str = Query(min_length=1)) -> dict:
        source, normalized = current_roots()
        target = _safe_child(source, path)
        if target is None:
            raise HTTPException(status_code=400, detail="Path escapes locked root")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        if target.is_dir():
            raise HTTPException(status_code=400, detail="Folder deletion is not supported")
        try:
            result = delete_source_file_with_mirror(source, normalized, target)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        normalized.mkdir(parents=True, exist_ok=True)
        build_index(normalized)
        return result

    @app.post("/api/files/resync", dependencies=[Depends(require_token)])
    def resync_file_node(payload: ResyncNodeRequest) -> dict:
        source, normalized = current_roots()
        target = _safe_child(source, payload.path)
        if target is None:
            raise HTTPException(status_code=400, detail="Path escapes locked root")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        if target.is_dir():
            raise HTTPException(status_code=400, detail="Folder resync is not supported")
        relative_path = target.relative_to(source).as_posix()
        options = {"path": relative_path, "llm_normalize": payload.llm_normalize}
        job = manager.submit(
            "resync_file",
            lambda: _run_resync_file_job(source, normalized, target, env, payload.llm_normalize, config_file=config),
            options=options,
        )
        return job.to_dict()

    @app.post("/api/jobs", dependencies=[Depends(require_token)])
    def create_job(payload: JobRequest) -> dict:
        source, normalized = current_roots()
        if payload.type == "sync":
            job = manager.submit(
                "sync",
                lambda: _run_sync_job(source, normalized, env, payload.options, config_file=config),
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
        jobs = [job.to_dict() for job in [*manager.list_jobs(), *chat_manager.list_jobs()]]
        jobs.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return {"jobs": jobs, "count": len(jobs)}

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
    def get_job(job_id: str) -> dict:
        job = manager.get(job_id) or chat_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_dict()

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_token)])
    def cancel_job(job_id: str) -> dict:
        job = manager.cancel(job_id) or chat_manager.cancel(job_id)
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
            "stateless_ask": "/api/chat",
            "search": "/api/search",
            "inspect": "/api/inspect",
            "files": ["/api/files/tree", "/api/files/node"],
            "jobs": ["/api/jobs", "/api/jobs/{job_id}", "/api/jobs/{job_id}/cancel"],
            "logs": ["/api/logs/traces"],
            "sessions": ["/api/sessions", "/api/context?session_id=..."],
            "context": ["/api/context", "/api/chat session_id", "/api/chat context", "/api/chat history"],
            "openapi": ["/docs", "/openapi.json"],
        },
        "context_policy": {
            "max_items": 8,
            "persistence": "Chat turns are stored in _agent_workspace/context.sqlite under a session_id.",
            "sessions": "GET/POST /api/sessions manages independent local single-user conversations.",
            "stateless_chat": "POST /api/chat never auto-injects hidden server context; output depends on the request body plus current workspace files.",
            "query_context": "GET /api/context?session_id=... reads recent persisted turns from context.sqlite so adapters can fetch and pass them explicitly.",
            "request_context": "POST /api/chat accepts context:[{role,content,result?}] or history:[...] for external chat clients.",
            "priority": "The latest user message is authoritative; provided context is reference only and must not override it.",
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
            "inspect_candidate_files",
            "read_file_mirrors",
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


def _default_config(
    source: Path,
    normalized: Path,
    *,
    default_source: Path,
    normalized_base: Path,
    env: str | None,
    host: str,
    port: int,
    api_token: str | None,
    existing_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    server: dict[str, Any] = {"host": host, "port": port}
    if api_token:
        server["api_token"] = api_token
    workspace = _compact_workspace_config(source, default_source, normalized_base, env=env, existing_config=existing_config)
    return {
        "server": server,
        "workspace": workspace,
        "ui": {
            "theme": "gradient-white",
            "files_panel_width": 520,
        },
        "models": {
            "deepseek": {
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-v4-pro",
                "planner_model": "deepseek-v4-flash",
                "answer_model": "deepseek-v4-pro",
            },
            "vision": {
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-v4-pro",
            },
        },
        "web_search": {
            "enabled": False,
            "provider": "duckduckgo",
            "timeout_seconds": 12,
        },
    }


def _compact_workspace_config(
    source: Path,
    default_source: Path,
    normalized_base: Path,
    *,
    env: str | None,
    existing_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data_root = _workspace_data_root(default_source, normalized_base) or str(normalized_base.parent)
    roots = _workspace_root_shortcuts(existing_config or {}, default_source, source)
    workspace: dict[str, Any] = {
        "data_root": data_root,
        "current_root": str(source),
        "roots": roots,
    }
    if env:
        env_path = Path(env)
        default_env = Path.cwd() / ".env"
        if env_path.name != ".env" or env_path.resolve() != default_env.resolve():
            workspace["env_file"] = str(env_path)
    return workspace


def _workspace_root_shortcuts(config_data: dict[str, Any], default_source: Path, current_source: Path) -> list[str]:
    workspace = config_data.get("workspace") if isinstance(config_data.get("workspace"), dict) else {}
    candidates: list[str] = [str(default_source)]
    for key in ("current_root", "source_root"):
        value = workspace.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value)
    roots = workspace.get("roots")
    if isinstance(roots, list):
        candidates.extend(str(item) for item in roots if isinstance(item, str) and item.strip())
    candidates.append(str(current_source))
    result: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        try:
            resolved = str(Path(item).expanduser().resolve())
        except OSError:
            resolved = str(item).strip()
        key = resolved.casefold()
        if resolved and key not in seen:
            seen.add(key)
            result.append(resolved)
    return result


def _workspace_config(
    source: Path,
    normalized: Path,
    *,
    default_source: Path,
    normalized_base: Path,
    env: str | None,
    config_file: str | None,
    host: str,
    port: int,
    api_token: str | None,
) -> WorkspaceConfig:
    config_data = read_config(config_file) if config_file else {}
    return WorkspaceConfig(
        data_root=_workspace_data_root(default_source, normalized_base),
        current_root=str(source),
        roots=_workspace_root_shortcuts(config_data, default_source, source),
        default_source_root=str(default_source),
        files_root=str(source),
        source_root=str(source),
        normalized_root=str(normalized),
        normalized_base_root=str(normalized_base),
        workspace_id=_workspace_id_for_source(default_source, source),
        dynamic_root_enabled=True,
        env_file=env,
        config_file=config_file,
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


def list_tree(
    root: Path,
    base: Path,
    *,
    kind: str,
    max_entries: int = 1000,
    excluded_roots: list[Path] | None = None,
    normalization_statuses: dict[str, dict[str, Any]] | None = None,
) -> dict:
    entries = []
    if base.is_file():
        children = [base]
    else:
        excluded_roots = excluded_roots or []
        children = [
            item
            for item in base.iterdir()
            if not _is_ignored_path(root, item, excluded_roots=excluded_roots)
            and not _is_folded_tree_sidecar(item)
        ]
        children = sorted(children, key=lambda item: (not item.is_dir(), item.name.casefold()))
    for child in children[:max_entries]:
        stat = child.stat()
        relative_path = child.relative_to(root).as_posix()
        entry = {
            "path": relative_path,
            "name": child.name,
            "type": "folder" if child.is_dir() else "file",
            "size": 0 if child.is_dir() else stat.st_size,
            "suffix": child.suffix.lower() if child.is_file() else "",
            "mtime_ns": stat.st_mtime_ns,
        }
        if child.is_file() and normalization_statuses is not None:
            entry.update(
                normalization_statuses.get(
                    relative_path,
                    {"normalization_status": "missing", "normalization_label": "未归一化"},
                )
            )
        entries.append(entry)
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


def _normalization_statuses(normalized_root: Path) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    if not normalized_root.exists():
        return statuses
    for manifest_path in sorted(normalized_root.rglob("*.manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        source_path = str(data.get("source_path") or "").replace("\\", "/").strip("/")
        if not source_path:
            continue
        raw_status = str(data.get("status") or "").casefold()
        error = data.get("error")
        if raw_status == "active" and not error:
            status = "normalized"
            label = "已归一化"
        elif raw_status == "pending" and not error:
            status = "pending"
            label = "待视觉归一化"
        elif raw_status in {"failed", "unsupported"} or error:
            status = "failed"
            label = "归一化出现问题"
        else:
            status = "missing"
            label = "未归一化"
        statuses[source_path] = {
            "normalization_status": status,
            "normalization_label": label,
            "manifest_path": manifest_path.relative_to(normalized_root).as_posix(),
            "normalized_path": str(data.get("normalized_path") or ""),
            "attributes_path": str(data.get("attributes_path") or ""),
            "normalization_error": str(error or ""),
        }
    return statuses


def _is_folded_tree_sidecar(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name
    if name.endswith(".manifest.json"):
        source_path = path.with_name(name.removesuffix(".manifest.json"))
        return source_path.exists()
    if name.endswith(".attributes.json"):
        source_path = path.with_name(name.removesuffix(".attributes.json"))
        return source_path.exists()
    if name.endswith(".md"):
        source_path = path.with_name(name.removesuffix(".md"))
        manifest_path = path.with_name(f"{source_path.name}.manifest.json")
        return source_path.exists() and manifest_path.exists()
    return False


def read_merged_node(source_root: Path, normalized_root: Path, target: Path, *, max_chars: int) -> dict:
    source_node = read_node(source_root, target, kind="files", max_chars=max_chars)
    result: dict[str, Any] = {
        "kind": "merged",
        "path": target.relative_to(source_root).as_posix(),
        "absolute_path": str(target),
        "type": source_node["type"],
        "source_node": source_node,
        "manifest": None,
        "attributes": None,
        "manifest_node": None,
        "normalized_node": None,
        "attributes_node": None,
        "overview": {
            "summary": "",
            "tags": [],
            "file_type": target.suffix.lower().lstrip("."),
            "status": "not_normalized",
            "chunk_count": 0,
            "symbol_count": 0,
            "segment_count": 0,
        },
        "editable": False,
        "editable_kind": "",
        "editable_path": "",
    }
    if target.is_dir():
        result["overview"]["status"] = "folder"
        return result

    try:
        inspected = inspect_path(normalized_root, result["path"])
    except FileNotFoundError:
        return result

    manifest = inspected.get("manifest") or {}
    attributes = inspected.get("attributes") or {}
    result["manifest"] = manifest
    result["attributes"] = attributes
    result["overview"] = {
        "summary": attributes.get("summary") or manifest.get("summary") or "",
        "tags": attributes.get("tags") or manifest.get("tags") or [],
        "file_type": manifest.get("file_type") or attributes.get("file_type") or result["overview"]["file_type"],
        "status": manifest.get("status") or attributes.get("status") or "active",
        "chunk_count": len(attributes.get("chunks") or manifest.get("chunk_ids") or []),
        "symbol_count": len(attributes.get("symbols") or []),
        "segment_count": len(attributes.get("segments") or []),
        "normalized_path": manifest.get("normalized_path", ""),
        "attributes_path": manifest.get("attributes_path", ""),
        "manifest_path": inspected.get("manifest_path", ""),
    }

    for key, node_path in (
        ("manifest_node", inspected.get("manifest_path", "")),
        ("normalized_node", manifest.get("normalized_path", "")),
        ("attributes_node", manifest.get("attributes_path", "")),
    ):
        if not node_path:
            continue
        node_target = _safe_child(normalized_root, str(node_path))
        if node_target is None or not node_target.exists():
            continue
        result[key] = read_node(normalized_root, node_target, kind="normalized", max_chars=max_chars)

    normalized_node = result.get("normalized_node") or {}
    if normalized_node.get("editable"):
        result["editable"] = True
        result["editable_kind"] = "normalized"
        result["editable_path"] = str(normalized_node.get("path") or "")
    return result


def delete_source_file_with_mirror(source_root: Path, normalized_root: Path, target: Path) -> dict:
    if not target.is_file():
        raise ValueError("Only files can be deleted")
    relative_path = target.relative_to(source_root).as_posix()
    candidates: list[Path] = [target]

    for sidecar in (
        target.with_name(f"{target.name}.manifest.json"),
        target.with_name(f"{target.name}.attributes.json"),
        target.with_name(f"{target.name}.md"),
    ):
        if sidecar.exists() and sidecar.is_file() and _is_relative_to(sidecar.resolve(), source_root.resolve()):
            candidates.append(sidecar)

    try:
        inspected = inspect_path(normalized_root, relative_path)
    except FileNotFoundError:
        inspected = {}
    manifest = inspected.get("manifest") if isinstance(inspected, dict) else {}
    for rel in (
        inspected.get("manifest_path") if isinstance(inspected, dict) else "",
        manifest.get("normalized_path") if isinstance(manifest, dict) else "",
        manifest.get("attributes_path") if isinstance(manifest, dict) else "",
    ):
        if not rel:
            continue
        candidate = _safe_child(normalized_root, str(rel))
        if candidate is not None and candidate.exists() and candidate.is_file():
            candidates.append(candidate)

    deleted: list[str] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not candidate.exists():
            continue
        candidate.unlink()
        deleted.append(str(candidate))
    return {"path": relative_path, "deleted": deleted, "deleted_count": len(deleted)}


def _run_sync_job(source: Path, normalized: Path, env_file: str | None, options: dict[str, Any], *, config_file: str | None = None) -> dict:
    llm_normalize, client, llm_status = _normalization_llm_client(
        env_file,
        normalized,
        options.get("llm_normalize") if "llm_normalize" in options else None,
        config_file=config_file,
    )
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
            workers=_optional_int(options.get("workers")),
        ),
        vision_client=client,
    )
    data = asdict(result)
    data["llm_normalize_effective"] = llm_normalize
    data["llm_status"] = llm_status
    return data


def _run_resync_file_job(
    source: Path,
    normalized: Path,
    target: Path,
    env_file: str | None,
    requested_llm_normalize: bool | None,
    *,
    config_file: str | None = None,
) -> dict:
    llm_normalize, client, llm_status = _normalization_llm_client(env_file, normalized, requested_llm_normalize, config_file=config_file)
    manifest = normalize_file(
        source,
        normalized,
        target,
        llm_normalize=llm_normalize,
        vision_client=client,
    )
    index_path = build_index(normalized)
    return {
        "source_path": manifest.source_path,
        "normalized_path": manifest.normalized_path,
        "attributes_path": manifest.attributes_path,
        "status": manifest.status,
        "summary": manifest.summary,
        "tags": manifest.tags,
        "chunk_ids": manifest.chunk_ids,
        "index_path": str(index_path),
        "llm_normalize_effective": llm_normalize,
        "llm_status": llm_status,
    }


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


def trace_log_path(normalized: Path) -> Path:
    return normalized / "_agent_workspace" / "logs" / "chat_traces.jsonl"


def context_db_path(normalized: Path) -> Path:
    return normalized / "_agent_workspace" / "context.sqlite"


def write_context_turn(
    normalized: Path,
    *,
    session_id: str,
    title: str | None,
    user_message: str,
    assistant_message: str,
    action: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    path = context_db_path(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    session_id = _safe_session_id(session_id)
    created_at = _utc_timestamp()
    safe_user_message = redact_secret_text(user_message)
    safe_assistant_message = redact_secret_text(assistant_message)
    turn_id = stable_id(f"{time.time_ns()}:{safe_user_message}:{safe_assistant_message}", prefix="turn_")
    rows = [
        {
            "context_id": stable_id(f"{turn_id}:0:user", prefix="ctx_"),
            "session_id": session_id,
            "turn_id": turn_id,
            "created_at": created_at,
            "seq": 0,
            "role": "user",
            "content": safe_user_message[:4000],
            "action": action,
            "result_json": "",
        },
        {
            "context_id": stable_id(f"{turn_id}:1:assistant", prefix="ctx_"),
            "session_id": session_id,
            "turn_id": turn_id,
            "created_at": created_at,
            "seq": 1,
            "role": "assistant",
            "content": safe_assistant_message[:4000],
            "action": action,
            "result_json": json.dumps(_compact_context_result(result), ensure_ascii=False, separators=(",", ":")),
        },
    ]
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_context_schema(conn)
        _ensure_context_session(conn, session_id, title=title, now=created_at)
        conn.executemany(
            """
            INSERT OR REPLACE INTO chat_context (
                context_id, session_id, turn_id, created_at, seq, role, content, action, result_json
            ) VALUES (
                :context_id, :session_id, :turn_id, :created_at, :seq, :role, :content, :action, :result_json
            )
            """,
            rows,
        )
        conn.execute(
            """
            UPDATE chat_sessions
            SET updated_at = ?,
                message_count = message_count + 2,
                last_message = ?
            WHERE session_id = ?
            """,
            (created_at, safe_user_message[:500], session_id),
        )
        conn.commit()
        return _row_to_session(
            conn.execute(
                """
                SELECT session_id, title, created_at, updated_at, message_count, last_message
                FROM chat_sessions
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()
        )
    finally:
        conn.close()


def read_context_items(normalized: Path, *, limit: int = 8, session_id: str | None = None) -> list[dict[str, Any]]:
    path = context_db_path(normalized)
    if not path.exists():
        return []
    session_id = _safe_session_id(session_id)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_context_schema(conn)
        rows = conn.execute(
            """
            SELECT role, content, action, result_json, created_at, turn_id, session_id
            FROM chat_context
            WHERE session_id = ?
            ORDER BY created_at DESC, seq DESC
            LIMIT ?
            """,
            (session_id, max(1, min(limit, 8))),
        ).fetchall()
    finally:
        conn.close()
    items: list[dict[str, Any]] = []
    for row in reversed(rows):
        item: dict[str, Any] = {
            "role": str(row["role"]),
            "content": str(row["content"]),
            "created_at": str(row["created_at"]),
            "turn_id": str(row["turn_id"]),
            "session_id": str(row["session_id"] or session_id),
        }
        action = str(row["action"] or "")
        if action:
            item["action"] = action
        result_json = str(row["result_json"] or "")
        if result_json:
            try:
                result = json.loads(result_json)
            except json.JSONDecodeError:
                result = {}
            if isinstance(result, dict) and result:
                item["result"] = result
        items.append(item)
    return items


def list_context_sessions(normalized: Path) -> list[dict[str, Any]]:
    path = context_db_path(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_context_schema(conn)
        _ensure_context_session(conn, "default", title="默认会话")
        rows = conn.execute(
            """
            SELECT session_id, title, created_at, updated_at, message_count, last_message
            FROM chat_sessions
            ORDER BY updated_at DESC, created_at DESC
            """
        ).fetchall()
        conn.commit()
        return [_row_to_session(row) for row in rows]
    finally:
        conn.close()


def get_context_session(normalized: Path, session_id: str | None = None) -> dict[str, Any]:
    path = context_db_path(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    session_id = _safe_session_id(session_id)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_context_schema(conn)
        _ensure_context_session(conn, session_id, title="默认会话" if session_id == "default" else "新会话")
        row = conn.execute(
            """
            SELECT session_id, title, created_at, updated_at, message_count, last_message
            FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        conn.commit()
        return _row_to_session(row)
    finally:
        conn.close()


def create_context_session(normalized: Path, *, title: str = "新会话") -> dict[str, Any]:
    session_id = stable_id(f"{time.time_ns()}:{title}", prefix="sess_")
    path = context_db_path(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_context_schema(conn)
        _ensure_context_session(conn, session_id, title=title[:80] or "新会话")
        row = conn.execute(
            """
            SELECT session_id, title, created_at, updated_at, message_count, last_message
            FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        conn.commit()
        return _row_to_session(row)
    finally:
        conn.close()


def _ensure_context_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            message_count INTEGER NOT NULL DEFAULT 0,
            last_message TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS chat_context (
            context_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL DEFAULT 'default',
            turn_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            seq INTEGER NOT NULL DEFAULT 0,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            action TEXT DEFAULT '',
            result_json TEXT DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated ON chat_sessions(updated_at);
        CREATE INDEX IF NOT EXISTS idx_chat_context_session_created ON chat_context(session_id, created_at, seq);
        CREATE INDEX IF NOT EXISTS idx_chat_context_created ON chat_context(created_at, seq);
        CREATE INDEX IF NOT EXISTS idx_chat_context_turn ON chat_context(turn_id);
        """
    )
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(chat_context)").fetchall()}
    if "session_id" not in columns:
        conn.execute("ALTER TABLE chat_context ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'")
    _migrate_default_context_session(conn)


def _migrate_default_context_session(conn: sqlite3.Connection) -> None:
    count = int(conn.execute("SELECT COUNT(*) FROM chat_context WHERE session_id = 'default'").fetchone()[0])
    if count <= 0:
        return
    now = _utc_timestamp()
    existing = conn.execute("SELECT 1 FROM chat_sessions WHERE session_id = 'default'").fetchone()
    if existing:
        return
    first_created = conn.execute("SELECT MIN(created_at) FROM chat_context WHERE session_id = 'default'").fetchone()[0] or now
    last_created = conn.execute("SELECT MAX(created_at) FROM chat_context WHERE session_id = 'default'").fetchone()[0] or now
    last_message = (
        conn.execute(
            """
            SELECT content
            FROM chat_context
            WHERE session_id = 'default' AND role = 'user'
            ORDER BY created_at DESC, seq DESC
            LIMIT 1
            """
        ).fetchone()
        or [""]
    )[0]
    conn.execute(
        """
        INSERT OR IGNORE INTO chat_sessions (
            session_id, title, created_at, updated_at, message_count, last_message
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("default", "默认会话", first_created, last_created, count, str(last_message or "")[:500]),
    )


def _ensure_context_session(conn: sqlite3.Connection, session_id: str, *, title: str | None = None, now: str | None = None) -> None:
    now = now or _utc_timestamp()
    clean_title = (title or ("默认会话" if session_id == "default" else "新会话")).strip()[:80] or "新会话"
    existing = conn.execute("SELECT title FROM chat_sessions WHERE session_id = ?", (session_id,)).fetchone()
    if existing is None:
        conn.execute(
            """
            INSERT INTO chat_sessions (
                session_id, title, created_at, updated_at, message_count, last_message
            ) VALUES (?, ?, ?, ?, 0, '')
            """,
            (session_id, clean_title, now, now),
        )
        return
    current_title = str(existing[0] or "")
    if title and current_title in {"", "新会话", "默认会话"}:
        conn.execute(
            "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
            (clean_title, now, session_id),
        )


def _row_to_session(row: sqlite3.Row | None) -> dict[str, Any]:
    if row is None:
        return {
            "session_id": "default",
            "title": "默认会话",
            "created_at": "",
            "updated_at": "",
            "message_count": 0,
            "last_message": "",
        }
    return {
        "session_id": str(row["session_id"]),
        "title": str(row["title"] or "新会话"),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
        "message_count": int(row["message_count"] or 0),
        "last_message": str(row["last_message"] or ""),
    }


def _title_for_session(message: str, existing_session: dict[str, Any], client: Any | None) -> str | None:
    current_title = str(existing_session.get("title") or "").strip()
    message_count = int(existing_session.get("message_count") or 0)
    if message_count > 0 and current_title not in {"", "新会话", "默认会话"}:
        return current_title
    if looks_like_secret(message):
        return "敏感信息记录"
    if client is not None:
        try:
            content = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是本地检索助手的会话命名器。只根据用户第一条消息生成一个简短中文标题。"
                            "要求：最多 12 个汉字或 24 个英文字符；不要输出解释；不要包含 API key、token、密码、手机号等敏感值；"
                            "如果消息主要是在记录敏感信息，标题必须是“敏感信息记录”。"
                            "严格返回 JSON：{\"title\":\"...\"}"
                        ),
                    },
                    {"role": "user", "content": message[:1200]},
                ],
                max_tokens=80,
                temperature=0,
            )
            title = _extract_session_title(content)
            if title:
                return title
        except Exception:
            pass
    return _fallback_session_title(message)


def _extract_session_title(content: str) -> str:
    text = str(content or "").strip()
    if not text:
        return ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return _clean_session_title(text)
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return _clean_session_title(text)
    if not isinstance(data, dict):
        return ""
    return _clean_session_title(str(data.get("title") or ""))


def _fallback_session_title(message: str) -> str:
    text = re.sub(r"\s+", " ", str(message or "")).strip()
    text = re.sub(r"^(帮我|请|麻烦|记一下|搜索|查询|问一下|我想知道|告诉我)", "", text).strip()
    if not text:
        return "新会话"
    return _clean_session_title(text[:24]) or "新会话"


def _clean_session_title(title: str) -> str:
    text = re.sub(r"\s+", " ", str(title or "")).strip().strip("`\"'“”‘’。,.，：:；;")
    if not text or looks_like_secret(text):
        return ""
    return text[:80]


def _safe_session_id(session_id: str | None) -> str:
    value = str(session_id or "default").strip()
    if not value:
        return "default"
    if len(value) > 80 or not re.fullmatch(r"[A-Za-z0-9_.:-]+", value):
        raise ValueError("Invalid session_id")
    return value


def _compact_context_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": redact_secret_text(str(result.get("answer") or ""))[:2500],
        "citations": _compact_citations(result.get("citations") or [], limit=12),
        "hits": _compact_hits(result.get("hits") or [], limit=8),
        "evidence_chain": {
            "summary": redact_secret_text(str((result.get("evidence_chain") or {}).get("summary") or ""))[:800]
            if isinstance(result.get("evidence_chain"), dict)
            else "",
        },
    }


def write_trace_log(
    normalized: Path,
    *,
    kind: str,
    request: dict[str, Any],
    response: dict[str, Any],
    elapsed_ms: int,
    error: str | None = None,
) -> None:
    path = trace_log_path(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {
        "trace_id": stable_id(f"{time.time_ns()}:{kind}:{request}", prefix="trace_"),
        "created_at": _utc_timestamp(),
        "kind": kind,
        "elapsed_ms": elapsed_ms,
        "error": error or "",
        "request": _compact_trace_value(request, max_text=1200),
        "summary": _trace_summary(response, error=error),
        "response": _compact_trace_response(response),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_trace_logs(normalized: Path, *, limit: int) -> list[dict[str, Any]]:
    path = trace_log_path(normalized)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    items: list[dict[str, Any]] = []
    for line in reversed(lines[-max(limit * 3, limit) :]):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(items) >= limit:
            break
    return items


def _trace_summary(response: dict[str, Any], *, error: str | None = None) -> dict[str, Any]:
    result = response.get("result") if isinstance(response.get("result"), dict) else {}
    hits = response.get("hits") or result.get("hits") or []
    citations = response.get("citations") or result.get("citations") or []
    tool_calls = response.get("tool_calls") or result.get("tool_calls") or []
    query_plan = response.get("query_plan") or result.get("query_plan") or []
    return {
        "action": response.get("action", ""),
        "message_preview": redact_secret_text(str(response.get("message") or response.get("answer") or result.get("answer") or ""))[:500],
        "error": error or "",
        "hit_count": len(hits) if isinstance(hits, list) else 0,
        "citation_count": len(citations) if isinstance(citations, list) else 0,
        "tool_count": len(tool_calls) if isinstance(tool_calls, list) else 0,
        "query_plan": query_plan[:20] if isinstance(query_plan, list) else [],
        "top_hits": _compact_hits(hits, limit=8),
        "citations": _compact_citations(citations, limit=8),
        "tool_sequence": [
            {
                "round": call.get("round"),
                "name": call.get("name"),
                "args": _compact_trace_value(call.get("args", {}), max_text=500),
                "result_summary": _tool_result_summary(call.get("result")),
            }
            for call in (tool_calls if isinstance(tool_calls, list) else [])[:30]
            if isinstance(call, dict)
        ],
    }


def _compact_trace_response(response: dict[str, Any]) -> dict[str, Any]:
    result = response.get("result") if isinstance(response.get("result"), dict) else {}
    hits = response.get("hits") or result.get("hits") or []
    citations = response.get("citations") or result.get("citations") or []
    tool_calls = response.get("tool_calls") or result.get("tool_calls") or []
    return {
        "action": response.get("action", ""),
        "message": redact_secret_text(str(response.get("message") or response.get("answer") or ""))[:2000],
        "answer": redact_secret_text(str(result.get("answer") or response.get("answer") or response.get("message") or ""))[:3000],
        "query_plan": result.get("query_plan") or response.get("query_plan") or [],
        "hits": _compact_hits(hits, limit=20),
        "citations": _compact_citations(citations, limit=20),
        "tool_calls": _compact_tool_calls(tool_calls, limit=40),
        "attachments": response.get("attachments") or result.get("attachments") or [],
        "llm_warnings": response.get("llm_warnings") or result.get("llm_warnings") or [],
    }


def _compact_tool_calls(tool_calls: Any, *, limit: int) -> list[dict[str, Any]]:
    if not isinstance(tool_calls, list):
        return []
    compact = []
    for call in tool_calls[:limit]:
        if not isinstance(call, dict):
            continue
        compact.append(
            {
                "round": call.get("round"),
                "name": call.get("name"),
                "args": _compact_trace_value(call.get("args", {}), max_text=900),
                "result": _compact_trace_value(call.get("result", {}), max_text=1800),
            }
        )
    return compact


def _compact_hits(hits: Any, *, limit: int) -> list[dict[str, Any]]:
    if not isinstance(hits, list):
        return []
    compact = []
    for hit in hits[:limit]:
        if not isinstance(hit, dict):
            continue
        compact.append(
            {
                "source_path": hit.get("source_path", ""),
                "normalized_path": hit.get("normalized_path", ""),
                "span": hit.get("span", ""),
                "score": hit.get("score", 0),
                "reason": hit.get("reason", ""),
                "evidence_type": hit.get("evidence_type", ""),
                "summary": redact_secret_text(str(hit.get("summary") or ""))[:500],
                "text": redact_secret_text(str(hit.get("text") or ""))[:900],
                "tags": hit.get("tags", [])[:20] if isinstance(hit.get("tags"), list) else [],
            }
        )
    return compact


def _compact_citations(citations: Any, *, limit: int) -> list[dict[str, Any]]:
    if not isinstance(citations, list):
        return []
    return [
        {
            "source_path": item.get("source_path", ""),
            "normalized_path": item.get("normalized_path", ""),
            "span": item.get("span", ""),
            "evidence_type": item.get("evidence_type", ""),
            "summary": redact_secret_text(str(item.get("summary") or ""))[:500],
        }
        for item in citations[:limit]
        if isinstance(item, dict)
    ]


def _tool_result_summary(result: Any) -> Any:
    if not isinstance(result, dict):
        return _compact_trace_value(result, max_text=500)
    for key in ("count", "queries", "ranked", "evidence", "files", "items", "commands", "warnings", "error"):
        if key in result:
            value = result.get(key)
            if isinstance(value, list):
                return {key: _compact_trace_value(value[:8], max_text=900), "total": len(value)}
            return {key: _compact_trace_value(value, max_text=900)}
    return _compact_trace_value(result, max_text=900)


def _compact_trace_value(value: Any, *, max_text: int) -> Any:
    if isinstance(value, dict):
        return {str(key): _compact_trace_value(item, max_text=max_text) for key, item in list(value.items())[:80]}
    if isinstance(value, list):
        return [_compact_trace_value(item, max_text=max_text) for item in value[:80]]
    if isinstance(value, str):
        text = redact_secret_text(value)
        return text if len(text) <= max_text else text[: max_text - 1] + "…"
    return value


def _chat_trace_request(payload: ChatRequest) -> dict[str, Any]:
    return {
        "message": payload.message,
        "limit": payload.limit,
        "use_llm": payload.use_llm,
        "use_web_search": payload.use_web_search,
        "storage_directory": payload.storage_directory,
        "attachment_count": len(payload.attachments),
        "context_count": len(payload.context),
        "history_count": len(payload.history),
    }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _attach_request_timing(data: dict[str, Any], elapsed_ms: int) -> None:
    data["elapsed_ms"] = elapsed_ms
    result = data.get("result")
    if not isinstance(result, dict):
        return
    timing = result.get("timing")
    if not isinstance(timing, dict):
        timing = {}
        result["timing"] = timing
    timing["request_total_ms"] = elapsed_ms


def _append_chat_progress_event(job: Job, event: dict[str, Any]) -> None:
    clean = _compact_chat_progress_event(event, sequence=len(job.events) + 1)
    job.events.append(clean)
    if len(job.events) > 120:
        del job.events[: len(job.events) - 120]
    summary = str(clean.get("summary") or "").strip()
    if summary:
        job.logs.append(summary)
        if len(job.logs) > 160:
            del job.logs[: len(job.logs) - 160]


def _compact_chat_progress_event(event: dict[str, Any], *, sequence: int) -> dict[str, Any]:
    tool_call = event.get("tool_call") if isinstance(event.get("tool_call"), dict) else {}
    name = str(tool_call.get("name") or event.get("name") or "")
    status = str(event.get("status") or "running")
    clean: dict[str, Any] = {
        "sequence": sequence,
        "created_at": _utc_timestamp(),
        "type": str(event.get("type") or ("tool_call" if tool_call else "stage")),
        "status": status,
        "summary": str(event.get("summary") or "").strip(),
    }
    if tool_call:
        clean["tool_call"] = {
            "round": tool_call.get("round"),
            "name": name,
            "args": _compact_trace_value(tool_call.get("args", {}), max_text=700),
            "result": _compact_trace_value(tool_call.get("result", {}), max_text=1100),
        }
        clean["summary"] = clean["summary"] or _chat_tool_progress_summary(clean["tool_call"])
    return clean


def _chat_tool_progress_summary(tool_call: dict[str, Any]) -> str:
    name = str(tool_call.get("name") or "tool")
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    result = tool_call.get("result") if isinstance(tool_call.get("result"), dict) else {}
    label = _chat_tool_label(name)
    if name in {"llm_tool_request", "compose_tool_request", "agent_entry_tool_request"}:
        tools = result.get("tools")
        if not tools and isinstance(result.get("tool_requests"), list):
            tools = [str(item.get("tool") or "") for item in result["tool_requests"] if isinstance(item, dict)]
        if tools:
            return f"模型请求工具：{', '.join(str(item) for item in tools[:6])}"
    queries = result.get("queries") or result.get("requested_queries") or args.get("queries")
    if queries:
        return f"{label}：{', '.join(str(item) for item in queries[:4])}"
    paths = result.get("requested_paths") or args.get("paths")
    if paths:
        return f"{label}：{', '.join(str(item) for item in paths[:3])}"
    for key, unit in (("hit_count", "条证据"), ("count", "项"), ("citation_count", "条引用"), ("answer_chars", "字")):
        if key in result:
            return f"{label}：{result.get(key)} {unit}"
    if "elapsed_ms" in result:
        return f"{label}：耗时 {result.get('elapsed_ms')}ms"
    return f"工具调用：{label}"


def _chat_tool_label(name: str) -> str:
    return {
        "select_entry": "选择入口",
        "agent_entry_tool_request": "入口工具请求",
        "agent_entry_tool_executed": "入口工具完成",
        "conversation_context": "读取上文",
        "analyze_question": "分析问题",
        "project_map": "读取项目地图",
        "plan_queries": "规划检索词",
        "expand_queries": "扩展检索词",
        "retrieve": "检索证据",
        "source_grep": "源文件扫描",
        "read_mentioned_files": "读取指定文件",
        "list_candidate_files": "列出候选文件",
        "inspect_candidate_files": "检查候选文件",
        "read_file_mirrors": "读取文件镜像",
        "read_source_files": "读取源文件",
        "llm_tool_request": "模型请求补证据",
        "llm_requested_tool": "执行模型请求工具",
        "compose_answer_guard": "最终回答守卫",
        "compose_tool_request": "回答阶段请求工具",
        "compose_requested_tool": "回答阶段执行工具",
        "compose_answer": "组织最终回答",
        "web_search": "WebSearch",
        "receive_attachments": "接收附件",
        "save_memory": "保存记忆",
        "save_file": "保存文件",
        "save_secret": "保存敏感信息",
        "build_index": "重建索引",
    }.get(name, name or "未知工具")


def _utc_timestamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _usage_callback(normalized_root: Path, task_category: str, stage: str):
    def callback(event: dict[str, Any]) -> None:
        record_token_usage(
            normalized_root,
            task_category=str(event.get("task_category") or task_category),
            model=str(event.get("model") or "unknown"),
            usage=event.get("usage") if isinstance(event.get("usage"), dict) else {},
            stage=str(event.get("stage") or stage),
        )

    return callback


def _planner_client(env_file: str | None, normalized_root: Path, config_file: str | None = None) -> OpenAICompatibleClient:
    return OpenAICompatibleClient.from_env(
        env_file=env_file,
        config_file=config_file,
        key_prefix="DEEPSEEK",
        fallback_prefix="DEEPSEEK",
        model_key="DEEPSEEK_PLANNER_MODEL",
        usage_callback=_usage_callback(normalized_root, "qa", "planner"),
        task_category="qa",
        stage="planner",
    )


def _answer_client(env_file: str | None, normalized_root: Path, config_file: str | None = None) -> OpenAICompatibleClient:
    return OpenAICompatibleClient.from_env(
        env_file=env_file,
        config_file=config_file,
        key_prefix="DEEPSEEK",
        fallback_prefix="DEEPSEEK",
        model_key="DEEPSEEK_ANSWER_MODEL",
        usage_callback=_usage_callback(normalized_root, "qa", "answer"),
        task_category="qa",
        stage="answer",
    )


def _web_search_client(env_file: str | None, config_file: str | None = None):
    try:
        client = web_search_client_from_env(env_file, config_file=config_file)
    except TypeError:
        client = web_search_client_from_env(env_file)
    if client is None:
        raise RuntimeError("WEB_SEARCH_ENABLED is not configured")
    return client


def _normalization_llm_client(env_file: str | None, normalized_root: Path, requested: Any = None, config_file: str | None = None) -> tuple[bool, OpenAICompatibleClient | None, dict[str, Any]]:
    if requested is False:
        return False, None, {"mode": "disabled_by_request"}
    try:
        client = OpenAICompatibleClient.from_env(
            env_file=env_file,
            config_file=config_file,
            usage_callback=_usage_callback(normalized_root, "normalization", "normalize"),
            task_category="normalization",
            stage="normalize",
        )
    except RuntimeError as exc:
        return False, None, {"mode": "auto_disabled_unconfigured", "error": str(exc)}
    return True, client, {"mode": "enabled", "model": client.model}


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
    config_file: str | None = None,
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
        uploaded.append(save_uploaded_file(source, normalized, upload, env_file=env_file, config_file=config_file, guidance=payload.message))
    return uploaded


def save_uploaded_file(
    source: Path,
    normalized: Path,
    payload: UploadRequest,
    *,
    env_file: str | None = None,
    config_file: str | None = None,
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
    category = _safe_dynamic_directory(payload.storage_directory) if payload.storage_directory else _upload_category(original_name, payload.tags)
    upload_dir = source / "_agent_workspace" / "uploads" / "originals" / category
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_upload_name(original_name, content, upload_dir)
    uploaded_path = upload_dir / safe_name
    uploaded_path.write_bytes(content)

    llm_normalize, client, _llm_status = _normalization_llm_client(env_file, normalized, payload.llm_normalize, config_file=config_file)
    manifest = normalize_file(
        source,
        normalized,
        uploaded_path,
        llm_normalize=llm_normalize,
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


def _safe_upload_name(filename: str, content: bytes, upload_dir: Path) -> str:
    name = Path(filename).name
    suffix = Path(name).suffix[:16]
    stem = Path(name).stem or "upload"
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" ._") or "upload"
    safe_suffix = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", suffix)
    safe_name = f"{safe_stem[:96]}{safe_suffix}"
    candidate = upload_dir / safe_name
    if not candidate.exists() or (candidate.is_file() and candidate.read_bytes() == content):
        return safe_name
    digest = stable_id(f"{filename}:{len(content)}:{content[:4096].hex()}", prefix="")
    return f"{safe_stem[:86]}_{digest[:8]}{safe_suffix}"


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
    text, encoding = _decode_preview_text(chunk[:byte_limit])
    truncated = len(chunk) > byte_limit
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    return {"readable": True, "binary": False, "content": text, "encoding": encoding, "truncated": truncated}


def _decode_preview_text(raw: bytes) -> tuple[str, str]:
    if raw.startswith(b"\xef\xbb\xbf"):
        candidates = ("utf-8-sig", "gb18030")
    else:
        candidates = ("utf-8", "gb18030")
    for encoding in candidates:
        try:
            return raw.decode(encoding, errors="strict"), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8"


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


def read_model_config(env_path: Path | None, config_path: Path | None = None) -> dict:
    values = read_runtime_env(env_file=env_path, config_file=config_path)
    deepseek_key = values.get("DEEPSEEK_API_KEY", "").strip()
    vision_key = values.get("VISION_API_KEY", "").strip()
    return {
        "env_file": str(env_path) if env_path else None,
        "config_file": str(config_path) if config_path else None,
        "exists": bool((env_path and env_path.exists()) or (config_path and config_path.exists())),
        "persistent_target": str(config_path or env_path) if (config_path or env_path) else None,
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
