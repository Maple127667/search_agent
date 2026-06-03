from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .benchmark import run_capability_benchmark
from .chat_agent import chat
from .config import DEFAULT_CONFIG_PATH, read_config
from .indexer import build_index, inspect_path
from .llm import OpenAICompatibleClient
from .models import stable_id
from .normalizer import SyncOptions, sync_tree
from .retrieval import ask


DEFAULT_DATA_ROOT = Path("data")
DEFAULT_FILES_ROOT = DEFAULT_DATA_ROOT / "files"
DEFAULT_SOURCE_ROOT = DEFAULT_FILES_ROOT
DEFAULT_NORMALIZED_ROOT = DEFAULT_DATA_ROOT / "normalized"


def resolve_web_roots(
    *,
    data_root: str | Path | None = None,
    source_root: str | Path | None = None,
    normalized_root: str | Path | None = None,
    config_file: str | Path | None = None,
) -> tuple[Path, Path]:
    config = read_config(config_file)
    workspace = config.get("workspace") if isinstance(config.get("workspace"), dict) else {}
    configured_data = workspace.get("data_root") if isinstance(workspace.get("data_root"), str) else None
    data = Path(data_root if data_root is not None else (configured_data or DEFAULT_DATA_ROOT))
    files_root = data / "files"
    normalized_base = data / "normalized"
    configured_source = _configured_current_root(workspace)
    legacy_normalized = workspace.get("normalized_root") if isinstance(workspace.get("normalized_root"), str) else None
    source = Path(source_root) if source_root else (Path(configured_source) if configured_source else files_root)
    if normalized_root:
        normalized = Path(normalized_root)
    elif source == files_root:
        normalized = normalized_base
    elif legacy_normalized:
        normalized = Path(legacy_normalized)
    else:
        normalized = _derived_web_normalized_root(normalized_base, source)
    return source, normalized


def _configured_current_root(workspace: dict) -> str | None:
    for key in ("current_root", "source_root"):
        value = workspace.get(key)
        if isinstance(value, str) and value.strip():
            return value
    roots = workspace.get("roots")
    if isinstance(roots, list):
        for value in roots:
            if isinstance(value, str) and value.strip():
                return value
    return None


def _derived_web_normalized_root(normalized_base: Path, source: Path) -> Path:
    safe_name = re_sub_workspace_name(source.name or "workspace")
    return normalized_base / "workspaces" / f"{safe_name[:40]}_{stable_id(str(source), prefix='')[:10]}"


def re_sub_workspace_name(value: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", value).strip("_") or "workspace"


def migrate_legacy_web_source_root(data_root: str | Path, files_root: str | Path, *, source_root_was_explicit: bool = False) -> None:
    if source_root_was_explicit:
        return
    data = Path(data_root)
    legacy = data / "source"
    files = Path(files_root)
    if not legacy.exists() or files.exists():
        return
    legacy.rename(files)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="agent-kb")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sync_parser = subparsers.add_parser("sync")
    sync_parser.add_argument("source")
    sync_parser.add_argument("normalized")
    sync_parser.add_argument("--llm-normalize", action="store_true")
    sync_parser.add_argument("--env-file", default=".env")
    sync_parser.add_argument("--llm-limit", type=int)
    sync_parser.add_argument("--video-sample-interval-seconds", type=int, default=5)
    sync_parser.add_argument("--video-max-frames", type=int, default=60)
    sync_parser.add_argument("--video-max-duration-seconds", type=int, default=600)
    sync_parser.add_argument("--workers", type=int)

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("normalized")

    ask_parser = subparsers.add_parser("ask")
    ask_parser.add_argument("normalized")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--source-root")
    ask_parser.add_argument("--env-file")
    ask_parser.add_argument("--limit", type=int, default=8)
    ask_parser.add_argument("--json", action="store_true")

    chat_parser = subparsers.add_parser("chat")
    chat_parser.add_argument("normalized")
    chat_parser.add_argument("message")
    chat_parser.add_argument("--source-root")
    chat_parser.add_argument("--env-file")
    chat_parser.add_argument("--limit", type=int, default=8)
    chat_parser.add_argument("--use-llm", action="store_true")
    chat_parser.add_argument("--json", action="store_true")

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("normalized")
    inspect_parser.add_argument("--path", required=True)

    web_parser = subparsers.add_parser("web")
    web_parser.add_argument("--host")
    web_parser.add_argument("--port", type=int)
    web_parser.add_argument("--data-root")
    web_parser.add_argument("--source-root")
    web_parser.add_argument("--normalized-root")
    web_parser.add_argument("--env-file")
    web_parser.add_argument("--config-file", default=str(DEFAULT_CONFIG_PATH))
    web_parser.add_argument("--api-token")

    benchmark_parser = subparsers.add_parser("benchmark")
    benchmark_parser.add_argument("--work-dir")
    benchmark_parser.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "sync":
        client = None
        if args.llm_normalize:
            client = OpenAICompatibleClient.from_env(env_file=args.env_file)
        result = sync_tree(
            args.source,
            args.normalized,
            options=SyncOptions(
                llm_normalize=args.llm_normalize,
                env_file=args.env_file,
                llm_limit=args.llm_limit,
                video_sample_interval_seconds=args.video_sample_interval_seconds,
                video_max_frames=args.video_max_frames,
                video_max_duration_seconds=args.video_max_duration_seconds,
                workers=args.workers,
            ),
            vision_client=client,
        )
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0

    if args.command == "index":
        path = build_index(args.normalized)
        print(json.dumps({"index_path": str(path)}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ask":
        client = (
            OpenAICompatibleClient.from_env(
                env_file=args.env_file,
                key_prefix="DEEPSEEK",
                fallback_prefix="DEEPSEEK",
                model_key="DEEPSEEK_ANSWER_MODEL",
            )
            if args.env_file
            else None
        )
        result = ask(args.normalized, args.question, client=client, limit=args.limit)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.answer)
        return 0

    if args.command == "chat":
        router_client = None
        answer_client = None
        if args.use_llm:
            router_client = OpenAICompatibleClient.from_env(
                env_file=args.env_file,
                key_prefix="DEEPSEEK",
                fallback_prefix="DEEPSEEK",
                model_key="DEEPSEEK_PLANNER_MODEL",
            )
            answer_client = OpenAICompatibleClient.from_env(
                env_file=args.env_file,
                key_prefix="DEEPSEEK",
                fallback_prefix="DEEPSEEK",
                model_key="DEEPSEEK_ANSWER_MODEL",
            )
        result = chat(
            args.normalized,
            args.message,
            source_root=args.source_root,
            router_client=router_client,
            answer_client=answer_client,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.message)
        return 0

    if args.command == "inspect":
        print(json.dumps(inspect_path(args.normalized, args.path), ensure_ascii=False, indent=2))
        return 0

    if args.command == "web":
        import uvicorn

        from .web.app import create_app

        config_data = read_config(args.config_file)
        server_config = config_data.get("server") if isinstance(config_data.get("server"), dict) else {}
        workspace_config = config_data.get("workspace") if isinstance(config_data.get("workspace"), dict) else {}
        host = args.host or str(server_config.get("host") or "127.0.0.1")
        port = args.port if args.port is not None else int(server_config.get("port") or 8787)
        env_file = args.env_file or str(workspace_config.get("env_file") or ".env")
        api_token = args.api_token if args.api_token is not None else str(server_config.get("api_token") or "local-dev-token")
        data_root = args.data_root or workspace_config.get("data_root") or str(DEFAULT_DATA_ROOT)
        source_root, normalized_root = resolve_web_roots(
            data_root=data_root,
            source_root=args.source_root,
            normalized_root=args.normalized_root,
            config_file=args.config_file,
        )
        migrate_legacy_web_source_root(data_root, source_root, source_root_was_explicit=bool(args.source_root))
        source_root.mkdir(parents=True, exist_ok=True)
        normalized_root.mkdir(parents=True, exist_ok=True)
        app = create_app(
            source_root=source_root,
            normalized_root=normalized_root,
            env_file=env_file,
            config_file=args.config_file,
            api_token=api_token,
            host=host,
            port=port,
            default_source_root=Path(data_root) / "files",
            normalized_base_root=Path(data_root) / "normalized",
        )
        uvicorn.run(app, host=host, port=port)
        return 0

    if args.command == "benchmark":
        report = run_capability_benchmark(args.work_dir)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            status = "PASS" if report["ok"] else "FAIL"
            print(f"{status}: {report['passed']}/{report['total']} ({report['pass_rate']:.1%})")
            for item in report["results"]:
                mark = "OK" if item["passed"] else "FAIL"
                line = f"- {mark} {item['name']}"
                if item.get("error"):
                    line += f": {item['error']}"
                print(line)
        return 0 if report["ok"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
