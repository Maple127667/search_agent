from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .chat_agent import chat
from .indexer import build_index, inspect_path
from .llm import OpenAICompatibleClient
from .normalizer import SyncOptions, sync_tree
from .retrieval import ask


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
    chat_parser.add_argument("--env-file")
    chat_parser.add_argument("--limit", type=int, default=8)
    chat_parser.add_argument("--use-llm", action="store_true")
    chat_parser.add_argument("--json", action="store_true")

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("normalized")
    inspect_parser.add_argument("--path", required=True)

    web_parser = subparsers.add_parser("web")
    web_parser.add_argument("--host", default="127.0.0.1")
    web_parser.add_argument("--port", type=int, default=8787)
    web_parser.add_argument("--source-root", required=True)
    web_parser.add_argument("--normalized-root", required=True)
    web_parser.add_argument("--env-file", default=".env")
    web_parser.add_argument("--api-token")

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
        result = chat(args.normalized, args.message, router_client=router_client, answer_client=answer_client, limit=args.limit)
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

        app = create_app(
            source_root=args.source_root,
            normalized_root=args.normalized_root,
            env_file=args.env_file,
            api_token=args.api_token,
            host=args.host,
            port=args.port,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
