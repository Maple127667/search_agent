from __future__ import annotations

import html
import io
from pathlib import Path
import json
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import zipfile

import pytest

import search_agent.normalizer as normalizer
from search_agent.indexer import build_index, inspect_path
from search_agent.cli import main
from search_agent.chat_agent import chat
from search_agent.memory import save_memory
from search_agent.models import NORMALIZATION_VERSION, Attributes, Chunk, Manifest
from search_agent.normalizer import SyncOptions, sync_tree
from search_agent.retrieval import SearchHit
from search_agent.retrieval import ask, retrieve
from search_agent.chat_agent import _compose_fallback_answer
from search_agent.chat_agent import _extract_markdown_table_answer
from search_agent.chat_agent import _local_evidence_route_probe
from search_agent.chat_agent import _prepare_agent_planning
from search_agent.chat_agent import _read_file_mirrors
from search_agent.chat_agent import _read_source_files_tool
from search_agent.web_search import WebSearchResult


class FakeVisionClient:
    model = "fake-vision"

    def __init__(self, response: dict | None = None, fail: bool = False) -> None:
        self.response = response or {
            "summary": "机器人安装图片，能看到 IMU 模块和线缆。",
            "description": "画面中有一个安装在机身上的 IMU 模块，旁边有连接线和方向标记。",
            "ocr": "IMU FRONT",
            "tags": ["IMU", "安装", "线缆", "方向标记"],
            "objects": ["IMU模块", "线缆"],
            "visible_text": ["IMU FRONT"],
            "segments": [{"time": "0s", "description": "看到 IMU 安装位置。"}],
            "inferences": ["可能用于姿态估计。"],
        }
        self.fail = fail
        self.calls = 0

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.calls += 1
        if self.fail:
            raise RuntimeError("vision unavailable")
        return json.dumps(self.response, ensure_ascii=False)


class BootstrapOnlyPlanningClient:
    def __init__(self) -> None:
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "needs_tools": False,
                    "reason": "bootstrap can leave analysis and queries to deterministic fallback",
                    "initial_tools": [],
                }
            )
        raise AssertionError(f"unexpected planning LLM call: {system[:120]}")


class FrameCountingVisionClient:
    model = "frame-counter"

    def __init__(self) -> None:
        self.frame_times: list[str] = []
        self.image_count = 0

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        content = messages[-1]["content"]
        self.image_count = sum(1 for item in content if isinstance(item, dict) and item.get("type") == "image_url")
        self.frame_times = [
            str(item.get("text", "")).replace("Frame at approximately ", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and str(item.get("text", "")).startswith("Frame at approximately ")
        ]
        return json.dumps(
            {
                "summary": f"真实视频抽帧 {self.image_count} 帧。",
                "description": "测试视频的真实帧已经按时间间隔送入视觉归一化。",
                "tags": ["real_video", "frame_sampling"],
                "segments": [
                    {"time": time_value, "description": f"第 {index + 1} 个 5 秒采样帧"}
                    for index, time_value in enumerate(self.frame_times)
                ],
            },
            ensure_ascii=False,
        )


def test_agent_planning_uses_single_bootstrap_llm_call_with_deterministic_fallback(tmp_path: Path) -> None:
    client = BootstrapOnlyPlanningClient()
    tool_calls: list[dict] = []

    plan = _prepare_agent_planning(
        tmp_path,
        "Where is the NeedleSymbol setting?",
        tool_calls,
        client=client,
        limit=4,
    )

    assert len(client.messages) == 1
    assert plan.analysis["intent"] == "qa"
    assert plan.queries
    analyze_call = next(item for item in tool_calls if item["name"] == "analyze_question")
    plan_call = next(item for item in tool_calls if item["name"] == "plan_queries")
    assert analyze_call["result"]["llm_elapsed_ms"] == 0
    assert plan_call["result"]["llm_elapsed_ms"] == 0


class FakeWebSearchClient:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, *, limit: int = 5) -> list[WebSearchResult]:
        self.queries.append(query)
        return [
            WebSearchResult(
                title="OfficialTerm Reference",
                url="https://example.com/official-term",
                snippet="OfficialTerm ExternalAlias public background for the question.",
            )
        ][:limit]


class FakeStoragePlannerClient:
    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        system = messages[0]["content"]
        if "Route the user message" in system:
            return json.dumps(
                {
                    "action": "save_memory",
                    "args": {
                        "title": "饮食偏好",
                        "content": "记住我喜欢吃火锅",
                        "kind": "note",
                        "tags": ["chat_memory"],
                    },
                },
                ensure_ascii=False,
            )
        if "规划自动存储分类" in system:
            return json.dumps(
                {
                    "category": "饮食偏好",
                    "tags": ["food", "preference"],
                    "reason": "用户表达了个人饮食偏好。",
                },
                ensure_ascii=False,
            )
        return "{}"


class SingleModelConversationClient:
    def __init__(self) -> None:
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        if "Route the user message" in system:
            return json.dumps(
                {
                    "needs_tools": True,
                    "tool_requests": [
                        {
                            "tool": "conversation",
                            "arguments": {"message": "Which agreement should I sign?"},
                            "reason": "General advice question; no local evidence needed.",
                        }
                    ],
                }
            )
        return "Native single-model conversation answer."


class MisroutingLocalAnswerClient:
    def __init__(self) -> None:
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        user = messages[-1]["content"]
        payload = {}
        if isinstance(user, str) and user.strip().startswith("{"):
            payload = json.loads(user)
        if "Route the user message" in system:
            return json.dumps(
                {
                    "needs_tools": True,
                    "tool_requests": [
                        {
                            "tool": "conversation",
                            "arguments": {"message": "apply_action 输出到哪里？"},
                            "reason": "intentional test misroute",
                        }
                    ],
                }
            )
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "analysis": {
                        "intent": "qa",
                        "subject": "apply_action",
                        "unit": "",
                        "needs_inventory": False,
                        "coverage_mode": "direct",
                        "evidence_goal": "Find local apply_action evidence.",
                        "stop_when": "RouteProbeNeedle appears.",
                    },
                    "queries": ["apply_action RouteProbeNeedle"],
                    "needs_tools": False,
                    "tool_requests": [],
                }
            )
        if "project_map" in payload:
            return json.dumps({"needs_tools": False, "reason": "default collection is enough", "tool_requests": []})
        if "coverage" in payload and "local_evidence" in payload:
            return json.dumps({"needs_tools": False, "reason": "local evidence is enough", "tool_requests": []})
        if "final-answer protocol guard" in system:
            return json.dumps({"needs_tools": False, "reason": "final answer is complete", "tool_requests": []})
        if "evidence_window" in payload:
            evidence_text = json.dumps(payload.get("local_evidence", []), ensure_ascii=False)
            assert "RouteProbeNeedle" in evidence_text
            return "apply_action 会写入目标关节位置命令。"
        if '"queries"' in system:
            return json.dumps({"queries": ["apply_action RouteProbeNeedle"]})
        if "coverage_mode" in system:
            return json.dumps(
                {
                    "intent": "qa",
                    "subject": "apply_action",
                    "unit": "",
                    "needs_inventory": False,
                    "coverage_mode": "direct",
                    "evidence_goal": "Find local apply_action evidence.",
                    "stop_when": "RouteProbeNeedle appears.",
                }
            )
        return "{}"


class SingleModelSearchThenReadClient:
    def __init__(self) -> None:
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        user = messages[-1]["content"]
        payload = {}
        if isinstance(user, str) and user.strip().startswith("{"):
            payload = json.loads(user)
        if "Route the user message" in system:
            return json.dumps({"action": "answer", "args": {"question": "Explain SearchToolTopic."}})
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "analysis": {
                        "intent": "qa",
                        "subject": "SearchToolTopic",
                        "unit": "",
                        "needs_inventory": False,
                        "coverage_mode": "direct",
                        "evidence_goal": "Follow tool-discovered file clues.",
                        "stop_when": "DeepSearchNeedle appears in a file mirror.",
                    },
                    "queries": ["SearchToolTopic"],
                    "needs_tools": False,
                    "tool_requests": [],
                }
            )
        if "final-answer protocol guard" in system:
            return json.dumps({"needs_tools": False, "reason": "final answer is complete", "tool_requests": []})
        if "evidence_window" in payload:
            evidence_text = json.dumps(payload.get("local_evidence", []), ensure_ascii=False)
            assert "coverage_state" in payload
            if "DeepSearchNeedle" in evidence_text:
                assert '"span": "file_mirror"' in evidence_text
                return "SearchToolTopic is explained by DeepSearchNeedle in hidden/target.md."
            if "hidden/target.md" in evidence_text:
                return json.dumps(
                    {
                        "needs_tools": True,
                        "reason": "Need the whole target mirror before answering.",
                        "tool_requests": [
                            {"tool": "read_file_mirrors", "paths": ["hidden/target.md"], "reason": "Read the target file mirror."}
                        ],
                    }
                )
            if "BridgeNeedle" in evidence_text:
                return json.dumps(
                    {
                        "needs_tools": True,
                        "reason": "Need to search the bridge clue.",
                        "tool_requests": [
                            {"tool": "search_queries", "queries": ["BridgeNeedle"], "reason": "Follow the next clue."}
                        ],
                    }
                )
            return json.dumps({"needs_tools": False, "reason": "no useful clue", "tool_requests": []})
        if "project_map" in payload:
            return json.dumps({"needs_tools": False, "reason": "use default collection first", "tool_requests": []})
        if '"queries"' in system:
            return json.dumps({"queries": ["SearchToolTopic"]})
        if "coverage_mode" in system:
            return json.dumps(
                {
                    "intent": "qa",
                    "subject": "SearchToolTopic",
                    "unit": "",
                    "needs_inventory": False,
                    "coverage_mode": "direct",
                    "evidence_goal": "Follow tool-discovered file clues.",
                    "stop_when": "DeepSearchNeedle appears in a file mirror.",
                }
            )
        return "{}"


class SingleModelComposeToolClient:
    def __init__(self) -> None:
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        user = messages[-1]["content"]
        payload = {}
        if isinstance(user, str) and user.strip().startswith("{"):
            payload = json.loads(user)
        if "Route the user message" in system:
            return json.dumps({"action": "answer", "args": {"question": "Explain ComposeToolTopic."}})
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "analysis": {
                        "intent": "qa",
                        "subject": "ComposeToolTopic",
                        "unit": "",
                        "needs_inventory": False,
                        "coverage_mode": "direct",
                        "evidence_goal": "Let final answer compose request tools if needed.",
                        "stop_when": "ComposeNeedle appears in a file mirror.",
                    },
                    "queries": ["ComposeToolTopic"],
                    "needs_tools": True,
                    "tool_requests": [
                        {"tool": "read_file_mirrors", "paths": ["overview.md"], "reason": "Seed compose with topic overview."}
                    ],
                }
            )
        if "project_map" in payload:
            return json.dumps({"needs_tools": False, "reason": "use default collection first", "tool_requests": []})
        if "coverage" in payload and "local_evidence" in payload:
            return json.dumps({"needs_tools": False, "reason": "compose stage should decide", "tool_requests": []})
        if "final-answer protocol guard" in system:
            return json.dumps({"needs_tools": False, "reason": "final answer is complete", "tool_requests": []})
        if "evidence_window" in payload:
            evidence_text = json.dumps(payload.get("local_evidence", []), ensure_ascii=False)
            if "ComposeNeedle" in evidence_text:
                assert '"span": "file_mirror"' in evidence_text
                return "ComposeToolTopic is implemented with ComposeNeedle in impl/compose.md."
            return json.dumps(
                {
                    "needs_tools": True,
                    "reason": "The current evidence only has the topic overview; search the bridge and read the target.",
                    "tool_requests": [
                        {"tool": "search_queries", "queries": ["ComposeBridge"], "reason": "Find the next clue."},
                        {"tool": "read_file_mirrors", "paths": ["impl/compose.md"], "reason": "Read compose implementation."},
                    ],
                }
            )
        if '"queries"' in system:
            return json.dumps({"queries": ["ComposeToolTopic"]})
        if "coverage_mode" in system:
            return json.dumps(
                {
                    "intent": "qa",
                    "subject": "ComposeToolTopic",
                    "unit": "",
                    "needs_inventory": False,
                    "coverage_mode": "direct",
                    "evidence_goal": "Let compose request tools if needed.",
                    "stop_when": "ComposeNeedle appears in a file mirror.",
                }
            )
        return "{}"


class SingleModelRepeatingComposeToolClient(SingleModelComposeToolClient):
    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        user = messages[-1]["content"]
        payload = {}
        if isinstance(user, str) and user.strip().startswith("{"):
            payload = json.loads(user)
        if "Route the user message" in system:
            return json.dumps({"action": "answer", "args": {"question": "Explain ComposeToolTopic."}})
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "analysis": {
                        "intent": "qa",
                        "subject": "ComposeToolTopic",
                        "unit": "",
                        "needs_inventory": False,
                        "coverage_mode": "direct",
                        "evidence_goal": "Do not expose repeated tool requests as final answers.",
                        "stop_when": "ComposeNeedle appears in a file mirror.",
                    },
                    "queries": ["ComposeToolTopic"],
                    "needs_tools": True,
                    "tool_requests": [
                        {"tool": "read_file_mirrors", "paths": ["overview.md"], "reason": "Seed compose with topic overview."}
                    ],
                }
            )
        if "project_map" in payload:
            return json.dumps({"needs_tools": False, "reason": "use default collection first", "tool_requests": []})
        if "coverage" in payload and "local_evidence" in payload:
            return json.dumps({"needs_tools": False, "reason": "compose stage should decide", "tool_requests": []})
        if "final-answer protocol guard" in system:
            return json.dumps({"needs_tools": False, "reason": "guard allows finalization fallback", "tool_requests": []})
        if "evidence_window" in payload:
            return json.dumps(
                {
                    "needs_tools": True,
                    "reason": "Repeated compose request that must not become final UI text.",
                    "tool_requests": [
                        {"tool": "read_file_mirrors", "paths": ["impl/compose.md"], "reason": "Read compose implementation."}
                    ],
                }
            )
        if '"queries"' in system:
            return json.dumps({"queries": ["ComposeToolTopic"]})
        if "coverage_mode" in system:
            return json.dumps(
                {
                    "intent": "qa",
                    "subject": "ComposeToolTopic",
                    "unit": "",
                    "needs_inventory": False,
                    "coverage_mode": "direct",
                    "evidence_goal": "Do not expose repeated tool requests as final answers.",
                    "stop_when": "ComposeNeedle appears in a file mirror.",
                }
            )
        return "{}"


class ComposeOwnsCoverageClient:
    def __init__(self) -> None:
        self.compose_payloads = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        payload = {}
        if isinstance(user, str) and user.strip().startswith("{"):
            payload = json.loads(user)
        if "Route the user message" in system:
            return json.dumps({"action": "answer", "args": {"question": "Explain DirectTopic."}})
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "analysis": {
                        "intent": "qa",
                        "subject": "DirectTopic",
                        "unit": "",
                        "needs_inventory": False,
                        "coverage_mode": "direct",
                        "evidence_goal": "Answer DirectTopic from local evidence.",
                        "stop_when": "ImpossibleNeedle appears.",
                    },
                    "queries": ["DirectTopic"],
                    "needs_tools": False,
                    "tool_requests": [],
                }
            )
        if "project_map" in payload:
            return json.dumps({"needs_tools": False, "reason": "default collection is enough", "tool_requests": []})
        if "evidence_window" in payload:
            self.compose_payloads.append(payload)
            assert payload["coverage_state"]["should_continue"] is True
            evidence_text = json.dumps(payload.get("local_evidence", []), ensure_ascii=False)
            assert "DirectTopic answer is already explicit" in evidence_text
            return "DirectTopic answer is already explicit in notes.md."
        if '"queries"' in system:
            return json.dumps({"queries": ["DirectTopic"]})
        if "coverage_mode" in system:
            return json.dumps(
                {
                    "intent": "qa",
                    "subject": "DirectTopic",
                    "unit": "",
                    "needs_inventory": False,
                    "coverage_mode": "direct",
                    "evidence_goal": "Answer DirectTopic from local evidence.",
                    "stop_when": "ImpossibleNeedle appears.",
                }
            )
        return "{}"


class StrategicRetrievalClient:
    def __init__(self) -> None:
        self.messages = []

    def chat(self, messages, *, max_tokens=1024, temperature=0.2):
        self.messages.append(messages)
        system = messages[0]["content"]
        if "Agent bootstrap planner" in system:
            return json.dumps(
                {
                    "analysis": {
                        "intent": "summary",
                        "subject": "周报",
                        "unit": "篇",
                        "needs_inventory": False,
                        "coverage_mode": "cross_file",
                        "evidence_goal": "覆盖每份候选周报后再综合回答。",
                        "stop_when": "候选周报 source 都至少有一条结构化或正文证据。",
                    },
                    "queries": ["总结所有周报", "周报", "weekly report"],
                    "needs_tools": False,
                    "reason": "parallel collection can cover weekly reports",
                    "initial_tools": [],
                },
                ensure_ascii=False,
            )
        if "分析用户问题要怎样检索文件库" in system:
            return json.dumps(
                {
                    "intent": "summary",
                    "subject": "周报",
                    "unit": "篇",
                    "needs_inventory": False,
                    "coverage_mode": "cross_file",
                    "evidence_goal": "覆盖每份候选周报后再综合回答。",
                    "stop_when": "候选周报 source 都至少有一条结构化或正文证据。",
                },
                ensure_ascii=False,
            )
        if "为文件知识库问答生成" in system:
            return json.dumps({"queries": ["总结所有周报", "周报", "weekly report"]}, ensure_ascii=False)
        return "三篇周报分别涉及播放器架构、稳定性检索链路、视频动作/模型工作。已按每份周报综合。"


def test_sync_normalizes_text_code_image_video_and_spreadsheet(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "robot.py").write_text("import os\n\ndef apply_action(cmd):\n    return cmd\n", encoding="utf-8")
    _write_minimal_png(source / "imu.png")
    _write_minimal_xlsx(source / "parts.xlsx", [["Name", "Count"], ["Bolt", "4"]])
    (source / "inventory.csv").write_text("Part,Count,Location\nBearing,8,Shelf-A\n", encoding="utf-8")
    (source / "demo.mp4").write_bytes(b"fake video")
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    _write_minimal_png(frame_dir / "frame_0001.jpg")

    calls = {}

    def fake_extract(path, *, interval_seconds, max_frames, max_duration_seconds):
        calls["interval_seconds"] = interval_seconds
        calls["max_frames"] = max_frames
        calls["max_duration_seconds"] = max_duration_seconds
        return [str(frame_dir / "frame_0001.jpg")]

    monkeypatch.setattr("search_agent.normalizer.extract_video_frames", fake_extract)
    result = sync_tree(
        source,
        normalized,
        options=SyncOptions(llm_normalize=True),
        vision_client=FakeVisionClient(),
    )

    assert result.manifest_count == 5
    assert (normalized / "robot.py.md").exists()
    assert (normalized / "imu.png.md").exists()
    assert (normalized / "demo.mp4.md").exists()
    assert (normalized / "parts.xlsx.md").exists()
    assert (normalized / "inventory.csv.md").exists()
    assert (normalized / "index.sqlite").exists()
    assert calls == {"interval_seconds": 5, "max_frames": 60, "max_duration_seconds": 600}

    image_attrs = json.loads((normalized / "attributes" / "imu.png.attributes.json").read_text(encoding="utf-8"))
    video_attrs = json.loads((normalized / "attributes" / "demo.mp4.attributes.json").read_text(encoding="utf-8"))
    code_attrs = json.loads((normalized / "attributes" / "robot.py.attributes.json").read_text(encoding="utf-8"))

    assert image_attrs["ocr"] == "IMU FRONT"
    assert "IMU" in image_attrs["tags"]
    assert video_attrs["segments"][0]["description"]
    assert "apply_action" in code_attrs["symbols"]
    csv_hit = retrieve(normalized, "Bearing Shelf-A", limit=5)[0]
    assert csv_hit.source_path == "inventory.csv"
    assert csv_hit.evidence_type == "data"


def test_real_video_is_sampled_every_five_seconds_for_llm_normalization(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    video_path = source / "real_clip.mp4"
    _write_real_test_video(video_path, duration_seconds=16)

    client = FrameCountingVisionClient()
    sync_tree(source, normalized, options=SyncOptions(llm_normalize=True), vision_client=client)

    attrs = json.loads((normalized / "attributes" / "real_clip.mp4.attributes.json").read_text(encoding="utf-8"))
    assert client.image_count == 3
    assert client.frame_times == ["0s", "5s", "10s"]
    assert [item["time"] for item in attrs["segments"]] == ["0s", "5s", "10s"]
    assert "sample_interval:5s" in attrs["tags"]
    assert "sampled_frames:3" in attrs["tags"]
    hit = retrieve(normalized, "真实视频抽帧", limit=5)[0]
    assert hit.source_path == "real_clip.mp4"
    assert hit.evidence_type == "media"


def test_subtitle_transcripts_are_timeline_media_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "demo.srt").write_text(
        "1\n"
        "00:00:05,000 --> 00:00:10,000\n"
        "SubtitleNeedleToken calibration starts.\n\n"
        "2\n"
        "00:00:15,000 --> 00:00:20,000\n"
        "<i>Torque limit is 12 Nm.</i>\n",
        encoding="utf-8",
    )
    (source / "demo.vtt").write_text(
        "WEBVTT\n\n"
        "intro\n"
        "00:00:01.000 --> 00:00:02.000\n"
        "VttNeedleToken visible narration.\n",
        encoding="utf-8",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "demo.srt.attributes.json").read_text(encoding="utf-8"))
    srt_hit = retrieve(normalized, "SubtitleNeedleToken calibration", limit=5)[0]
    vtt_hit = retrieve(normalized, "VttNeedleToken narration", limit=5)[0]

    assert attrs["segments"][0]["time"] == "00:00:05.000-00:00:10.000"
    assert attrs["segments"][1]["text"] == "Torque limit is 12 Nm."
    assert "subtitle" in attrs["tags"]
    assert srt_hit.source_path == "demo.srt"
    assert srt_hit.span == "00:00:05.000-00:00:10.000"
    assert srt_hit.evidence_type == "media"
    assert vtt_hit.source_path == "demo.vtt"
    assert vtt_hit.evidence_type == "media"


def test_html_pages_extract_visible_text_links_and_tables(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "guide.html").write_text(
        """
        <!doctype html>
        <html>
          <head>
            <title>HTML Guide Token</title>
            <style>.hidden { color: red; }</style>
            <script>const ScriptOnlySecret = "must not leak";</script>
          </head>
          <body>
            <h1>PageVisibleToken calibration guide</h1>
            <p>Read the <a href="https://example.com/manual">HtmlLinkNeedle official manual</a>.</p>
            <table>
              <tr><th>Name</th><th>Status</th></tr>
              <tr><td>HtmlTableNeedle</td><td>Gold</td></tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "guide.html.attributes.json").read_text(encoding="utf-8"))
    text_hit = retrieve(normalized, "PageVisibleToken calibration", limit=5)[0]
    link_hit = retrieve(normalized, "HtmlLinkNeedle official manual example.com", limit=5)[0]
    table_hit = retrieve(normalized, "HtmlTableNeedle Gold", limit=5)[0]
    markdown = (normalized / "guide.html.md").read_text(encoding="utf-8")

    assert {"html", "table", "links"}.issubset(set(attrs["tags"]))
    assert text_hit.source_path == "guide.html"
    assert text_hit.evidence_type == "doc"
    assert link_hit.source_path == "guide.html"
    assert table_hit.source_path == "guide.html"
    assert table_hit.evidence_type == "data"
    assert "ScriptOnlySecret" not in markdown


def test_markdown_front_matter_headings_tasks_and_links_are_indexed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "plan.md").write_text(
        "---\n"
        "owner: Ada\n"
        "status: active\n"
        "release:\n"
        "  week: 7\n"
        "---\n\n"
        "# Agent Roadmap\n\n"
        "See [design spec](https://example.com/spec) for the contract.\n\n"
        "## Retrieval Tasks\n\n"
        "- [ ] Tune evidence reranking\n"
        "- [x] Keep citations visible\n",
        encoding="utf-8",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "plan.md.attributes.json").read_text(encoding="utf-8"))
    symbols = {(item["name"], item["kind"], item["line"]) for item in attrs["symbol_details"]}

    assert {"markdown", "headings", "front_matter", "tasks", "links"}.issubset(set(attrs["tags"]))
    assert {"owner", "status", "release", "release.week"}.issubset(set(attrs["config_keys"]))
    assert ("Agent Roadmap", "h1", 8) in symbols
    assert ("Retrieval Tasks", "h2", 12) in symbols
    assert ("Tune evidence reranking", "task_open", 14) in symbols
    assert ("Keep citations visible", "task_done", 15) in symbols
    assert ("design spec", "link", 10) in symbols
    assert any(chunk["span"] == "L12-L15" and "Retrieval Tasks" in chunk["text"] for chunk in attrs["chunks"])
    assert retrieve(normalized, "release.week Ada", limit=5)[0].source_path == "plan.md"
    assert retrieve(normalized, "design spec contract", limit=5)[0].source_path == "plan.md"


def test_xlsx_sparse_cell_coordinates_preserve_empty_columns(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_sparse_xlsx(source / "sparse.xlsx")

    sync_tree(source, normalized)
    markdown = (normalized / "sparse.xlsx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "SparseHeaderC SparseValueC", limit=5)[0]

    assert "| SparseHeaderA | Column 2 | SparseHeaderC |" in markdown
    assert "| SparseValueA |  | SparseValueC |" in markdown
    assert hit.source_path == "sparse.xlsx"
    assert hit.evidence_type == "data"


def test_xlsx_hyperlinks_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_xlsx_with_hyperlink(
        source / "linked_sheet.xlsx",
        label="XlsxLinkNeedle Spec",
        target="https://docs.example.com/spec",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "linked_sheet.xlsx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "linked_sheet.xlsx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "XlsxLinkNeedle docs.example.com/spec", limit=5)[0]

    assert "links" in attrs["tags"]
    assert ("XlsxLinkNeedle Spec", "link") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "[XlsxLinkNeedle Spec](https://docs.example.com/spec)" in markdown
    assert hit.source_path == "linked_sheet.xlsx"
    assert hit.evidence_type == "data"


def test_xlsx_merged_cells_are_expanded_for_table_context(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_merged_xlsx(source / "merged.xlsx")

    sync_tree(source, normalized)
    markdown = (normalized / "merged.xlsx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "MergedHeaderNeedle Owner QA", limit=5)[0]

    assert "| MergedHeaderNeedle | MergedHeaderNeedle | MergedHeaderNeedle |" in markdown
    assert "| Region | Owner | Status |" in markdown
    assert hit.source_path == "merged.xlsx"
    assert hit.evidence_type == "data"


def test_xlsx_defined_names_and_tables_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_xlsx_with_defined_name_and_table(source / "structure.xlsx")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "structure.xlsx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "structure.xlsx.md").read_text(encoding="utf-8")
    defined_hit = retrieve(normalized, "NamedRangeNeedle ConfigThreshold", limit=5)[0]
    defined_range_hit = retrieve(normalized, "NamedBlockNeedle RangeKeyNeedle BlockValueNeedle", limit=5)[0]
    table_hit = retrieve(normalized, "TableNeedleRecords Status Owner", limit=5)[0]

    assert "defined_names" in attrs["tags"]
    assert "tables" in attrs["tags"]
    assert ("NamedRangeNeedle", "defined_name") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("BlockValueNeedle", "defined_name_value") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("TableNeedleRecords", "table") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Workbook Structure" in markdown
    assert "RangeKeyNeedle | BlockValueNeedle" in markdown
    assert defined_hit.source_path == "structure.xlsx"
    assert defined_hit.span == "workbook_structure"
    assert defined_range_hit.source_path == "structure.xlsx"
    assert defined_range_hit.span == "workbook_structure"
    assert table_hit.source_path == "structure.xlsx"
    assert table_hit.span == "workbook_structure"


def test_xlsx_hidden_sheet_state_is_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_xlsx_with_hidden_sheets(source / "hidden_book.xlsx")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "hidden_book.xlsx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "hidden_book.xlsx.md").read_text(encoding="utf-8")
    hidden_content_hit = retrieve(normalized, "HiddenSheetNeedle secret threshold", limit=5)[0]
    hidden_state_hit = retrieve(normalized, "HiddenConfig state hidden", limit=5)[0]
    very_hidden_state_hit = retrieve(normalized, "VeryHiddenConfig state veryHidden", limit=5)[0]

    assert {"hidden_sheets", "very_hidden_sheets"}.issubset(set(attrs["tags"]))
    assert ("HiddenConfig", "hidden_sheet") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "HiddenConfig: state=hidden" in markdown
    assert "VeryHiddenConfig: state=veryHidden" in markdown
    assert hidden_content_hit.source_path == "hidden_book.xlsx"
    assert hidden_content_hit.evidence_type == "data"
    assert hidden_state_hit.span == "workbook_structure"
    assert very_hidden_state_hit.span == "workbook_structure"


def test_xlsx_data_validations_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_xlsx_with_data_validations(source / "validated.xlsx")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "validated.xlsx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "validated.xlsx.md").read_text(encoding="utf-8")
    list_hit = retrieve(normalized, "ValidationNeedle Approved Rejected Pending", limit=5)[0]
    range_hit = retrieve(normalized, "ValidationLimitNeedle 1 10", limit=5)[0]

    assert "data_validations" in attrs["tags"]
    assert ('"ValidationNeedle,Approved,Rejected,Pending"', "data_validation") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "Data validations:" in markdown
    assert "formula1=\"ValidationNeedle,Approved,Rejected,Pending\"" in markdown
    assert "error=ValidationLimitNeedle must be between 1 and 10" in markdown
    assert list_hit.source_path == "validated.xlsx"
    assert list_hit.span == "workbook_structure"
    assert range_hit.source_path == "validated.xlsx"
    assert range_hit.span == "workbook_structure"


def test_xlsx_pivot_tables_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_xlsx_with_pivot_table(source / "pivot_book.xlsx")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "pivot_book.xlsx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "pivot_book.xlsx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PivotNeedleSummary RevenuePivotNeedle Region Status", limit=5)[0]

    symbols = {(item["name"], item["kind"]) for item in attrs["symbol_details"]}
    assert "pivot_tables" in attrs["tags"]
    assert ("PivotNeedleSummary", "pivot_table") in symbols
    assert ("RevenuePivotNeedle", "pivot_field") in symbols
    assert ("Sum of RevenuePivotNeedle", "pivot_data_field") in symbols
    assert "Pivot tables:" in markdown
    assert "rows=Region" in markdown
    assert "columns=Status" in markdown
    assert "values=Sum of RevenuePivotNeedle (sum)" in markdown
    assert hit.source_path == "pivot_book.xlsx"
    assert hit.span == "workbook_structure"
    assert hit.evidence_type == "data"


def test_xlsx_charts_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_xlsx_with_chart(source / "chart_book.xlsx")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "chart_book.xlsx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "chart_book.xlsx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "ChartNeedleRevenue TrendSeriesNeedle Q1 Q2", limit=5)[0]

    symbols = {(item["name"], item["kind"]) for item in attrs["symbol_details"]}
    assert "charts" in attrs["tags"]
    assert ("ChartNeedleRevenue", "chart") in symbols
    assert ("TrendSeriesNeedle", "chart_series") in symbols
    assert ("Q1", "chart_category") in symbols
    assert "Charts:" in markdown
    assert "series=TrendSeriesNeedle" in markdown
    assert "categories=Q1, Q2" in markdown
    assert hit.source_path == "chart_book.xlsx"
    assert hit.span == "workbook_structure"
    assert hit.evidence_type == "data"


def test_zip_archive_text_entries_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    with zipfile.ZipFile(source / "bundle.zip", "w") as archive:
        archive.writestr("reports/week_01.md", "# Week 01\n\nArchiveWeeklyToken rollout summary.")
        archive.writestr("config/settings.yaml", "models:\n  answer:\n    name: archive-model\n")
        archive.writestr(
            "logs/events.ndjson",
            '{"event":"tool_call","tool":"retrieve","status":"ok"}\n'
            '{"event":"answer","summary":"ArchiveJsonlNeedle","latency_ms":73}\n',
        )
        archive.writestr(
            "tables/euro.csv",
            "Part;Count;Location\nArchiveEuroBearing;19;Shelf-Q\n",
        )
        archive.writestr("../escape.txt", "must not appear")
        archive.writestr("binary/blob.bin", b"\x00\x01\x02")

    result = sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "bundle.zip.attributes.json").read_text(encoding="utf-8"))
    hit = retrieve(normalized, "ArchiveWeeklyToken", limit=5)[0]
    config_hit = retrieve(normalized, "models.answer.name archive-model", limit=5)[0]
    jsonl_hit = retrieve(normalized, "ArchiveJsonlNeedle latency_ms 73", limit=5)[0]
    csv_hit = retrieve(normalized, "ArchiveEuroBearing Shelf-Q", limit=5)[0]
    markdown = (normalized / "bundle.zip.md").read_text(encoding="utf-8")

    assert result.manifest_count == 1
    assert "zip" in attrs["tags"]
    assert "models.answer.name" in attrs["config_keys"]
    assert "latency_ms" in attrs["config_keys"]
    assert any("Location" in chunk["tags"] for chunk in attrs["chunks"] if chunk["span"].startswith("tables/euro.csv:"))
    assert hit.source_path == "bundle.zip"
    assert hit.span.startswith("reports/week_01.md:")
    assert hit.evidence_type == "doc"
    assert config_hit.source_path == "bundle.zip"
    assert config_hit.span.startswith("config/settings.yaml:")
    assert config_hit.evidence_type == "config"
    assert jsonl_hit.source_path == "bundle.zip"
    assert jsonl_hit.span == "logs/events.ndjson:record:2"
    assert jsonl_hit.evidence_type == "data"
    assert csv_hit.source_path == "bundle.zip"
    assert csv_hit.span.startswith("tables/euro.csv:")
    assert csv_hit.evidence_type == "data"
    assert "Delimiter: `semicolon`" in markdown
    assert "| ArchiveEuroBearing | 19 | Shelf-Q |" in markdown
    assert "must not appear" not in markdown


def test_markdown_table_answer_uses_requested_column_header() -> None:
    text = "\n".join(
        [
            "Rows: 2",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| ArchiveEuroBearing | 19 | Shelf-Q |",
        ]
    )

    assert _extract_markdown_table_answer("What Location does ArchiveEuroBearing list?", text) == "Location = Shelf-Q"


def test_markdown_table_answer_can_sum_numeric_column() -> None:
    text = "\n".join(
        [
            "Rows: 3",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| Bearing | 8 | Shelf-A |",
            "| Controller | 2 | Shelf-B |",
        ]
    )

    assert _extract_markdown_table_answer("What total Count does this table list?", text) == "Count total = 10"


def test_markdown_table_answer_can_sum_numeric_column_with_row_filter() -> None:
    text = "\n".join(
        [
            "Rows: 4",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| Bearing | 8 | Shelf-A |",
            "| Controller | 2 | Shelf-B |",
            "| Bearing | 4 | Shelf-B |",
        ]
    )

    assert _extract_markdown_table_answer("What total Count does this table list for Bearing Shelf-B?", text) == "Count total = 4"


def test_markdown_table_answer_can_average_numeric_column() -> None:
    text = "\n".join(
        [
            "Rows: 3",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| Bearing | 8 | Shelf-A |",
            "| Controller | 2 | Shelf-B |",
        ]
    )

    assert _extract_markdown_table_answer("What average Count does this table list?", text) == "Count average = 5"


def test_markdown_table_answer_can_count_matching_rows() -> None:
    text = "\n".join(
        [
            "Rows: 3",
            "",
            "| Task | Owner | Status |",
            "| --- | --- | --- |",
            "| Calibrate | QA | Done |",
            "| Inspect | Ops | Open |",
        ]
    )

    assert _extract_markdown_table_answer("How many tasks have Status Done?", text) == "matching rows = 1"


def test_markdown_table_answer_can_find_highest_numeric_row() -> None:
    text = "\n".join(
        [
            "Rows: 3",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| Bearing | 8 | Shelf-A |",
            "| Controller | 2 | Shelf-B |",
        ]
    )

    assert (
        _extract_markdown_table_answer("Which Part has the highest Count?", text)
        == "Part = Bearing; Count = 8"
    )


def test_fallback_table_answer_checks_beyond_top_four_hits() -> None:
    table_text = "\n".join(
        [
            "Rows: 2",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| ArchiveEuroBearing | 19 | Shelf-Q |",
        ]
    )
    hits = [
        SearchHit(
            chunk_id=f"decoy-{index}",
            source_path=f"decoy_{index}.md",
            normalized_path=f"decoy_{index}.md.md",
            span="L1",
            text="MANIFEST-LOCATION-TOKEN is recorded in the uploaded note body.",
            summary="decoy",
            tags=[],
            evidence_type="doc",
            score=100 - index,
            reason="test",
        )
        for index in range(4)
    ]
    hits.append(
        SearchHit(
            chunk_id="table",
            source_path="archive_bundle.zip",
            normalized_path="archive_bundle.zip.md",
            span="tables/euro.csv:L1-L7",
            text=table_text,
            summary="table",
            tags=["table"],
            evidence_type="data",
            score=50,
            reason="test",
        )
    )

    answer = _compose_fallback_answer("What Location does ArchiveEuroBearing list?", hits, ["Location"])

    assert "Location = Shelf-Q" in answer


def test_count_fallback_prefers_table_sum_over_file_count() -> None:
    table_text = "\n".join(
        [
            "Rows: 3",
            "",
            "| Part | Count | Location |",
            "| --- | --- | --- |",
            "| Bearing | 8 | Shelf-A |",
            "| Controller | 2 | Shelf-B |",
        ]
    )
    hit = SearchHit(
        chunk_id="inventory",
        source_path="inventory.csv",
        normalized_path="inventory.csv.md",
        span="L1-L7",
        text=table_text,
        summary="inventory table",
        tags=["table"],
        evidence_type="data",
        score=90,
        reason="test",
    )

    answer = _compose_fallback_answer(
        "What total Count does inventory.csv list?",
        [hit],
        ["inventory.csv Count"],
        analysis={"intent": "count", "subject": "Count"},
        aggregation={"mode": "count_distinct_source_path", "count": 1},
    )

    assert "Count total = 10" in answer


def test_zip_archive_embedded_documents_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    build = tmp_path / "build"
    normalized = tmp_path / "normalized"
    source.mkdir()
    build.mkdir()
    _write_minimal_docx(build / "packed_manual.docx", ["EmbeddedDocxToken service interval is weekly."])
    _write_minimal_xlsx(build / "packed_metrics.xlsx", [["Metric", "Value"], ["EmbeddedExcelToken", "73"]])
    _write_minimal_pdf(build / "packed_spec.pdf", "EmbeddedPdfToken page evidence.")
    with zipfile.ZipFile(source / "mixed_bundle.zip", "w") as archive:
        archive.write(build / "packed_manual.docx", "docs/packed_manual.docx")
        archive.write(build / "packed_metrics.xlsx", "sheets/packed_metrics.xlsx")
        archive.write(build / "packed_spec.pdf", "pdfs/packed_spec.pdf")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "mixed_bundle.zip.attributes.json").read_text(encoding="utf-8"))
    docx_hit = retrieve(normalized, "EmbeddedDocxToken weekly", limit=5)[0]
    xlsx_hit = retrieve(normalized, "EmbeddedExcelToken 73", limit=5)[0]
    pdf_hit = retrieve(normalized, "EmbeddedPdfToken evidence", limit=5)[0]

    assert "zip_embedded" in attrs["tags"]
    assert docx_hit.source_path == "mixed_bundle.zip"
    assert docx_hit.span.startswith("docs/packed_manual.docx:")
    assert docx_hit.evidence_type == "doc"
    assert xlsx_hit.source_path == "mixed_bundle.zip"
    assert xlsx_hit.span.startswith("sheets/packed_metrics.xlsx:")
    assert xlsx_hit.evidence_type == "data"
    assert pdf_hit.source_path == "mixed_bundle.zip"
    assert pdf_hit.span.startswith("pdfs/packed_spec.pdf:P1")
    assert pdf_hit.evidence_type == "doc"


def test_zip_archive_nested_zip_entries_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    deepest = io.BytesIO()
    with zipfile.ZipFile(deepest, "w") as archive:
        archive.writestr("deep/final.md", "# Final\n\nNestedArchiveDepthToken survives recursive archive normalization.")
    middle = io.BytesIO()
    with zipfile.ZipFile(middle, "w") as archive:
        archive.writestr("inner/deeper.zip", deepest.getvalue())
    with zipfile.ZipFile(source / "nested_bundle.zip", "w") as archive:
        archive.writestr("packs/middle.zip", middle.getvalue())

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "nested_bundle.zip.attributes.json").read_text(encoding="utf-8"))
    hit = retrieve(normalized, "NestedArchiveDepthToken recursive", limit=5)[0]
    markdown = (normalized / "nested_bundle.zip.md").read_text(encoding="utf-8")

    assert "zip_embedded" in attrs["tags"]
    assert hit.source_path == "nested_bundle.zip"
    assert hit.span.startswith("packs/middle.zip:inner/deeper.zip:deep/final.md:")
    assert hit.evidence_type == "doc"
    assert "packs/middle.zip" in markdown
    assert "inner/deeper.zip" in markdown
    assert "NestedArchiveDepthToken" in markdown


def test_tar_gz_archive_entries_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    payload = b"# Operations\n\nTarArchiveToken confirms compressed tar normalization.\n"
    with tarfile.open(source / "ops_bundle.tar.gz", "w:gz") as archive:
        info = tarfile.TarInfo("docs/ops.md")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "ops_bundle.tar.gz.attributes.json").read_text(encoding="utf-8"))
    hit = retrieve(normalized, "TarArchiveToken compressed tar", limit=5)[0]
    markdown = (normalized / "ops_bundle.tar.gz.md").read_text(encoding="utf-8")

    assert "tar" in attrs["tags"]
    assert attrs["file_type"] == "tar.gz"
    assert hit.source_path == "ops_bundle.tar.gz"
    assert hit.span.startswith("docs/ops.md:")
    assert hit.evidence_type == "doc"
    assert "TarArchiveToken" in markdown


def test_ipynb_cells_are_normalized_as_searchable_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_ipynb(source / "analysis.ipynb")

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "analysis.ipynb.attributes.json").read_text(encoding="utf-8"))
    markdown_hit = retrieve(normalized, "NotebookDecisionToken", limit=5)[0]
    code_hit = retrieve(normalized, "notebook_transform NOTEBOOK_RESULT", limit=5)[0]
    output_hit = retrieve(normalized, "NotebookOutputToken completed", limit=5)[0]

    assert "notebook" in attrs["tags"]
    assert "notebook_transform" in attrs["symbols"]
    assert "pandas" in attrs["imports"]
    assert markdown_hit.source_path == "analysis.ipynb"
    assert markdown_hit.evidence_type == "doc"
    assert code_hit.source_path == "analysis.ipynb"
    assert code_hit.evidence_type == "runtime_code"
    assert output_hit.source_path == "analysis.ipynb"


def test_llm_failure_does_not_block_sync_and_is_indexed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_png(source / "broken.png")
    (source / "note.txt").write_text("normal text still syncs", encoding="utf-8")

    result = sync_tree(
        source,
        normalized,
        options=SyncOptions(llm_normalize=True),
        vision_client=FakeVisionClient(fail=True),
    )

    assert result.manifest_count == 2
    attrs = json.loads((normalized / "attributes" / "broken.png.attributes.json").read_text(encoding="utf-8"))
    assert attrs["status"] == "failed"
    assert "vision unavailable" in attrs["error"]
    assert (normalized / "note.txt.md").exists()
    hits = retrieve(normalized, "normal text", limit=3)
    assert hits[0].source_path == "note.txt"


def test_image_without_llm_is_marked_pending_not_fully_normalized(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_png(source / "panel.png")

    result = sync_tree(source, normalized)

    assert result.manifest_count == 1
    assert result.failed_count == 0
    manifest = json.loads((normalized / "panel.png.manifest.json").read_text(encoding="utf-8"))
    attrs = json.loads((normalized / "attributes" / "panel.png.attributes.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "pending"
    assert attrs["status"] == "pending"
    assert manifest["summary"] == "Image media; visual LLM normalization pending."
    assert "width:1" in attrs["tags"]
    assert retrieve(normalized, "visual LLM normalization pending", limit=3)[0].source_path == "panel.png"


def test_video_frame_extraction_failure_is_retryable_pending(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "clip.mp4").write_bytes(b"fake video bytes")
    monkeypatch.setattr(normalizer, "extract_video_frames", lambda *_args, **_kwargs: [])

    result = sync_tree(
        source,
        normalized,
        options=SyncOptions(llm_normalize=True),
        vision_client=FakeVisionClient(),
    )

    assert result.failed_count == 0
    manifest = json.loads((normalized / "clip.mp4.manifest.json").read_text(encoding="utf-8"))
    attrs = json.loads((normalized / "attributes" / "clip.mp4.attributes.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "pending"
    assert attrs["status"] == "pending"
    assert "visual_llm_pending" in attrs["tags"]
    assert "llm_failed" in attrs["tags"]


def test_sync_reuses_unchanged_normalized_file_but_rebuilds_index(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "note.txt").write_text("IncrementalReuseToken stays searchable", encoding="utf-8")

    first = sync_tree(source, normalized)
    assert first.manifest_count == 1
    assert first.skipped_count == 0
    (normalized / "index.sqlite").unlink()

    def should_not_normalize(*_args, **_kwargs):
        raise AssertionError("unchanged file should reuse normalized artifacts")

    monkeypatch.setattr(normalizer, "normalize_file", should_not_normalize)
    second = sync_tree(source, normalized)

    assert second.manifest_count == 1
    assert second.skipped_count == 1
    assert (normalized / "index.sqlite").exists()
    assert retrieve(normalized, "IncrementalReuseToken", limit=3)[0].source_path == "note.txt"


def test_sync_rebuilds_legacy_normalized_version_even_when_source_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "note.txt").write_text("VersionedMirrorToken survives migration", encoding="utf-8")

    first = sync_tree(source, normalized)
    assert first.skipped_count == 0
    manifest_path = normalized / "note.txt.manifest.json"
    attributes_path = normalized / "attributes" / "note.txt.attributes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    attrs = json.loads(attributes_path.read_text(encoding="utf-8"))
    assert manifest["normalization_version"] == NORMALIZATION_VERSION
    assert attrs["normalization_version"] == NORMALIZATION_VERSION

    manifest.pop("normalization_version")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (normalized / "note.txt.md").write_text("# stale legacy mirror\n", encoding="utf-8")

    second = sync_tree(source, normalized)
    rebuilt_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert second.skipped_count == 0
    assert rebuilt_manifest["normalization_version"] == NORMALIZATION_VERSION
    assert "VersionedMirrorToken" in (normalized / "note.txt.md").read_text(encoding="utf-8")


def test_pending_media_reuses_without_llm_but_runs_when_llm_enabled(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_png(source / "panel.png")

    first = sync_tree(source, normalized)
    assert first.skipped_count == 0
    assert json.loads((normalized / "panel.png.manifest.json").read_text(encoding="utf-8"))["status"] == "pending"

    second = sync_tree(source, normalized)
    assert second.skipped_count == 1
    assert json.loads((normalized / "panel.png.manifest.json").read_text(encoding="utf-8"))["status"] == "pending"

    client = FakeVisionClient()
    third = sync_tree(source, normalized, options=SyncOptions(llm_normalize=True), vision_client=client)
    manifest = json.loads((normalized / "panel.png.manifest.json").read_text(encoding="utf-8"))

    assert third.skipped_count == 0
    assert client.calls == 1
    assert manifest["status"] == "active"
    assert "llm_normalized" in manifest["tags"]


def test_pdf_without_text_or_llm_is_marked_pending(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "scan.pdf").write_bytes(b"%PDF-1.4\n% incomplete scanned placeholder\n")

    result = sync_tree(source, normalized)

    assert result.failed_count == 0
    manifest = json.loads((normalized / "scan.pdf.manifest.json").read_text(encoding="utf-8"))
    attrs = json.loads((normalized / "attributes" / "scan.pdf.attributes.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "pending"
    assert attrs["status"] == "pending"
    assert "visual_llm_pending" in attrs["tags"]


def test_file_level_normalization_exception_does_not_abort_parallel_sync(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "broken.txt").write_text("this file raises outside normal fallback", encoding="utf-8")
    (source / "keep.txt").write_text("KeepGoingToken remains searchable", encoding="utf-8")

    real_normalize_file = normalizer.normalize_file

    def raising_normalize_file(source_root, normalized_root, source_file, **kwargs):
        if source_file.name == "broken.txt":
            raise RuntimeError("synthetic outer normalization crash")
        return real_normalize_file(source_root, normalized_root, source_file, **kwargs)

    monkeypatch.setattr(normalizer, "normalize_file", raising_normalize_file)

    result = sync_tree(source, normalized, options=SyncOptions(workers=2))

    assert result.manifest_count == 2
    assert result.failed_count == 1
    assert result.errors and result.errors[0]["source_path"] == "broken.txt"
    broken_manifest = json.loads((normalized / "broken.txt.manifest.json").read_text(encoding="utf-8"))
    assert broken_manifest["status"] == "failed"
    assert "synthetic outer normalization crash" in broken_manifest["error"]
    assert (normalized / "keep.txt.md").exists()
    assert retrieve(normalized, "KeepGoingToken", limit=3)[0].source_path == "keep.txt"


def test_sync_reads_utf16_docx_pdf_pptx_and_indexes_them(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "utf16_config.txt").write_bytes(
        "motor_port=can0\r\n控制模式=位置闭环\r\n".encode("utf-16le")
    )
    _write_minimal_docx(
        source / "manual.docx",
        ["DOCX 维护手册", "减速器需要每周检查润滑。"],
        tables=[[["Maintenance Item", "Frequency"], ["Lubrication", "Weekly"]]],
        extra_parts={
            "word/header1.xml": ["HeaderSafetyCode H-772"],
            "word/footer1.xml": ["FooterRevision R-2026"],
            "word/footnotes.xml": ["FootnoteCalibrationInterval 30 days"],
            "word/comments.xml": ["CommentOwner QA reviewer"],
        },
    )
    _write_basic_rtf(source / "legacy_notes.rtf", "RTFLegacySignal service window is Friday.")
    _write_fake_legacy_doc(source / "old_manual.doc", "DOCLegacySignal hydraulic pressure threshold is 31 bar.")
    _write_minimal_xlsx(
        source / "metrics.xlsx",
        {
            "Metrics": [["Metric", "Value"], ["Active Users", "42"]],
            "Limits": [["Name", "Value"], ["Torque Limit", "12 Nm"]],
        },
    )
    _write_mixed_cell_xlsx(source / "cell_types.xlsx")
    _write_binary_xls(source / "legacy.xls", {"Legacy": [["Legacy Metric", "Value"], ["Old Users", "17"]]})
    _write_html_xls(source / "html_export.xls", [["HTML Metric", "Value"], ["Browser Export", "OK"]])
    (source / "inventory.csv").write_text("Part,Count,Location\nBearing,8,Shelf-A\n", encoding="utf-8")
    (source / "schedule.tsv").write_text("Task\tOwner\tStatus\nCalibrate\tQA\tDone\n", encoding="utf-8")
    _write_minimal_pdf(source / "spec.pdf", ["PDF overview page", "PDF page two torque limit is 12 Nm"])
    _write_minimal_pptx(
        source / "deck.pptx",
        slides=[
            {
                "texts": ["Launch Plan", "DeckSlideCode ALPHA-9"],
                "tables": [[["Milestone", "Owner"], ["Prototype", "R&D"]]],
                "notes": ["SpeakerNote Follow up with QA"],
            }
        ],
    )

    sync_tree(source, normalized)

    utf16_attrs = json.loads((normalized / "attributes" / "utf16_config.txt.attributes.json").read_text(encoding="utf-8"))
    assert "encoding:utf-16le" in utf16_attrs["tags"]
    assert "line_endings:CRLF" in utf16_attrs["tags"]

    assert retrieve(normalized, "位置闭环", limit=5)[0].source_path == "utf16_config.txt"
    assert retrieve(normalized, "润滑", limit=5)[0].source_path == "manual.docx"
    assert retrieve(normalized, "Maintenance Frequency Weekly", limit=5)[0].source_path == "manual.docx"
    assert retrieve(normalized, "HeaderSafetyCode H-772", limit=5)[0].source_path == "manual.docx"
    assert retrieve(normalized, "FootnoteCalibrationInterval 30 days", limit=5)[0].source_path == "manual.docx"
    rtf_hit = retrieve(normalized, "RTFLegacySignal service window Friday", limit=5)[0]
    doc_hit = retrieve(normalized, "DOCLegacySignal hydraulic pressure 31 bar", limit=5)[0]
    assert rtf_hit.source_path == "legacy_notes.rtf"
    assert rtf_hit.evidence_type == "doc"
    assert doc_hit.source_path == "old_manual.doc"
    assert doc_hit.evidence_type == "doc"
    assert retrieve(normalized, "Limits Torque Limit 12 Nm", limit=5)[0].source_path == "metrics.xlsx"
    assert retrieve(normalized, "InlineNote FormulaResult 84 TRUE", limit=5)[0].source_path == "cell_types.xlsx"
    assert retrieve(normalized, "PendingFormula SUM 1 2", limit=5)[0].source_path == "cell_types.xlsx"
    assert retrieve(normalized, "Reviewer approved threshold CellCommentToken", limit=5)[0].source_path == "cell_types.xlsx"
    legacy_hit = retrieve(normalized, "Legacy Metric Old Users 17", limit=5)[0]
    html_xls_hit = retrieve(normalized, "HTML Metric Browser Export OK", limit=5)[0]
    assert legacy_hit.source_path == "legacy.xls"
    assert legacy_hit.evidence_type == "data"
    assert html_xls_hit.source_path == "html_export.xls"
    assert html_xls_hit.evidence_type == "data"
    csv_hit = retrieve(normalized, "Bearing Shelf-A", limit=5)[0]
    tsv_hit = retrieve(normalized, "Calibrate QA Done", limit=5)[0]
    assert csv_hit.source_path == "inventory.csv"
    assert csv_hit.evidence_type == "data"
    assert tsv_hit.source_path == "schedule.tsv"
    assert tsv_hit.evidence_type == "data"
    pptx_hit = retrieve(normalized, "DeckSlideCode ALPHA-9 Prototype R&D", limit=5)[0]
    pptx_notes_hit = retrieve(normalized, "SpeakerNote Follow up with QA", limit=5)[0]
    assert pptx_hit.source_path == "deck.pptx"
    assert pptx_hit.evidence_type == "doc"
    assert pptx_notes_hit.source_path == "deck.pptx"
    pdf_hit = retrieve(normalized, "page two torque limit", limit=5)[0]
    assert pdf_hit.source_path == "spec.pdf"
    assert pdf_hit.span == "P2"


def test_pdf_tables_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_pdf(
        source / "table_spec.pdf",
        "Part    Count    Location\nPdfTableNeedleBearing    8    Shelf-A\nController    2    Shelf-B",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "table_spec.pdf.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "table_spec.pdf.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PdfTableNeedleBearing Count Location Shelf-A", limit=5)[0]

    assert "tables" in attrs["tags"]
    assert ("Part", "table_column") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Tables" in markdown
    assert "| Part | Count | Location |" in markdown
    assert "| PdfTableNeedleBearing | 8 | Shelf-A |" in markdown
    assert hit.source_path == "table_spec.pdf"
    assert hit.span == "tables"
    assert hit.evidence_type == "data"


def test_complex_mixed_structured_office_evidence_is_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_docx_with_comment(
        source / "commented_manual.docx",
        author="Complex Reviewer",
        comment="ComplexDocxNeedle verify torque note",
    )
    _write_xlsx_with_defined_name_and_table(source / "structure.xlsx")
    _write_minimal_pdf(
        source / "table_spec.pdf",
        "Part    Count    Location\nComplexPdfRotor    9    Shelf-CX\nController    2    Shelf-D",
    )

    sync_tree(source, normalized)
    docx_hit = retrieve(normalized, "ComplexDocxNeedle torque Complex Reviewer", limit=5)[0]
    xlsx_hit = retrieve(normalized, "NamedBlockNeedle RangeKeyNeedle BlockValueNeedle", limit=5)[0]
    pdf_hit = retrieve(normalized, "ComplexPdfRotor Count Location Shelf-CX", limit=5)[0]

    assert (docx_hit.source_path, docx_hit.span, docx_hit.evidence_type) == ("commented_manual.docx", "comments", "doc")
    assert (xlsx_hit.source_path, xlsx_hit.span, xlsx_hit.evidence_type) == ("structure.xlsx", "workbook_structure", "data")
    assert (pdf_hit.source_path, pdf_hit.span, pdf_hit.evidence_type) == ("table_spec.pdf", "tables", "data")


def test_ooxml_variant_extensions_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_docx(source / "macro_manual.docm", ["DocmVariantToken macro-enabled manual."])
    _write_minimal_pptx(
        source / "macro_deck.pptm",
        slides=[{"texts": ["PptmVariantToken macro-enabled deck."], "notes": []}],
    )
    _write_minimal_xlsx(source / "template_metrics.xltx", [["Metric", "Value"], ["XltxVariantToken", "21"]])

    sync_tree(source, normalized)
    docm_attrs = json.loads((normalized / "attributes" / "macro_manual.docm.attributes.json").read_text(encoding="utf-8"))
    pptm_attrs = json.loads((normalized / "attributes" / "macro_deck.pptm.attributes.json").read_text(encoding="utf-8"))
    xltx_attrs = json.loads((normalized / "attributes" / "template_metrics.xltx.attributes.json").read_text(encoding="utf-8"))

    assert "docm" in docm_attrs["tags"]
    assert "pptm" in pptm_attrs["tags"]
    assert "xltx" in xltx_attrs["tags"]
    assert retrieve(normalized, "DocmVariantToken manual", limit=5)[0].source_path == "macro_manual.docm"
    assert retrieve(normalized, "PptmVariantToken deck", limit=5)[0].source_path == "macro_deck.pptm"
    assert retrieve(normalized, "XltxVariantToken 21", limit=5)[0].source_path == "template_metrics.xltx"


def test_semicolon_csv_is_detected_as_structured_table(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "euro_inventory.csv").write_text(
        "Part;Count;Location\nEuroBearing;17;Shelf-Z\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    attrs = json.loads((normalized / "attributes" / "euro_inventory.csv.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "euro_inventory.csv.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "EuroBearing Shelf-Z", limit=5)[0]

    assert "delimiter:semicolon" in attrs["tags"]
    assert {"Part", "Count", "Location"}.issubset(set(attrs["tags"]))
    assert "Delimiter: `semicolon`" in markdown
    assert "| Part | Count | Location |" in markdown
    assert "| EuroBearing | 17 | Shelf-Z |" in markdown
    assert hit.source_path == "euro_inventory.csv"
    assert hit.evidence_type == "data"


def test_jsonl_records_are_structured_searchable_data(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "events.jsonl").write_text(
        '{"event":"tool_call","tool":"read_file","status":"ok","meta":{"path":"src/app.py"}}\n'
        '{"event":"answer","summary":"JsonlNeedle final answer","latency_ms":42}\n',
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    attrs = json.loads((normalized / "attributes" / "events.jsonl.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "events.jsonl.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "JsonlNeedle latency_ms 42", limit=5)[0]

    assert "jsonl" in attrs["tags"]
    assert "structured_data" in attrs["tags"]
    assert "records:2" in attrs["tags"]
    assert {"event", "tool", "status", "meta.path", "summary", "latency_ms"}.issubset(set(attrs["config_keys"]))
    assert "Records: `2`" in markdown
    assert "`meta.path`" in markdown
    assert hit.source_path == "events.jsonl"
    assert hit.evidence_type == "data"
    assert hit.span == "record:2"


def test_docx_hyperlinks_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_docx_with_hyperlink(
        source / "linked_manual.docx",
        label="DocxLinkNeedle safety spec",
        target="https://example.com/safety-spec",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "linked_manual.docx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "linked_manual.docx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "DocxLinkNeedle safety spec example.com/safety-spec", limit=5)[0]

    assert "links" in attrs["tags"]
    assert ("DocxLinkNeedle safety spec", "link") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "[DocxLinkNeedle safety spec](https://example.com/safety-spec)" in markdown
    assert hit.source_path == "linked_manual.docx"
    assert hit.evidence_type == "doc"


def test_docx_tracked_changes_are_normalized_as_separate_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_docx_with_tracked_changes(
        source / "reviewed_manual.docx",
        inserted="InsertedChangeNeedle new inspection interval",
        deleted="DeletedChangeNeedle obsolete torque note",
        author="QA Reviewer",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "reviewed_manual.docx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "reviewed_manual.docx.md").read_text(encoding="utf-8")
    deleted_hit = retrieve(normalized, "DeletedChangeNeedle obsolete torque note", limit=5)[0]
    inserted_hit = retrieve(normalized, "InsertedChangeNeedle inspection interval QA Reviewer", limit=5)[0]

    assert "tracked_changes" in attrs["tags"]
    assert ("DeletedChangeNeedle obsolete torque note", "tracked_change") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("QA Reviewer", "tracked_change_author") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Tracked Changes" in markdown
    assert "deleted (QA Reviewer" in markdown
    assert deleted_hit.source_path == "reviewed_manual.docx"
    assert deleted_hit.span == "tracked_changes"
    assert inserted_hit.source_path == "reviewed_manual.docx"
    assert inserted_hit.evidence_type == "doc"


def test_docx_content_controls_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_docx_with_content_control(
        source / "form_manual.docx",
        alias="CustomerStatus",
        tag="customer.status",
        text="Approved",
        items=["Approved", "Rejected", "Pending"],
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "form_manual.docx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "form_manual.docx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "CustomerStatus customer.status Approved Pending", limit=5)[0]

    symbols = {(item["name"], item["kind"]) for item in attrs["symbol_details"]}
    assert "content_controls" in attrs["tags"]
    assert ("CustomerStatus", "content_control") in symbols
    assert ("customer.status", "content_control_tag") in symbols
    assert ("Approved", "content_control_value") in symbols
    assert "## Content Controls" in markdown
    assert "Options=Approved, Rejected, Pending" in markdown
    assert hit.source_path == "form_manual.docx"
    assert hit.span == "content_controls"
    assert hit.evidence_type == "doc"


def test_docx_comments_are_normalized_as_separate_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_docx_with_comment(
        source / "commented_manual.docx",
        author="Word Reviewer",
        comment="DocxCommentNeedle verify installation torque",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "commented_manual.docx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "commented_manual.docx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "DocxCommentNeedle installation torque Word Reviewer", limit=5)[0]

    symbols = {(item["name"], item["kind"]) for item in attrs["symbol_details"]}
    assert "comment" in attrs["tags"]
    assert ("DocxCommentNeedle verify installation torque", "comment") in symbols
    assert ("Word Reviewer", "comment_author") in symbols
    assert "## Comments" in markdown
    assert "Word Reviewer" in markdown
    assert hit.source_path == "commented_manual.docx"
    assert hit.span == "comments"
    assert hit.evidence_type == "doc"


def test_pptx_hyperlinks_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pptx_with_hyperlink(
        source / "linked_deck.pptx",
        label="PptxLinkNeedle Spec",
        target="https://slides.example.com/spec",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "linked_deck.pptx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "linked_deck.pptx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PptxLinkNeedle slides.example.com/spec", limit=5)[0]

    assert "links" in attrs["tags"]
    assert ("PptxLinkNeedle Spec", "link") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "[PptxLinkNeedle Spec](https://slides.example.com/spec)" in markdown
    assert hit.source_path == "linked_deck.pptx"
    assert hit.evidence_type == "doc"


def test_pptx_comments_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pptx_with_comment(
        source / "reviewed_deck.pptx",
        author="Slide Reviewer",
        comment="PptCommentNeedle tighten launch claim",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "reviewed_deck.pptx.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "reviewed_deck.pptx.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PptCommentNeedle launch claim Slide Reviewer", limit=5)[0]

    assert "comment" in attrs["tags"]
    assert ("PptCommentNeedle tighten launch claim", "comment") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("Slide Reviewer", "comment_author") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Comments" in markdown
    assert "PptCommentNeedle tighten launch claim" in markdown
    assert hit.source_path == "reviewed_deck.pptx"
    assert hit.span == "comments"
    assert hit.evidence_type == "doc"


def test_ooxml_metadata_is_normalized_and_searchable_for_office_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_docx(
        source / "meta_manual.docx",
        [],
        metadata={"title": "DocxMetaNeedle Maintenance", "creator": "Docx Metadata Owner"},
    )
    _write_minimal_pptx(
        source / "meta_deck.pptx",
        [],
        metadata={"title": "PptxMetaNeedle Launch Deck", "subject": "Slides metadata"},
    )
    _write_minimal_xlsx(
        source / "meta_sheet.xlsx",
        {"Empty": []},
        metadata={"title": "XlsxMetaNeedle Metrics Workbook", "keywords": "spreadsheet metadata"},
    )

    sync_tree(source, normalized)
    docx_attrs = json.loads((normalized / "attributes" / "meta_manual.docx.attributes.json").read_text(encoding="utf-8"))
    pptx_attrs = json.loads((normalized / "attributes" / "meta_deck.pptx.attributes.json").read_text(encoding="utf-8"))
    xlsx_attrs = json.loads((normalized / "attributes" / "meta_sheet.xlsx.attributes.json").read_text(encoding="utf-8"))
    docx_hit = retrieve(normalized, "DocxMetaNeedle Maintenance", limit=5)[0]
    pptx_hit = retrieve(normalized, "PptxMetaNeedle Launch Deck", limit=5)[0]
    xlsx_hit = retrieve(normalized, "XlsxMetaNeedle Metrics Workbook", limit=5)[0]

    assert "metadata" in docx_attrs["tags"]
    assert "metadata" in pptx_attrs["tags"]
    assert "metadata" in xlsx_attrs["tags"]
    assert ("DocxMetaNeedle Maintenance", "metadata") in {
        (item["name"], item["kind"]) for item in docx_attrs["symbol_details"]
    }
    assert docx_hit.source_path == "meta_manual.docx"
    assert docx_hit.span == "metadata"
    assert docx_hit.evidence_type == "doc"
    assert pptx_hit.source_path == "meta_deck.pptx"
    assert pptx_hit.span == "metadata"
    assert pptx_hit.evidence_type == "doc"
    assert xlsx_hit.source_path == "meta_sheet.xlsx"
    assert xlsx_hit.span == "metadata"
    assert xlsx_hit.evidence_type == "data"


def test_ooxml_alt_text_is_normalized_and_searchable_for_office_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_docx_with_alt_text(
        source / "alt_manual.docx",
        title="DocxAltNeedle diagram",
        description="DocxAltNeedle wiring diagram shows the IMU cable direction.",
    )
    _write_pptx_with_alt_text(
        source / "alt_deck.pptx",
        title="PptxAltNeedle architecture",
        description="PptxAltNeedle flowchart shows retrieval and ranking.",
    )
    _write_xlsx_with_alt_text(
        source / "alt_sheet.xlsx",
        title="XlsxAltNeedle chart",
        description="XlsxAltNeedle chart marks the weekly report trend.",
    )

    sync_tree(source, normalized)
    docx_attrs = json.loads((normalized / "attributes" / "alt_manual.docx.attributes.json").read_text(encoding="utf-8"))
    pptx_attrs = json.loads((normalized / "attributes" / "alt_deck.pptx.attributes.json").read_text(encoding="utf-8"))
    xlsx_attrs = json.loads((normalized / "attributes" / "alt_sheet.xlsx.attributes.json").read_text(encoding="utf-8"))
    docx_hit = retrieve(normalized, "DocxAltNeedle wiring diagram", limit=5)[0]
    pptx_hit = retrieve(normalized, "PptxAltNeedle flowchart", limit=5)[0]
    xlsx_hit = retrieve(normalized, "XlsxAltNeedle weekly report trend", limit=5)[0]

    assert "alt_text" in docx_attrs["tags"]
    assert "alt_text" in pptx_attrs["tags"]
    assert "alt_text" in xlsx_attrs["tags"]
    assert ("DocxAltNeedle diagram", "alt_text") in {
        (item["name"], item["kind"]) for item in docx_attrs["symbol_details"]
    }
    assert docx_hit.source_path == "alt_manual.docx"
    assert docx_hit.span == "alt_text"
    assert docx_hit.evidence_type == "doc"
    assert pptx_hit.source_path == "alt_deck.pptx"
    assert pptx_hit.span == "alt_text"
    assert pptx_hit.evidence_type == "doc"
    assert xlsx_hit.source_path == "alt_sheet.xlsx"
    assert xlsx_hit.span == "alt_text"
    assert xlsx_hit.evidence_type == "data"


def test_scanned_pdf_uses_vision_fallback_when_text_is_empty(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_pdf(source / "scanned.pdf", "")
    client = FakeVisionClient(
        {
            "summary": "扫描 PDF 页面包含维修编号。",
            "description": "第一页是扫描表单，能看到 ScannedPdfNeedleToken。",
            "ocr": "ScannedPdfNeedleToken FORM-42",
            "tags": ["scanned_pdf", "ocr"],
            "objects": ["document page"],
            "visible_text": ["ScannedPdfNeedleToken", "FORM-42"],
            "segments": [{"time": "P1", "description": "第一页 OCR: ScannedPdfNeedleToken FORM-42"}],
        }
    )

    sync_tree(source, normalized, options=SyncOptions(llm_normalize=True), vision_client=client)
    attrs = json.loads((normalized / "attributes" / "scanned.pdf.attributes.json").read_text(encoding="utf-8"))
    hit = retrieve(normalized, "ScannedPdfNeedleToken FORM-42", limit=5)[0]

    assert client.calls == 1
    assert attrs["status"] == "active"
    assert "visual_pdf" in attrs["tags"]
    assert "llm_normalized" in attrs["tags"]
    assert attrs["ocr"] == "ScannedPdfNeedleToken FORM-42"
    assert hit.source_path == "scanned.pdf"
    assert hit.evidence_type == "doc"
    assert hit.span in {"visual", "P1"}


def test_pdf_link_annotations_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pdf_with_link(
        source / "linked.pdf",
        label="PdfLinkNeedle external spec",
        target="https://pdf.example.com/spec",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "linked.pdf.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "linked.pdf.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PdfLinkNeedle pdf.example.com/spec", limit=5)[0]

    assert "links" in attrs["tags"]
    assert ("PdfLinkNeedle external spec", "link") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "[PdfLinkNeedle external spec](https://pdf.example.com/spec)" in markdown
    assert hit.source_path == "linked.pdf"
    assert hit.span == "links"
    assert hit.evidence_type == "doc"


def test_pdf_text_annotations_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pdf_with_text_annotation(
        source / "review.pdf",
        author="QA Reviewer",
        contents="PdfAnnotationNeedle approve after torque review",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "review.pdf.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "review.pdf.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PdfAnnotationNeedle torque review QA Reviewer", limit=5)[0]

    assert "annotations" in attrs["tags"]
    assert ("PdfAnnotationNeedle approve after torque review", "annotation") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("QA Reviewer", "annotation_author") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Annotations" in markdown
    assert "PdfAnnotationNeedle approve after torque review" in markdown
    assert hit.source_path == "review.pdf"
    assert hit.span == "annotations"
    assert hit.evidence_type == "doc"


def test_pdf_metadata_and_outline_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pdf_with_metadata_outline(
        source / "catalog.pdf",
        title="PdfMetaNeedle Maintenance Manual",
        author="QA Metadata Team",
        outline_titles=["PdfOutlineNeedle Calibration", "PdfOutlineNeedle Safety"],
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "catalog.pdf.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "catalog.pdf.md").read_text(encoding="utf-8")
    metadata_hit = retrieve(normalized, "PdfMetaNeedle Maintenance Manual", limit=5)[0]
    outline_hit = retrieve(normalized, "PdfOutlineNeedle Calibration", limit=5)[0]

    assert attrs["status"] == "active"
    assert "metadata" in attrs["tags"]
    assert "outline" in attrs["tags"]
    assert ("PdfMetaNeedle Maintenance Manual", "metadata") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("PdfOutlineNeedle Calibration", "outline") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Metadata" in markdown
    assert "## Outline" in markdown
    assert metadata_hit.source_path == "catalog.pdf"
    assert metadata_hit.span == "metadata"
    assert outline_hit.source_path == "catalog.pdf"
    assert outline_hit.span == "outline"


def test_pdf_embedded_text_attachment_is_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pdf_with_attachment(
        source / "packet.pdf",
        filename="notes.txt",
        content=b"PdfAttachmentNeedle calibration packet is inside the PDF attachment.",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "packet.pdf.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "packet.pdf.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PdfAttachmentNeedle calibration packet", limit=5)[0]

    assert "attachments" in attrs["tags"]
    assert ("notes.txt", "attachment") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "notes.txt" in markdown
    assert "PdfAttachmentNeedle" in markdown
    assert hit.source_path == "packet.pdf"
    assert hit.span.startswith("attachment:notes.txt:")
    assert hit.evidence_type == "doc"


def test_pdf_form_fields_are_normalized_and_searchable(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_pdf_with_form_field(
        source / "work_order.pdf",
        field_name="WorkOrder",
        value="PdfFormNeedle WO-42",
        tooltip="Work order number",
    )

    sync_tree(source, normalized)
    attrs = json.loads((normalized / "attributes" / "work_order.pdf.attributes.json").read_text(encoding="utf-8"))
    markdown = (normalized / "work_order.pdf.md").read_text(encoding="utf-8")
    hit = retrieve(normalized, "PdfFormNeedle WO-42", limit=5)[0]

    assert "form_fields" in attrs["tags"]
    assert ("WorkOrder", "form_field") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert ("PdfFormNeedle WO-42", "form_field_value") in {
        (item["name"], item["kind"]) for item in attrs["symbol_details"]
    }
    assert "## Form Fields" in markdown
    assert "WorkOrder: PdfFormNeedle WO-42" in markdown
    assert hit.source_path == "work_order.pdf"
    assert hit.span == "form_fields"
    assert hit.evidence_type == "doc"


def test_retrieval_uses_chunks_symbols_tags_and_citations(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "driver.py").write_text(
        "class MotorDriver:\n"
        "    def send_torque(self, torque):\n"
        "        return {'torque': torque}\n",
        encoding="utf-8",
    )
    (source / "config.yaml").write_text("motor_id: 3\ncan_port: can0\n", encoding="utf-8")
    sync_tree(source, normalized)

    symbol_hits = retrieve(normalized, "send_torque", limit=5)
    config_hits = retrieve(normalized, "can_port", limit=5)
    answer = ask(normalized, "send_torque 使用什么证据", limit=5)

    assert symbol_hits[0].source_path == "driver.py"
    assert config_hits[0].source_path == "config.yaml"
    assert answer.citations
    assert "driver.py" in answer.answer


def test_multilanguage_code_symbols_and_imports_are_indexed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "widget.ts").write_text(
        "import { ref } from 'vue'\n"
        "export interface WidgetConfig { enabled: boolean }\n"
        "export type WidgetMode = 'safe' | 'fast'\n"
        "export const buildWidget = (config: WidgetConfig) => config.enabled\n",
        encoding="utf-8",
    )
    (source / "lib.rs").write_text(
        "use crate::config::RuntimeConfig;\n"
        "pub trait SafetyGate { fn allow(&self) -> bool; }\n"
        "pub fn compute_limit(value: i32) -> i32 { value.min(10) }\n",
        encoding="utf-8",
    )
    (source / "init.lua").write_text(
        "local json = require('dkjson')\n"
        "local function boot_agent()\n"
        "  return json.encode({ok=true})\n"
        "end\n",
        encoding="utf-8",
    )

    sync_tree(source, normalized)
    ts_attrs = inspect_path(normalized, "widget.ts")["attributes"]
    rs_attrs = inspect_path(normalized, "lib.rs")["attributes"]
    lua_attrs = inspect_path(normalized, "init.lua")["attributes"]
    ts_hit = retrieve(normalized, "buildWidget WidgetConfig", limit=5)[0]
    rs_hit = retrieve(normalized, "compute_limit SafetyGate RuntimeConfig", limit=5)[0]
    lua_hit = retrieve(normalized, "boot_agent dkjson", limit=5)[0]

    assert {"WidgetConfig", "WidgetMode", "buildWidget"}.issubset(set(ts_attrs["symbols"]))
    assert "vue" in ts_attrs["imports"]
    assert {"SafetyGate", "compute_limit"}.issubset(set(rs_attrs["symbols"]))
    assert "crate::config::RuntimeConfig" in rs_attrs["imports"]
    assert "boot_agent" in lua_attrs["symbols"]
    assert "dkjson" in lua_attrs["imports"]
    assert {"name": "buildWidget", "kind": "function", "line": 4} in ts_attrs["symbol_details"]
    assert {"name": "compute_limit", "kind": "function", "line": 3} in rs_attrs["symbol_details"]
    assert {"name": "boot_agent", "kind": "function", "line": 2} in lua_attrs["symbol_details"]
    assert ts_hit.source_path == "widget.ts"
    assert rs_hit.source_path == "lib.rs"
    assert lua_hit.source_path == "init.lua"


def test_nested_config_paths_are_indexed_and_answered(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "app.yaml").write_text(
        "models:\n"
        "  answer:\n"
        "    name: deepseek-chat\n"
        "    temperature: 0.2\n"
        "  normalize:\n"
        "    name: vision-model\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    attrs = json.loads((normalized / "attributes" / "app.yaml.attributes.json").read_text(encoding="utf-8"))
    assert "models.answer.name" in attrs["config_keys"]
    assert {
        "name": "models.answer.name",
        "kind": "config_key",
        "line": 3,
    } in attrs["symbol_details"]

    answer = chat(normalized, "What is models.answer.name in app.yaml?", limit=5)

    assert "`models.answer.name` = `deepseek-chat`" in answer.message
    assert any(citation["source_path"] == "app.yaml" for citation in answer.result["citations"])


def test_chat_reads_live_source_changes_before_resync(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    config = source / "live_config.yaml"
    config.write_text("LIVE_LIMIT: 10\n", encoding="utf-8")
    sync_tree(source, normalized)

    config.write_text("LIVE_LIMIT: 20\n", encoding="utf-8")
    result = chat(normalized, "What is LIVE_LIMIT in live_config.yaml?", source_root=source, limit=5)

    source_grep = next(item for item in result.tool_calls if item["name"] == "source_grep")
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]
    assert source_grep["result"]["count"] >= 1
    assert ranked[0]["source_path"] == "live_config.yaml"
    assert "source_grep" in ranked[0]["reason"] or "mentioned_source_file" in ranked[0]["reason"]
    assert "`LIVE_LIMIT` = `20`" in result.message
    assert "`LIVE_LIMIT` = `10`" not in result.message


def test_comparison_questions_keep_evidence_from_multiple_sources(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "release_alpha.md").write_text(
        "# Release Alpha\n\nDeployment mode is beta and rollout window is Friday.\n",
        encoding="utf-8",
    )
    (source / "release_beta.md").write_text(
        "# Release Beta\n\nDeployment mode is stable and rollout window is Monday.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(
        normalized,
        "Compare deployment mode in release_alpha.md and release_beta.md.",
        source_root=source,
        limit=4,
    )
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]
    verification = next(item for item in result.tool_calls if item["name"] == "verify_evidence")["result"]
    cited_sources = {citation["source_path"] for citation in result.result["citations"]}

    assert {"release_alpha.md", "release_beta.md"}.issubset({item["source_path"] for item in ranked})
    assert {"release_alpha.md", "release_beta.md"}.issubset(cited_sources)
    assert "comparison_requested" in verification["conflict_signals"]
    assert "beta" in result.message
    assert "stable" in result.message


def test_chat_inspects_candidate_file_attributes_for_structure_questions(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    _write_minimal_docx(
        source / "manual.docx",
        ["Manual body text."],
        tables=[[["Item", "Frequency"], ["Lubrication", "Weekly"]]],
        metadata={"title": "InspectMetaNeedle Manual", "creator": "QA"},
        extra_parts={"word/header1.xml": ["HeaderInspectNeedle"]},
    )
    sync_tree(source, normalized)

    result = chat(normalized, "请概览 manual.docx 的结构、标签和证据块", limit=5)
    inspect_call = next(item for item in result.tool_calls if item["name"] == "inspect_candidate_files")
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]

    inspected = inspect_call["result"]["files"][0]
    assert inspected["source_path"] == "manual.docx"
    assert {"docx", "metadata", "table", "header"}.issubset(set(inspected["tags"]))
    assert inspected["chunk_count"] >= 2
    assert ranked[0]["source_path"] == "manual.docx"
    assert ranked[0]["span"] == "inspect"
    assert "inspect_candidate_files" in ranked[0]["reason"]
    assert any(citation["source_path"] == "manual.docx" and citation["span"] == "inspect" for citation in result.result["citations"])


def test_chat_continues_from_weak_grep_to_pdf_value_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "README.md").write_text(
        "\n".join(
            [
                "RoboParty design notes and project setup.",
                "RoboParty design overview for contributors.",
                "RoboParty design system work in progress.",
            ]
        ),
        encoding="utf-8",
    )
    _write_minimal_pdf(
        source / "brand-standard.pdf",
        "RoboParty brand standard color value is #2F80ED. Secondary color is #A855F7.",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "What is the RoboParty standard color value?", source_root=source, limit=4)

    coverage_checks = [item for item in result.tool_calls if item["name"] == "coverage_check"]
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]
    assert coverage_checks
    assert ranked[0]["source_path"] == "brand-standard.pdf"
    assert result.result["citations"][0]["source_path"] == "brand-standard.pdf"
    assert "#2F80ED" in result.message
    assert "brand-standard.pdf" in result.message


def test_synced_generic_question_skips_redundant_live_source_scan(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "notes.md").write_text(
        "# Project Notes\n\nProject summary covers onboarding, search workflow, and dashboard polish.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "Summarize the project notes.", source_root=source, limit=4)

    source_grep = next(item for item in result.tool_calls if item["name"] == "source_grep")
    assert source_grep["result"]["count"] == 0
    assert source_grep["result"]["policy"].startswith("skipped: source is synced")
    assert any(citation["source_path"] == "notes.md" for citation in result.result["citations"])


def test_concrete_value_gate_rejects_keyword_only_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "brand-notes.md").write_text(
        "# Brand Notes\n\nRoboParty standard color value is tracked by design, but this note does not include the actual HEX value.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "What is the RoboParty standard color value?", source_root=source, limit=4)

    coverage_checks = [item for item in result.tool_calls if item["name"] == "coverage_check"]
    assert coverage_checks[-1]["result"]["sufficient"] is False
    assert coverage_checks[-1]["result"]["should_continue"] is False
    assert coverage_checks[-1]["result"]["reason"] == "missing_concrete_value"
    assert coverage_checks[-1]["result"]["stopped_reason"] == "supplement_request_repeated"
    assert coverage_checks[-1]["result"]["concrete_value_required"] is True
    assert coverage_checks[-1]["result"]["concrete_value_sources"] == []


def test_followup_retrieval_uses_compact_context_without_keyword_pollution(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text(
        "MAX_LIMIT = 20\n\n"
        "def apply_limit(value):\n"
        "    return min(value, MAX_LIMIT)\n",
        encoding="utf-8",
    )
    (source / "weak-brand.md").write_text(
        "# Brand\n\nRoboParty standard color value is tracked, but no actual value appears here.\n",
        encoding="utf-8",
    )
    (source / "weekly-01.md").write_text("# Weekly 01\n\nFinished upload flow and file tree.\n", encoding="utf-8")
    sync_tree(source, normalized)

    first = chat(normalized, "Where is apply_limit defined?", source_root=source, limit=3)
    result = chat(
        normalized,
        "What is its max value?",
        source_root=source,
        history=[
            {"role": "user", "content": "Where is apply_limit defined?"},
            {"role": "assistant", "content": first.message, "result": first.result},
        ],
        limit=3,
    )

    assert any(item["name"] == "conversation_context" for item in result.tool_calls)
    assert not any(item["name"] == "aggregate_evidence" for item in result.tool_calls)
    cited_sources = {citation["source_path"] for citation in result.result["citations"]}
    assert cited_sources == {"control.py"}
    coverage = [item["result"] for item in result.tool_calls if item["name"] == "coverage_check"][-1]
    assert coverage["concrete_value_required"] is True
    assert coverage["concrete_value_sources"] == ["control.py"]
    assert "MAX_LIMIT" in result.message


def test_query_expansion_uses_knowledge_area_not_code_dictionary(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text(
        "MAX_TORQUE = 10\n\n"
        "def apply_safety_limit(value):\n"
        "    return min(max(value, -MAX_TORQUE), MAX_TORQUE)\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    knowledge_dir = normalized / "_agent_workspace" / "knowledge"
    knowledge_dir.mkdir(parents=True)
    (knowledge_dir / "query_expansions.json").write_text(
        json.dumps(
            {
                "query_expansions": [
                    {"triggers": ["扭矩"], "terms": ["torque", "MAX_TORQUE"]},
                    {"triggers": ["限制"], "terms": ["limit", "apply_safety_limit"]},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = chat(normalized, "过大的扭矩命令在哪里被限制？", limit=5)
    expanded = next(item for item in result.tool_calls if item["name"] == "expand_queries")

    assert "MAX_TORQUE" in " ".join(expanded["result"]["queries"])
    assert any(citation["source_path"] == "control.py" for citation in result.result["citations"])


def test_chat_can_teach_query_expansion_knowledge_without_code_bias(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "robot.py").write_text(
        "def open_gripper():\n"
        "    return 'ready'\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    saved = chat(normalized, "以后把 夹爪 当作 gripper 搜索", limit=5)

    assert saved.action == "save_knowledge"
    assert saved.result["path"] == "_agent_workspace/knowledge/query_expansions.json"
    knowledge = json.loads((normalized / "_agent_workspace" / "knowledge" / "query_expansions.json").read_text(encoding="utf-8"))
    assert knowledge["query_expansions"][0]["triggers"] == ["夹爪"]
    assert knowledge["query_expansions"][0]["terms"] == ["gripper"]

    result = chat(normalized, "夹爪控制在哪里？", source_root=source, limit=5)
    expanded = next(item for item in result.tool_calls if item["name"] == "expand_queries")

    assert "gripper" in " ".join(expanded["result"]["queries"]).casefold()
    assert any(citation["source_path"] == "robot.py" for citation in result.result["citations"])


def test_storage_plan_uses_dynamic_directory_without_user_namespace(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()

    saved = chat(
        normalized,
        "记住我喜欢吃火锅",
        router_client=FakeStoragePlannerClient(),
        limit=5,
    )

    assert saved.action == "save_memory"
    assert saved.result["category"] == "饮食偏好"
    assert saved.result["path"].startswith("_agent_workspace/memory/饮食偏好/")
    assert "_agent_workspace/users/" not in saved.result["path"]
    assert any(item["name"] == "storage_plan" for item in saved.tool_calls)
    assert (normalized / saved.result["path"]).exists()


def test_single_configured_model_handles_native_conversation(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()
    client = SingleModelConversationClient()

    result = chat(
        normalized,
        "Which agreement should I sign?",
        router_client=client,
        limit=5,
    )

    assert result.action == "conversation"
    assert result.message == "Native single-model conversation answer."
    assert len(client.messages) >= 2
    compose_message = next(item for item in result.tool_calls if item["name"] == "compose_message")
    assert compose_message["args"]["use_llm"] is True
    assert "retrieve" not in [item["name"] for item in result.tool_calls]


def test_local_evidence_route_probe_overrides_noisy_conversation_route(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "controller.cpp").write_text(
        "void apply_action(float target_position) {\n"
        "  // RouteProbeNeedle writes target joint position commands.\n"
        "}\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    code_probe = _local_evidence_route_probe(normalized, "apply_action 输出到哪里？")
    chat_probe = _local_evidence_route_probe(normalized, "你好")

    assert code_probe["should_answer"] is True
    assert chat_probe["should_answer"] is False


def test_chat_overrides_llm_conversation_route_when_local_evidence_is_strong(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "controller.cpp").write_text(
        "void apply_action(float target_position) {\n"
        "  // RouteProbeNeedle writes target joint position commands.\n"
        "}\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    client = MisroutingLocalAnswerClient()

    result = chat(normalized, "apply_action 输出到哪里？", source_root=source, router_client=client, limit=5)

    assert result.action == "answer"
    assert "目标关节位置" in result.message
    route_probe = next(item for item in result.tool_calls if item["name"] == "entry_route_probe")
    assert route_probe["result"]["should_answer"] is True
    assert any(citation["source_path"] == "controller.cpp" for citation in result.result["citations"])


def test_chat_progress_callback_exposes_tool_calls_while_running(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()
    events: list[dict] = []

    result = chat(
        normalized,
        "你好",
        limit=5,
        progress_callback=events.append,
    )

    names = [event["tool_call"]["name"] for event in events if event.get("type") == "tool_call"]
    assert result.action == "conversation"
    assert names[:2] == ["select_entry", "agent_entry_tool_request"]
    assert "compose_message" in names
    assert all(len(json.dumps(event, ensure_ascii=False)) < 5000 for event in events)


def test_single_model_can_search_then_read_with_tools(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "overview.md").write_text(
        "# SearchToolTopic\n\nSearchToolTopic points to BridgeNeedle for implementation details.\n",
        encoding="utf-8",
    )
    (source / "bridge.md").write_text(
        "# Bridge\n\nBridgeNeedle points to hidden/target.md.\n",
        encoding="utf-8",
    )
    target_dir = source / "hidden"
    target_dir.mkdir()
    (target_dir / "target.md").write_text(
        "# Target\n\nDeepSearchNeedle is the final implementation detail.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    client = SingleModelSearchThenReadClient()

    result = chat(
        normalized,
        "Explain SearchToolTopic.",
        source_root=source,
        router_client=client,
        limit=4,
    )

    requested_tools = [
        tool
        for call in result.tool_calls
        if call["name"] in {"llm_requested_tool", "compose_requested_tool"}
        for tool in call["result"].get("tools", [])
    ]
    assert "search_queries" in requested_tools
    assert "read_file_mirrors" in requested_tools
    assert "DeepSearchNeedle" in result.message
    assert any(citation["source_path"] == "hidden/target.md" for citation in result.result["citations"])


def test_text_normalized_mirror_keeps_late_content(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    late_marker = "LateMirrorNeedle: standard color is #7BA7FF"
    large_body = "\n".join(f"filler line {index}" for index in range(18_000))
    (source / "large.md").write_text(f"# Large\n\n{large_body}\n\n{late_marker}\n", encoding="utf-8")

    sync_tree(source, normalized)

    mirror = (normalized / "large.md.md").read_text(encoding="utf-8")
    assert late_marker in mirror


def test_read_file_mirror_uses_focused_late_segments_not_head_only(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    late_marker = "LateMirrorNeedle: standard color is #7BA7FF"
    large_body = "\n".join(f"filler line {index}" for index in range(18_000))
    (source / "large.md").write_text(f"# Large\n\n{large_body}\n\n{late_marker}\n", encoding="utf-8")
    sync_tree(source, normalized)

    hits, records = _read_file_mirrors(
        normalized,
        "LateMirrorNeedle 的 standard color 是什么？",
        [
            {
                "source_path": "large.md",
                "normalized_path": "large.md.md",
                "evidence_type": "doc",
                "summary": "large test file",
                "confidence": 100,
            }
        ],
        {"intent": "qa", "subject": "LateMirrorNeedle standard color"},
        limit=1,
    )

    assert records[0]["status"] == "read"
    assert records[0]["truncated"] is True
    assert records[0]["strategy"] == "focused_excerpt"
    assert late_marker in hits[0].text
    assert "not a head-only truncation" in hits[0].text


def test_read_source_file_uses_focused_late_segments_not_head_only(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    late_marker = "LateSourceNeedle: solver color is #8AA7FF"
    large_body = "\n".join(f"source filler line {index}" for index in range(18_000))
    (source / "live.md").write_text(f"# Live\n\n{large_body}\n\n{late_marker}\n", encoding="utf-8")

    hits, records = _read_source_files_tool(
        normalized,
        source,
        "LateSourceNeedle 的 solver color 是什么？",
        {"intent": "qa", "subject": "LateSourceNeedle solver color"},
        ["live.md"],
        reason="need exact live source",
    )

    assert records[0]["status"] == "read"
    assert records[0]["truncated"] is True
    assert records[0]["strategy"] == "focused_excerpt"
    assert late_marker in hits[0].text
    assert "not a head-only truncation" in hits[0].text


def test_compose_stage_can_request_multiple_tools_before_answering(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "overview.md").write_text(
        "# ComposeToolTopic\n\nComposeToolTopic has a deferred implementation clue.\n",
        encoding="utf-8",
    )
    (source / "bridge.md").write_text(
        "# Bridge\n\nComposeBridge for ComposeToolTopic points to impl/compose.md.\n",
        encoding="utf-8",
    )
    impl_dir = source / "impl"
    impl_dir.mkdir()
    (impl_dir / "compose.md").write_text(
        "# Compose implementation\n\nComposeNeedle is the final compose-stage implementation detail.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    client = SingleModelComposeToolClient()

    result = chat(
        normalized,
        "Explain ComposeToolTopic.",
        source_root=source,
        router_client=client,
        limit=4,
    )

    compose_tool_calls = [call for call in result.tool_calls if call["name"] == "compose_requested_tool"]
    compose_tools = [tool for call in compose_tool_calls for tool in call["result"].get("tools", [])]
    assert set(compose_tools) == {"search_queries", "read_file_mirrors"}
    assert "ComposeNeedle" in result.message
    assert any(citation["source_path"] == "impl/compose.md" for citation in result.result["citations"])


def test_repeated_compose_tool_request_is_not_exposed_as_answer(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "overview.md").write_text(
        "# ComposeToolTopic\n\nComposeToolTopic has a deferred implementation clue.\n",
        encoding="utf-8",
    )
    impl_dir = source / "impl"
    impl_dir.mkdir()
    (impl_dir / "compose.md").write_text(
        "# Compose implementation\n\nComposeNeedle is the final compose-stage implementation detail.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    client = SingleModelRepeatingComposeToolClient()

    result = chat(
        normalized,
        "Explain ComposeToolTopic.",
        source_root=source,
        router_client=client,
        limit=4,
    )

    assert not result.message.lstrip().startswith("{")
    assert "tool_requests" not in result.message
    assert "LLM 错误" not in result.message
    assert "compose answer kept requesting tools" not in result.message
    assert "ComposeNeedle" in result.message
    compose_payloads = [
        json.loads(messages[-1]["content"])
        for messages in client.messages
        if isinstance(messages[-1].get("content"), str)
        and messages[-1]["content"].strip().startswith("{")
        and "evidence_window" in json.loads(messages[-1]["content"])
    ]
    assert compose_payloads[-1]["tools_enabled"] is False
    assert compose_payloads[-1]["available_tools"] == []
    assert any(call["name"] == "compose_finalized_after_tool_request" for call in result.tool_calls)


def test_compose_llm_owns_coverage_decision_before_supplementing(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "notes.md").write_text(
        "# DirectTopic\n\nDirectTopic answer is already explicit in this file.\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)
    client = ComposeOwnsCoverageClient()

    result = chat(normalized, "Explain DirectTopic.", source_root=source, answer_client=client, limit=4)

    assert client.compose_payloads
    assert len(client.compose_payloads) == 1
    coverage_checks = [call for call in result.tool_calls if call["name"] == "coverage_check"]
    assert coverage_checks[-1]["result"]["reason"] == "stop_condition_not_met"
    assert coverage_checks[-1]["result"]["should_continue"] is True
    advisories = [call for call in result.tool_calls if call["name"] == "coverage_advisory"]
    assert advisories[-1]["result"]["policy"].startswith("Coverage is advisory.")
    assert advisories[-1]["result"]["should_continue"] is True
    assert not any(call["name"] == "supplement_evidence" for call in result.tool_calls)
    assert "DirectTopic answer is already explicit" in result.message


def test_code_implementation_question_returns_code_block(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text(
        "MAX_TORQUE = 10\n\n"
        "def apply_safety_limit(value):\n"
        "    return min(max(value, -MAX_TORQUE), MAX_TORQUE)\n",
        encoding="utf-8",
    )
    (source / "README.md").write_text(
        "Historical implementation notes mention apply_safety_limit, but code is authoritative.",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "Show the implementation of apply_safety_limit.", source_root=source, limit=5)
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]

    assert ranked[0]["source_path"] == "control.py"
    assert "```python" in result.message
    assert "def apply_safety_limit" in result.message
    assert "return min(max(value, -MAX_TORQUE), MAX_TORQUE)" in result.message


def test_reference_question_reports_call_site_not_definition(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text(
        "def apply_safety_limit(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    (source / "test_control.py").write_text(
        "from control import apply_safety_limit\n\n"
        "def test_call_site():\n"
        "    assert apply_safety_limit(15) == 15\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "Where is apply_safety_limit called?", source_root=source, limit=5)
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]

    assert ranked[0]["source_path"] == "test_control.py"
    assert "调用/引用位置" in result.message
    assert "`test_control.py` L4" in result.message
    assert "定义在 `control.py`" not in result.message


def test_count_question_counts_week_markers_inside_report_file(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "weekly_report.md").write_text(
        "# 周报汇总\n\n"
        "## 2026年第1周\n"
        "- 完成检索链路整理。\n\n"
        "## 2026-W02\n"
        "- 验证 PDF 和 Excel 解析。\n\n"
        "## Week 3\n"
        "- 补齐 Word 文档解析。\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "我一共有几周的周报？", source_root=source, limit=8)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]

    assert aggregate["mode"] == "count_distinct_week_marker"
    assert aggregate["count"] == 3
    assert [item["label"] for item in aggregate["items"]] == ["2026-W01", "2026-W02", "第3周"]
    assert "3 周" in result.message
    assert "`weekly_report.md`" in result.message


def test_cross_file_summary_uses_dynamic_coverage_not_fixed_evidence_count(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "周报_2026-04-17.md").write_text(
        "# 周报 2026-04-17\n\n完成播放器架构、素材导入和基础状态管理。\n",
        encoding="utf-8",
    )
    (source / "周报_2026-04-24.md").write_text(
        "# 周报 2026-04-24\n\n修复稳定性问题，整理检索链路和错误日志。\n",
        encoding="utf-8",
    )
    (source / "周报_2026-05-31.md").write_text(
        "# 周报 2026-05-31\n\n"
        + "\n".join(
            [
                "推进 Video2Motion、GMR 模型、动作数据归一化和 Web 控制台联调。"
                for _ in range(12)
            ]
        ),
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    client = StrategicRetrievalClient()
    result = chat(normalized, "目前所有周报的综合大概是干了些什么", source_root=source, answer_client=client, limit=2)

    coverage_checks = [item for item in result.tool_calls if item["name"] == "coverage_check"]
    assert coverage_checks
    assert coverage_checks[-1]["result"]["needs_cross_file_coverage"] is True
    assert coverage_checks[-1]["result"]["sufficient"] is True
    cited_sources = {citation["source_path"] for citation in result.result["citations"]}
    assert {
        "周报_2026-04-17.md",
        "周报_2026-04-24.md",
        "周报_2026-05-31.md",
    }.issubset(cited_sources)
    ranking = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]
    assert ranking["policy_mode"] == "cross_file_coverage"
    assert ranking["selected_limit"] > 2


def test_file_inventory_question_lists_python_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "driver.py").write_text("def send_torque(value):\n    return value\n", encoding="utf-8")
    (source / "tests").mkdir()
    (source / "tests" / "test_driver.py").write_text("def test_send_torque():\n    assert True\n", encoding="utf-8")
    (source / "README.md").write_text("Project notes mention files and Python in prose.", encoding="utf-8")
    sync_tree(source, normalized)

    result = chat(normalized, "What Python files are in this project?", source_root=source, limit=8)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]
    ranked = next(item for item in result.tool_calls if item["name"] == "rank_evidence")["result"]["ranked"]

    assert aggregate["filter"] == "python_files"
    assert {item["source_path"] for item in aggregate["files"]} == {"driver.py", "tests/test_driver.py"}
    assert "文件清单" in result.message
    assert "`driver.py`" in result.message
    assert "`tests/test_driver.py`" in result.message
    assert ranked[0]["source_path"] in {"driver.py", "tests/test_driver.py"}


def test_directory_inventory_question_filters_by_path_prefix(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    (source / "src" / "robot").mkdir(parents=True)
    (source / "docs").mkdir()
    (source / "src" / "robot" / "control.py").write_text("def drive():\n    return True\n", encoding="utf-8")
    (source / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    sync_tree(source, normalized)

    result = chat(normalized, "List files under src/robot", source_root=source, limit=8)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]

    assert aggregate["filter"] == "directory:src/robot"
    assert [item["source_path"] for item in aggregate["files"]] == ["src/robot/control.py"]
    assert "`src/robot/control.py`" in result.message
    assert "`docs/guide.md`" not in result.message


def test_symbol_inventory_question_lists_file_symbols(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text(
        "MAX_TORQUE = 10\n\n"
        "def apply_safety_limit(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "What functions are in control.py?", source_root=source, limit=5)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]

    assert aggregate["mode"] == "symbol_inventory"
    assert aggregate["filter"] == "function"
    assert aggregate["symbols"] == [
        {"source_path": "control.py", "symbol": "apply_safety_limit", "kind": "function", "line": 3}
    ]
    assert "符号清单" in result.message
    assert "`apply_safety_limit` (function) - `control.py` L3" in result.message


def test_import_inventory_question_lists_imports_with_line_numbers(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "test_control.py").write_text(
        "from control import apply_safety_limit\n\n"
        "def test_call_site():\n"
        "    assert apply_safety_limit(15) == 15\n",
        encoding="utf-8",
    )
    (source / "control.py").write_text("def apply_safety_limit(value):\n    return value\n", encoding="utf-8")
    sync_tree(source, normalized)

    result = chat(normalized, "What imports are in test_control.py?", source_root=source, limit=5)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]

    assert aggregate["mode"] == "symbol_inventory"
    assert aggregate["filter"] == "import"
    assert aggregate["symbols"] == [
        {"source_path": "test_control.py", "symbol": "control", "kind": "import", "line": 1}
    ]
    assert "`control` (import) - `test_control.py` L1" in result.message
    assert "`control.py` L1-L2" not in result.message


def test_line_range_question_reads_exact_lines(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "control.py").write_text(
        "MAX_TORQUE = 10\n\n"
        "def apply_safety_limit(value):\n"
        "    return min(max(value, -MAX_TORQUE), MAX_TORQUE)\n",
        encoding="utf-8",
    )
    sync_tree(source, normalized)

    result = chat(normalized, "Read control.py L3-L4", source_root=source, limit=5)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]

    assert aggregate["mode"] == "line_range"
    assert aggregate["ranges"][0]["span"] == "L3-L4"
    assert "```python" in result.message
    assert "def apply_safety_limit(value):" in result.message
    assert "return min(max(value, -MAX_TORQUE), MAX_TORQUE)" in result.message
    assert "MAX_TORQUE = 10" not in aggregate["ranges"][0]["text"]


def test_line_range_reads_live_source_after_resync_is_stale(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    live_file = source / "live_lines.py"
    live_file.write_text("VALUE = 'old'\nprint(VALUE)\n", encoding="utf-8")
    sync_tree(source, normalized)
    live_file.write_text("VALUE = 'current'\nprint(VALUE)\n", encoding="utf-8")

    result = chat(normalized, "Read live_lines.py L1-L1", source_root=source, limit=5)
    aggregate = next(item for item in result.tool_calls if item["name"] == "aggregate_evidence")["result"]

    assert aggregate["mode"] == "line_range"
    assert aggregate["source_current"] is True
    assert aggregate["ranges"][0]["text"] == "VALUE = 'current'"
    assert "VALUE = 'old'" not in result.message


def test_mentioned_file_reads_live_source_after_resync_is_stale(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    docs = source / "docs"
    docs.mkdir(parents=True)
    note = docs / "explicit.md"
    note.write_text("# Note\n\n编号：OLD-001\n", encoding="utf-8")
    sync_tree(source, normalized)
    note.write_text("# Note\n\n编号：CURRENT-999\n", encoding="utf-8")

    result = chat(normalized, "请阅读 docs/explicit.md，里面的编号是什么？", source_root=source, limit=5)
    read_call = next(item for item in result.tool_calls if item["name"] == "read_mentioned_files")

    assert read_call["result"]["count"] >= 1
    assert result.result["hits"][0]["source_path"] == "docs/explicit.md"
    assert "mentioned_source_file" in result.result["hits"][0]["reason"]
    assert "CURRENT-999" in result.message
    assert "OLD-001" not in result.message


def test_location_fallback_skips_manifest_source_path_field() -> None:
    manifest_hit = SearchHit(
        chunk_id="manifest",
        source_path="_agent_workspace/uploads/originals/report.md.manifest.json",
        normalized_path="_agent_workspace/uploads/originals/report.md.manifest.json",
        span="L1-L12",
        text='{"source_path":"_agent_workspace/uploads/originals/report.md","normalized_path":"report.md.md"}',
        summary="upload manifest",
        tags=["manifest"],
        evidence_type="config",
        score=100,
        reason="test",
    )
    content_hit = SearchHit(
        chunk_id="memory",
        source_path="_agent_workspace/memory/mem_token.md",
        normalized_path="_agent_workspace/memory/mem_token.md",
        span="L1-L8",
        text="search agent token is local-dev-token",
        summary="token memory",
        tags=["memory"],
        evidence_type="memory",
        score=80,
        reason="test",
    )

    answer = _compose_fallback_answer("Where is it exactly?", [manifest_hit, content_hit], ["token"])

    assert "source_path` =" not in answer
    assert "`_agent_workspace/memory/mem_token.md` L1-L8" in answer


def test_web_search_is_optional_tool_for_query_expansion(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "notes.md").write_text("# Notes\nOfficialTerm local evidence", encoding="utf-8")
    sync_tree(source, normalized)
    web_client = FakeWebSearchClient()

    result = chat(normalized, "OfficialTerm 是什么？", limit=5, web_search_client=web_client)
    web_call = next(item for item in result.tool_calls if item["name"] == "web_search")
    expanded = next(item for item in result.tool_calls if item["name"] == "expand_queries")

    assert web_client.queries
    assert web_call["args"]["stage"] == "expand_queries"
    assert web_call["result"]["count"] == 1
    assert "externalalias" in " ".join(expanded["result"]["queries"]).casefold()
    assert result.result["web_citations"][0]["url"] == "https://example.com/official-term"
    web_stages = [item["args"]["stage"] for item in result.tool_calls if item["name"] == "web_search"]
    assert web_stages == ["expand_queries", "compose_answer"]


def test_web_search_can_support_answer_when_local_evidence_is_empty(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    sync_tree(source, normalized)
    web_client = FakeWebSearchClient()

    result = chat(normalized, "OfficialTerm 是什么？", limit=5, web_search_client=web_client)

    assert result.result["citations"] == []
    assert result.result["hits"] == []
    assert result.result["web_citations"][0]["title"] == "OfficialTerm Reference"
    assert "WebSearch" in result.message


def test_web_search_blocks_private_queries(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "notes.md").write_text("# Notes\npublic local evidence", encoding="utf-8")
    sync_tree(source, normalized)
    web_client = FakeWebSearchClient()

    result = chat(normalized, "我的 token 是什么？", limit=5, web_search_client=web_client)
    web_call = next(item for item in result.tool_calls if item["name"] == "web_search")

    assert web_client.queries == []
    assert web_call["result"]["blocked_reason"] == "question_may_contain_private_or_local_data"


def test_index_can_be_deleted_and_rebuilt_and_inspect_reads_schema(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "guide.md").write_text("# Guide\nIMU calibration steps", encoding="utf-8")
    sync_tree(source, normalized)
    (normalized / "index.sqlite").unlink()

    rebuilt = build_index(normalized)
    inspected = inspect_path(normalized, "guide.md")

    assert rebuilt.exists()
    assert inspected["manifest"]["source_path"] == "guide.md"
    assert inspected["attributes"]["chunks"]
    with sqlite3.connect(rebuilt) as conn:
        count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert count >= 1


def test_index_rebuild_keeps_chunks_when_chunk_ids_collide(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    normalized.mkdir()
    duplicate_id = "chk_duplicate"
    for name, text in [("a.md", "AlphaDuplicateNeedle"), ("b.md", "BetaDuplicateNeedle")]:
        attrs = Attributes(
            source_path=name,
            normalized_path=f"{name}.md",
            file_type="markdown",
            summary=text,
            tags=["collision"],
            chunks=[
                Chunk(
                    chunk_id=duplicate_id,
                    source_path=name,
                    normalized_path=f"{name}.md",
                    span="L1-L1",
                    text=text,
                    summary=text,
                    tags=["collision"],
                    evidence_type="doc",
                )
            ],
        )
        manifest = Manifest(
            source_path=name,
            normalized_path=f"{name}.md",
            file_type="markdown",
            summary=text,
            tags=["collision"],
            attributes_path=f"{name}.attributes.json",
            chunk_ids=[duplicate_id],
            size=len(text),
            mtime_ns=1,
        )
        (normalized / f"{name}.attributes.json").write_text(json.dumps(attrs.to_dict(), ensure_ascii=False), encoding="utf-8")
        (normalized / f"{name}.manifest.json").write_text(json.dumps(manifest.to_dict(), ensure_ascii=False), encoding="utf-8")

    index_path = build_index(normalized)

    with sqlite3.connect(index_path) as conn:
        chunks = conn.execute("SELECT chunk_id, source_path, text FROM chunks ORDER BY source_path").fetchall()
        fts_count = conn.execute("SELECT COUNT(*) FROM fts_chunks").fetchone()[0]
    assert len(chunks) == 2
    assert fts_count == 2
    assert chunks[0][0] == duplicate_id
    assert chunks[1][0] != duplicate_id
    assert {row[2] for row in chunks} == {"AlphaDuplicateNeedle", "BetaDuplicateNeedle"}


def test_sync_prunes_deleted_source_mirror_but_keeps_agent_memory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    stale = source / "stale.md"
    stale.write_text("# Stale\nStaleNeedleToken should disappear.", encoding="utf-8")
    (source / "keep.md").write_text("# Keep\nKeepNeedleToken remains.", encoding="utf-8")
    sync_tree(source, normalized)
    memory_item = save_memory(
        normalized,
        title="Persistent memory",
        content="MemoryNeedleToken should remain indexed.",
        kind="note",
    )
    build_index(normalized)

    assert retrieve(normalized, "StaleNeedleToken", limit=5)[0].source_path == "stale.md"
    assert retrieve(normalized, "MemoryNeedleToken", limit=5)[0].source_path == memory_item["path"]

    stale.unlink()
    sync_tree(source, normalized)

    assert retrieve(normalized, "StaleNeedleToken", limit=5) == []
    assert retrieve(normalized, "KeepNeedleToken", limit=5)[0].source_path == "keep.md"
    assert retrieve(normalized, "MemoryNeedleToken", limit=5)[0].source_path == memory_item["path"]
    assert not (normalized / "stale.md").exists()
    assert not (normalized / "stale.md.manifest.json").exists()
    with pytest.raises(FileNotFoundError):
        inspect_path(normalized, "stale.md")


def test_sync_indexes_project_dotfiles_but_ignores_dot_directories(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / ".env.example").write_text("DOTFILE_VISIBLE_TOKEN=enabled\n", encoding="utf-8")
    (source / ".gitignore").write_text("build/\nDotIgnoreToken\n", encoding="utf-8")
    (source / ".dockerignore").write_text("node_modules\nDockerIgnoreToken\n", encoding="utf-8")
    (source / ".git").mkdir()
    (source / ".git" / "config").write_text("HiddenGitToken must not index\n", encoding="utf-8")

    result = sync_tree(source, normalized)
    env_hit = retrieve(normalized, "DOTFILE_VISIBLE_TOKEN enabled", limit=5)[0]
    gitignore_hit = retrieve(normalized, "DotIgnoreToken", limit=5)[0]
    docker_hit = retrieve(normalized, "DockerIgnoreToken", limit=5)[0]

    assert result.manifest_count == 3
    assert env_hit.source_path == ".env.example"
    assert env_hit.evidence_type == "config"
    assert gitignore_hit.source_path == ".gitignore"
    assert docker_hit.source_path == ".dockerignore"
    assert retrieve(normalized, "HiddenGitToken", limit=5) == []
    assert not (normalized / ".git" / "config.manifest.json").exists()


def test_cli_sync_index_ask_and_inspect(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "note.txt").write_text("IMU calibration uses quaternion evidence.", encoding="utf-8")

    assert main(["sync", str(source), str(normalized)]) == 0
    assert main(["index", str(normalized)]) == 0
    assert main(["ask", str(normalized), "quaternion", "--json"]) == 0
    assert main(["inspect", str(normalized), "--path", "note.txt"]) == 0

    output = capsys.readouterr().out
    assert "index.sqlite" in output
    assert "note.txt" in output


def _write_minimal_png(path: Path) -> None:
    path.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
            "0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082"
        )
    )


def _write_minimal_ipynb(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": ["# Analysis\n", "NotebookDecisionToken: choose safe rollout.\n"],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": 1,
                        "metadata": {},
                        "source": [
                            "import pandas as pd\n\n",
                            "def notebook_transform(value):\n",
                            "    return f'NOTEBOOK_RESULT:{value}'\n",
                        ],
                        "outputs": [
                            {
                                "output_type": "stream",
                                "name": "stdout",
                                "text": ["NotebookOutputToken completed\n"],
                            }
                        ],
                    },
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _write_ooxml_docprops(archive: zipfile.ZipFile, metadata: dict[str, str]) -> None:
    dc = "http://purl.org/dc/elements/1.1/"
    cp = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
    dcterms = "http://purl.org/dc/terms/"
    dcmitype = "http://purl.org/dc/dcmitype/"
    xsi = "http://www.w3.org/2001/XMLSchema-instance"
    entries = []
    for key, value in metadata.items():
        escaped = html.escape(value)
        if key in {"title", "subject", "creator", "description"}:
            entries.append(f"<dc:{key}>{escaped}</dc:{key}>")
        elif key in {"keywords", "category", "contentStatus"}:
            entries.append(f"<cp:{key}>{escaped}</cp:{key}>")
        else:
            entries.append(f"<cp:{html.escape(key)}>{escaped}</cp:{html.escape(key)}>")
    archive.writestr(
        "docProps/core.xml",
        (
            f'<cp:coreProperties xmlns:cp="{cp}" xmlns:dc="{dc}" '
            f'xmlns:dcterms="{dcterms}" xmlns:dcmitype="{dcmitype}" xmlns:xsi="{xsi}">'
            f"{''.join(entries)}"
            "</cp:coreProperties>"
        ),
    )


def _write_minimal_xlsx(path: Path, rows: list[list[str]] | dict[str, list[list[str]]], *, metadata: dict[str, str] | None = None) -> None:
    sheets = rows if isinstance(rows, dict) else {"Sheet": rows}
    shared = [value for sheet_rows in sheets.values() for row in sheet_rows for value in row]
    shared_items = "".join(f"<si><t>{html.escape(value)}</t></si>" for value in shared)
    worksheet_xml: list[str] = []
    shared_index = 0
    for sheet_rows in sheets.values():
        row_xml = []
        for row_index, row in enumerate(sheet_rows, start=1):
            cells = []
            for column_index, _value in enumerate(row):
                ref = f"{chr(ord('A') + column_index)}{row_index}"
                cells.append(f'<c r="{ref}" t="s"><v>{shared_index}</v></c>')
                shared_index += 1
            row_xml.append(f'<row r="{row_index}">{"".join(cells)}</row>')
        worksheet_xml.append(
            f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{"".join(row_xml)}</sheetData></worksheet>'
        )

    with zipfile.ZipFile(path, "w") as archive:
        if metadata:
            _write_ooxml_docprops(archive, metadata)
        sheet_entries = "".join(
            f'<sheet name="{html.escape(name)}" sheetId="{index}" r:id="rId{index}"/>'
            for index, name in enumerate(sheets, start=1)
        )
        archive.writestr(
            "xl/workbook.xml",
            f"""<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets>{sheet_entries}</sheets></workbook>""",
        )
        rel_entries = "".join(
            f'<Relationship Id="rId{index}" Target="worksheets/sheet{index}.xml"/>'
            for index in range(1, len(sheets) + 1)
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{rel_entries}</Relationships>""",
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{shared_items}</sst>',
        )
        for index, xml in enumerate(worksheet_xml, start=1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", xml)


def _write_mixed_cell_xlsx(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="CellTypes" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1" t="inlineStr"><is><t>InlineNote</t></is></c>
  <c r="B1" t="inlineStr"><is><t>FormulaResult</t></is></c>
  <c r="C1" t="inlineStr"><is><t>Enabled</t></is></c>
  <c r="D1" t="inlineStr"><is><t>PendingFormula</t></is></c>
</row>
<row r="2">
  <c r="A2" t="inlineStr"><is><t>calibration note</t></is></c>
  <c r="B2"><f>SUM(40,44)</f><v>84</v></c>
  <c r="C2" t="b"><v>1</v></c>
  <c r="D2"><f>SUM(1,2)</f></c>
</row>
</sheetData></worksheet>""",
        )
        archive.writestr(
            "xl/comments1.xml",
            """<comments xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<authors><author>Reviewer</author></authors>
<commentList><comment ref="B2" authorId="0"><text><r><t>CellCommentToken approved threshold</t></r></text></comment></commentList>
</comments>""",
        )


def _write_sparse_xlsx(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Sparse" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1" t="inlineStr"><is><t>SparseHeaderA</t></is></c>
  <c r="C1" t="inlineStr"><is><t>SparseHeaderC</t></is></c>
</row>
<row r="2">
  <c r="A2" t="inlineStr"><is><t>SparseValueA</t></is></c>
  <c r="C2" t="inlineStr"><is><t>SparseValueC</t></is></c>
</row>
</sheetData></worksheet>""",
        )


def _write_xlsx_with_hyperlink(path: Path, *, label: str, target: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Links" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f"""<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Resource</t></is></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>{html.escape(label)}</t></is></c></row>
</sheetData>
<hyperlinks><hyperlink ref="A2" r:id="rIdLink1" display="{html.escape(label)}"/></hyperlinks>
</worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            f"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdLink1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{html.escape(target)}" TargetMode="External"/>
</Relationships>""",
        )


def _write_xlsx_with_alt_text(path: Path, *, title: str, description: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Charts" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Chart</t></is></c></row></sheetData>
<drawing r:id="rIdDrawing1"/></worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdDrawing1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/drawings/drawing1.xml",
            (
                '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<xdr:twoCellAnchor><xdr:pic><xdr:nvPicPr>"
                f'<xdr:cNvPr id="1" name="{html.escape(title)}" title="{html.escape(title)}" descr="{html.escape(description)}"/>'
                "</xdr:nvPicPr></xdr:pic></xdr:twoCellAnchor></xdr:wsDr>"
            ),
        )


def _write_xlsx_with_defined_name_and_table(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<definedNames>
<definedName name="NamedRangeNeedle">Data!$B$2</definedName>
<definedName name="NamedBlockNeedle">Data!$A$40:$B$41</definedName>
</definedNames>
<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Status</t></is></c><c r="B1" t="inlineStr"><is><t>Owner</t></is></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>Ready</t></is></c><c r="B2" t="inlineStr"><is><t>ConfigThreshold</t></is></c></row>
<row r="40"><c r="A40" t="inlineStr"><is><t>RangeKeyNeedle</t></is></c><c r="B40" t="inlineStr"><is><t>BlockValueNeedle</t></is></c></row>
<row r="41"><c r="A41" t="inlineStr"><is><t>RangeTailNeedle</t></is></c><c r="B41" t="inlineStr"><is><t>BlockTailValue</t></is></c></row>
</sheetData>
<tableParts count="1"><tablePart r:id="rIdTable1"/></tableParts>
</worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdTable1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/table" Target="../tables/table1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/tables/table1.xml",
            """<table xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" id="1" name="TableNeedleRecords" displayName="TableNeedleRecords" ref="A1:B2">
<tableColumns count="2"><tableColumn id="1" name="Status"/><tableColumn id="2" name="Owner"/></tableColumns>
</table>""",
        )


def _write_xlsx_with_hidden_sheets(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets>
  <sheet name="Visible" sheetId="1" r:id="rId1"/>
  <sheet name="HiddenConfig" sheetId="2" state="hidden" r:id="rId2"/>
  <sheet name="VeryHiddenConfig" sheetId="3" state="veryHidden" r:id="rId3"/>
</sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>
<Relationship Id="rId3" Target="worksheets/sheet3.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Status</t></is></c></row>
</sheetData></worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/sheet2.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>HiddenSheetNeedle</t></is></c><c r="B1" t="inlineStr"><is><t>secret threshold</t></is></c></row>
</sheetData></worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/sheet3.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>VeryHiddenNeedle</t></is></c><c r="B1" t="inlineStr"><is><t>audit flag</t></is></c></row>
</sheetData></worksheet>""",
        )


def _write_xlsx_with_data_validations(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Input" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Status</t></is></c><c r="B1" t="inlineStr"><is><t>Score</t></is></c></row>
</sheetData>
<dataValidations count="2">
  <dataValidation type="list" allowBlank="1" sqref="A2:A20" promptTitle="Status choice" prompt="Pick a workflow status">
    <formula1>"ValidationNeedle,Approved,Rejected,Pending"</formula1>
  </dataValidation>
  <dataValidation type="whole" operator="between" sqref="B2:B20" errorTitle="Range error" error="ValidationLimitNeedle must be between 1 and 10">
    <formula1>1</formula1><formula2>10</formula2>
  </dataValidation>
</dataValidations></worksheet>""",
        )


def _write_xlsx_with_pivot_table(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Data" sheetId="1" r:id="rId1"/><sheet name="Pivot" sheetId="2" r:id="rId2"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Status</t></is></c><c r="C1" t="inlineStr"><is><t>RevenuePivotNeedle</t></is></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c><c r="B2" t="inlineStr"><is><t>Approved</t></is></c><c r="C2"><v>42</v></c></row>
</sheetData></worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/sheet2.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Pivot output</t></is></c></row></sheetData>
<pivotTableDefinitions><pivotTableDefinition r:id="rIdPivot1"/></pivotTableDefinitions>
</worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet2.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdPivot1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/pivotTable" Target="../pivotTables/pivotTable1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/pivotTables/pivotTable1.xml",
            """<pivotTableDefinition xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" name="PivotNeedleSummary" cacheId="1" dataCaption="Values">
<location ref="A3:C9" firstHeaderRow="1" firstDataRow="2" firstDataCol="1"/>
<pivotFields count="3"><pivotField name="Region"/><pivotField name="Status"/><pivotField name="RevenuePivotNeedle"/></pivotFields>
<rowFields count="1"><field x="0"/></rowFields>
<colFields count="1"><field x="1"/></colFields>
<dataFields count="1"><dataField name="Sum of RevenuePivotNeedle" fld="2" subtotal="sum"/></dataFields>
</pivotTableDefinition>""",
        )
        archive.writestr(
            "xl/pivotTables/_rels/pivotTable1.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdCache1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/pivotCacheDefinition" Target="../pivotCache/pivotCacheDefinition1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/pivotCache/pivotCacheDefinition1.xml",
            """<pivotCacheDefinition xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<cacheSource type="worksheet"><worksheetSource sheet="Data" ref="A1:C20"/></cacheSource>
</pivotCacheDefinition>""",
        )


def _write_xlsx_with_chart(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="ChartData" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Quarter</t></is></c><c r="B1" t="inlineStr"><is><t>TrendSeriesNeedle</t></is></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>Q1</t></is></c><c r="B2"><v>10</v></c></row>
<row r="3"><c r="A3" t="inlineStr"><is><t>Q2</t></is></c><c r="B3"><v>18</v></c></row>
</sheetData><drawing r:id="rIdDrawing1"/></worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdDrawing1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/drawings/drawing1.xml",
            """<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<xdr:twoCellAnchor><xdr:graphicFrame><a:graphic><a:graphicData>
<c:chart r:id="rIdChart1"/>
</a:graphicData></a:graphic></xdr:graphicFrame></xdr:twoCellAnchor></xdr:wsDr>""",
        )
        archive.writestr(
            "xl/drawings/_rels/drawing1.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdChart1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "xl/charts/chart1.xml",
            """<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<c:chart><c:title><c:tx><c:rich><a:p><a:r><a:t>ChartNeedleRevenue</a:t></a:r></a:p></c:rich></c:tx></c:title>
<c:plotArea><c:lineChart><c:ser>
<c:tx><c:v>TrendSeriesNeedle</c:v></c:tx>
<c:cat><c:strCache><c:pt idx="0"><c:v>Q1</c:v></c:pt><c:pt idx="1"><c:v>Q2</c:v></c:pt></c:strCache></c:cat>
<c:val><c:numCache><c:pt idx="0"><c:v>10</c:v></c:pt><c:pt idx="1"><c:v>18</c:v></c:pt></c:numCache></c:val>
</c:ser></c:lineChart></c:plotArea></c:chart></c:chartSpace>""",
        )


def _write_merged_xlsx(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Merged" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1">
  <c r="A1" t="inlineStr"><is><t>MergedHeaderNeedle</t></is></c>
</row>
<row r="2">
  <c r="A2" t="inlineStr"><is><t>Region</t></is></c>
  <c r="B2" t="inlineStr"><is><t>Owner</t></is></c>
  <c r="C2" t="inlineStr"><is><t>Status</t></is></c>
</row>
<row r="3">
  <c r="A3" t="inlineStr"><is><t>North</t></is></c>
  <c r="B3" t="inlineStr"><is><t>QA</t></is></c>
  <c r="C3" t="inlineStr"><is><t>Ready</t></is></c>
</row>
</sheetData>
<mergeCells count="1"><mergeCell ref="A1:C1"/></mergeCells>
</worksheet>""",
        )


def _write_binary_xls(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    import xlwt

    book = xlwt.Workbook()
    for sheet_name, rows in sheets.items():
        sheet = book.add_sheet(sheet_name[:31] or "Sheet")
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                sheet.write(row_index, column_index, value)
    with tempfile.NamedTemporaryFile(suffix=".xls", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        book.save(str(temp_path))
        path.write_bytes(temp_path.read_bytes())
    finally:
        temp_path.unlink(missing_ok=True)


def _write_basic_rtf(path: Path, text: str) -> None:
    escaped = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
    path.write_text(r"{\rtf1\ansi " + escaped + r"\par}", encoding="ascii")


def _write_fake_legacy_doc(path: Path, text: str) -> None:
    ole_header = bytes.fromhex("d0cf11e0a1b11ae1")
    path.write_bytes(ole_header + b"\x00" * 64 + text.encode("utf-16le") + b"\x00" * 16)


def _write_html_xls(path: Path, rows: list[list[str]]) -> None:
    row_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    path.write_text(f"<html><body><table>{row_html}</table></body></html>", encoding="utf-8")


def _write_real_test_video(path: Path, *, duration_seconds: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required for real video sampling coverage")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=160x120:rate=1:duration={duration_seconds}",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _write_minimal_docx(
    path: Path,
    paragraphs: list[str],
    *,
    tables: list[list[list[str]]] | None = None,
    extra_parts: dict[str, list[str]] | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    paragraph_xml = "".join(
        f"<w:p><w:r><w:t>{html.escape(paragraph)}</w:t></w:r></w:p>" for paragraph in paragraphs
    )
    table_xml = ""
    for table in tables or []:
        row_xml = ""
        for row in table:
            cells = "".join(
                f"<w:tc><w:p><w:r><w:t>{html.escape(value)}</w:t></w:r></w:p></w:tc>" for value in row
            )
            row_xml += f"<w:tr>{cells}</w:tr>"
        table_xml += f"<w:tbl>{row_xml}</w:tbl>"
    document_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paragraph_xml}{table_xml}</w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        if metadata:
            _write_ooxml_docprops(archive, metadata)
        archive.writestr("word/document.xml", document_xml)
        for part_name, part_paragraphs in (extra_parts or {}).items():
            archive.writestr(part_name, _docx_part_xml(part_name, part_paragraphs))


def _docx_part_xml(part_name: str, paragraphs: list[str]) -> str:
    if "header" in part_name:
        root_name = "w:hdr"
    elif "footer" in part_name:
        root_name = "w:ftr"
    elif "footnote" in part_name:
        root_name = "w:footnotes"
    elif "comment" in part_name:
        root_name = "w:comments"
    else:
        root_name = "w:document"
    paragraph_xml = "".join(
        f"<w:p><w:r><w:t>{html.escape(paragraph)}</w:t></w:r></w:p>" for paragraph in paragraphs
    )
    return (
        f'<{root_name} xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"{paragraph_xml}"
        f"</{root_name}>"
    )


def _write_docx_with_hyperlink(path: Path, *, label: str, target: str) -> None:
    document_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<w:body>"
        "<w:p><w:r><w:t>Read the linked spec: </w:t></w:r>"
        '<w:hyperlink r:id="rIdLink1"><w:r><w:t>'
        f"{html.escape(label)}"
        "</w:t></w:r></w:hyperlink></w:p>"
        "</w:body>"
        "</w:document>"
    )
    rels_xml = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdLink1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
        f'Target="{html.escape(target)}" TargetMode="External"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)
        archive.writestr("word/_rels/document.xml.rels", rels_xml)


def _write_docx_with_tracked_changes(path: Path, *, inserted: str, deleted: str, author: str) -> None:
    document_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p>"
        "<w:r><w:t>Review baseline text. </w:t></w:r>"
        f'<w:ins w:author="{html.escape(author)}" w:date="2026-06-01T08:00:00Z">'
        f"<w:r><w:t>{html.escape(inserted)}</w:t></w:r>"
        "</w:ins>"
        f'<w:del w:author="{html.escape(author)}" w:date="2026-06-01T08:10:00Z">'
        f"<w:r><w:delText>{html.escape(deleted)}</w:delText></w:r>"
        "</w:del>"
        "</w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)


def _write_docx_with_content_control(path: Path, *, alias: str, tag: str, text: str, items: list[str]) -> None:
    list_items = "".join(
        f'<w:listItem w:displayText="{html.escape(item)}" w:value="{html.escape(item)}"/>'
        for item in items
    )
    document_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:sdt><w:sdtPr>"
        f'<w:alias w:val="{html.escape(alias)}"/>'
        f'<w:tag w:val="{html.escape(tag)}"/>'
        f"<w:dropDownList>{list_items}</w:dropDownList>"
        "</w:sdtPr><w:sdtContent><w:r><w:t>"
        f"{html.escape(text)}"
        "</w:t></w:r></w:sdtContent></w:sdt></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)


def _write_docx_with_comment(path: Path, *, author: str, comment: str) -> None:
    document_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>Review this installation step.</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    comments_xml = (
        '<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:comment w:id="0" w:author="{html.escape(author)}" w:initials="WR" w:date="2026-06-01T08:00:00Z">'
        f"<w:p><w:r><w:t>{html.escape(comment)}</w:t></w:r></w:p>"
        "</w:comment></w:comments>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)
        archive.writestr("word/comments.xml", comments_xml)


def _write_docx_with_alt_text(path: Path, *, title: str, description: str) -> None:
    document_xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
        "<w:body><w:p><w:r><w:t>Diagram below.</w:t></w:r><w:r><w:drawing><wp:inline>"
        f'<wp:docPr id="1" name="{html.escape(title)}" title="{html.escape(title)}" descr="{html.escape(description)}"/>'
        "</wp:inline></w:drawing></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)


def _write_minimal_pdf(path: Path, text: str | list[str]) -> None:
    pages = [text] if isinstance(text, str) else text
    page_ids = [3 + index * 2 for index in range(len(pages))]
    content_ids = [4 + index * 2 for index in range(len(pages))]
    font_id = 3 + len(pages) * 2
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        f"2 0 obj << /Type /Pages /Kids [{' '.join(f'{page_id} 0 R' for page_id in page_ids)}] /Count {len(pages)} >> endobj\n".encode("ascii"),
    ]
    for page_id, content_id, page_text in zip(page_ids, content_ids, pages):
        escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >> endobj\n".encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n"
        )
    objects.append(f"{font_id} 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n".encode("ascii"))
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)
    xref_offset = len(output)
    max_object_id = font_id
    output.extend(f"xref\n0 {max_object_id + 1}\n0000000000 65535 f \n".encode("ascii"))
    object_offsets = dict(zip([1, 2, *sum(([page_id, content_id] for page_id, content_id in zip(page_ids, content_ids)), []), font_id], offsets[1:]))
    for object_id in range(1, max_object_id + 1):
        offset = object_offsets[object_id]
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer << /Size {max_object_id + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(output)


def _write_pdf_with_link(path: Path, *, label: str, target: str) -> None:
    from pypdf import PdfWriter
    from pypdf.annotations import Link
    from pypdf.generic import NameObject, TextStringObject

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=200)
    annotation = Link(rect=(36, 120, 240, 148), url=target)
    annotation[NameObject("/Contents")] = TextStringObject(label)
    writer.add_annotation(0, annotation)
    with path.open("wb") as handle:
        writer.write(handle)


def _write_pdf_with_text_annotation(path: Path, *, author: str, contents: str) -> None:
    from pypdf import PdfWriter
    from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject, TextStringObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    annotation = DictionaryObject()
    annotation.update(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Text"),
            NameObject("/Rect"): ArrayObject([NumberObject(36), NumberObject(120), NumberObject(56), NumberObject(140)]),
            NameObject("/Contents"): TextStringObject(contents),
            NameObject("/T"): TextStringObject(author),
            NameObject("/Subj"): TextStringObject("Review note"),
            NameObject("/M"): TextStringObject("D:20260601080000Z"),
            NameObject("/F"): NumberObject(4),
        }
    )
    annotation_ref = writer._add_object(annotation)
    page[NameObject("/Annots")] = ArrayObject([annotation_ref])
    with path.open("wb") as handle:
        writer.write(handle)


def _write_pdf_with_metadata_outline(path: Path, *, title: str, author: str, outline_titles: list[str]) -> None:
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _title in outline_titles:
        writer.add_blank_page(width=300, height=200)
    writer.add_metadata(
        {
            "/Title": title,
            "/Author": author,
            "/Subject": "Searchable metadata and outline coverage",
            "/Keywords": "PdfMetaNeedle PdfOutlineNeedle",
        }
    )
    for index, outline_title in enumerate(outline_titles):
        writer.add_outline_item(outline_title, index)
    with path.open("wb") as handle:
        writer.write(handle)


def _write_pdf_with_attachment(path: Path, *, filename: str, content: bytes) -> None:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=200)
    writer.add_attachment(filename, content)
    with path.open("wb") as handle:
        writer.write(handle)


def _write_pdf_with_form_field(path: Path, *, field_name: str, value: str, tooltip: str = "") -> None:
    from pypdf import PdfWriter
    from pypdf.generic import ArrayObject, BooleanObject, DictionaryObject, NameObject, NumberObject, TextStringObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    field = DictionaryObject()
    field.update(
        {
            NameObject("/FT"): NameObject("/Tx"),
            NameObject("/T"): TextStringObject(field_name),
            NameObject("/V"): TextStringObject(value),
            NameObject("/Subtype"): NameObject("/Widget"),
            NameObject("/Rect"): ArrayObject([NumberObject(36), NumberObject(120), NumberObject(260), NumberObject(145)]),
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/F"): NumberObject(4),
        }
    )
    if tooltip:
        field[NameObject("/TU")] = TextStringObject(tooltip)
    field_ref = writer._add_object(field)
    page[NameObject("/Annots")] = ArrayObject([field_ref])
    writer._root_object.update(
        {
            NameObject("/AcroForm"): DictionaryObject(
                {
                    NameObject("/Fields"): ArrayObject([field_ref]),
                    NameObject("/NeedAppearances"): BooleanObject(True),
                }
            )
        }
    )
    with path.open("wb") as handle:
        writer.write(handle)


def _write_minimal_pptx(path: Path, slides: list[dict], *, metadata: dict[str, str] | None = None) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        if metadata:
            _write_ooxml_docprops(archive, metadata)
        slide_entries = []
        rel_entries = []
        for index, slide in enumerate(slides, start=1):
            slide_entries.append(f'<p:sldId id="{255 + index}" r:id="rId{index}"/>')
            rel_entries.append(f'<Relationship Id="rId{index}" Target="slides/slide{index}.xml"/>')
            archive.writestr(f"ppt/slides/slide{index}.xml", _pptx_slide_xml(slide))
            notes = slide.get("notes") or []
            if notes:
                archive.writestr(f"ppt/notesSlides/notesSlide{index}.xml", _pptx_notes_xml(notes))
        archive.writestr(
            "ppt/presentation.xml",
            (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                f"<p:sldIdLst>{''.join(slide_entries)}</p:sldIdLst>"
                "</p:presentation>"
            ),
        )
        archive.writestr(
            "ppt/_rels/presentation.xml.rels",
            (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f"{''.join(rel_entries)}"
                "</Relationships>"
            ),
        )


def _write_pptx_with_hyperlink(path: Path, *, label: str, target: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "ppt/presentation.xml",
            (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                "</p:presentation>"
            ),
        )
        archive.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="slides/slide1.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "ppt/slides/slide1.xml",
            (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r>"
                f'<a:rPr><a:hlinkClick r:id="rIdLink1" tooltip="{html.escape(label)}"/></a:rPr>'
                f"<a:t>{html.escape(label)}</a:t>"
                "</a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            ),
        )
        archive.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            f"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdLink1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{html.escape(target)}" TargetMode="External"/>
</Relationships>""",
        )


def _write_pptx_with_comment(path: Path, *, author: str, comment: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "ppt/presentation.xml",
            (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                "</p:presentation>"
            ),
        )
        archive.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="slides/slide1.xml"/>'
            "</Relationships>",
        )
        archive.writestr("ppt/slides/slide1.xml", _pptx_slide_xml({"texts": ["Reviewed slide"]}))
        archive.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdComment1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments" Target="../comments/comment1.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "ppt/commentAuthors.xml",
            f"""<p:cmAuthorLst xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cmAuthor id="0" name="{html.escape(author)}" initials="SR"/>
</p:cmAuthorLst>""",
        )
        archive.writestr(
            "ppt/comments/comment1.xml",
            f"""<p:cmLst xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cm authorId="0" dt="2026-06-01T08:00:00Z"><p:text>{html.escape(comment)}</p:text></p:cm>
</p:cmLst>""",
        )


def _write_pptx_with_alt_text(path: Path, *, title: str, description: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "ppt/presentation.xml",
            (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                "</p:presentation>"
            ),
        )
        archive.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="slides/slide1.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "ppt/slides/slide1.xml",
            (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:nvSpPr>"
                f'<p:cNvPr id="2" name="{html.escape(title)}" title="{html.escape(title)}" descr="{html.escape(description)}"/>'
                "</p:nvSpPr><p:txBody><a:p><a:r><a:t>Alt text slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            ),
        )


def _pptx_slide_xml(slide: dict) -> str:
    text_shapes = "".join(_pptx_text_shape(text) for text in slide.get("texts", []))
    tables = "".join(_pptx_table_xml(table) for table in slide.get("tables", []))
    return (
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f"<p:cSld><p:spTree>{text_shapes}{tables}</p:spTree></p:cSld>"
        "</p:sld>"
    )


def _pptx_text_shape(text: str) -> str:
    return f"<p:sp><p:txBody><a:p><a:r><a:t>{html.escape(text)}</a:t></a:r></a:p></p:txBody></p:sp>"


def _pptx_table_xml(rows: list[list[str]]) -> str:
    row_xml = ""
    for row in rows:
        cells = "".join(
            f"<a:tc><a:txBody><a:p><a:r><a:t>{html.escape(value)}</a:t></a:r></a:p></a:txBody></a:tc>"
            for value in row
        )
        row_xml += f"<a:tr>{cells}</a:tr>"
    return f"<p:graphicFrame><a:graphic><a:graphicData><a:tbl>{row_xml}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"


def _pptx_notes_xml(notes: list[str]) -> str:
    text_shapes = "".join(_pptx_text_shape(text) for text in notes)
    return (
        '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f"<p:cSld><p:spTree>{text_shapes}</p:spTree></p:cSld>"
        "</p:notes>"
    )
