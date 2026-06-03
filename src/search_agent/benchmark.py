from __future__ import annotations

import base64
from dataclasses import dataclass
import html
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any, Callable
import zipfile

from fastapi.testclient import TestClient

from .normalizer import SyncOptions, sync_tree
from .web.app import create_app


BENCHMARK_THRESHOLD = 0.95


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    name: str
    run: Callable[[], Any]
    check: Callable[[Any], bool]


class BenchmarkVisionClient:
    model = "benchmark-vision"

    def chat(self, messages, *, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        flat_text = json.dumps(messages, ensure_ascii=False)
        if '"media_kind": "video"' in flat_text or "Frame at approximately" in flat_text:
            frame_times = [
                str(item.get("text", "")).replace("Frame at approximately ", "")
                for message in messages
                for item in (message.get("content") if isinstance(message, dict) and isinstance(message.get("content"), list) else [])
                if isinstance(item, dict)
                and item.get("type") == "text"
                and str(item.get("text", "")).startswith("Frame at approximately ")
            ]
            return json.dumps(
                {
                    "summary": f"RealVideoBenchmarkToken sampled {len(frame_times)} frames.",
                    "description": "The real MP4 was sampled into frames for video normalization.",
                    "ocr": "RealVideoBenchmarkToken",
                    "tags": ["real_video", "frame_sampling", "mp4"],
                    "objects": ["sampled frame"],
                    "visible_text": ["RealVideoBenchmarkToken"],
                    "segments": [
                        {"time": time_value, "description": f"RealVideoBenchmarkToken frame at {time_value}"}
                        for time_value in frame_times
                    ],
                },
                ensure_ascii=False,
            )
        if "pdf_scanned_pages" in flat_text or "scanned_ticket.pdf" in flat_text:
            return json.dumps(
                {
                    "summary": "扫描 PDF 包含维修单编号。",
                    "description": "渲染页面上可见 ScannedPdfBenchmarkToken 和工单编号 PDF-88。",
                    "ocr": "ScannedPdfBenchmarkToken PDF-88",
                    "tags": ["scanned_pdf", "ocr", "work_order"],
                    "objects": ["document page"],
                    "visible_text": ["ScannedPdfBenchmarkToken", "PDF-88"],
                    "segments": [{"time": "P1", "description": "第一页 OCR: ScannedPdfBenchmarkToken PDF-88"}],
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "summary": "机器人安装图片，画面中能看到 IMU 模块和方向标签。",
                "description": "图片显示一个 IMU 安装位置，外壳上可见方向标识，旁边有线缆与固定件。",
                "ocr": "IMU FRONT SAFE-MOUNT",
                "tags": ["image", "imu", "installation", "ocr", "safe_mount"],
                "objects": ["IMU module", "cable", "mount"],
                "visible_text": ["IMU FRONT", "SAFE-MOUNT"],
                "segments": [{"time": "image", "description": "静态图片中的 IMU 安装方向与可见文字。"}],
                "inferences": ["这可能是安装检查或线缆朝向确认资料。"],
            },
            ensure_ascii=False,
        )


def run_capability_benchmark(work_dir: str | Path | None = None) -> dict[str, Any]:
    if work_dir is None:
        temp = tempfile.TemporaryDirectory(prefix="search_agent_benchmark_")
        root = Path(temp.name)
    else:
        temp = None
        root = Path(work_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
    try:
        source = root / "source"
        normalized = root / "normalized"
        source.mkdir(parents=True, exist_ok=True)
        _seed_workspace(source)
        sync_tree(source, normalized, options=SyncOptions(llm_normalize=True), vision_client=BenchmarkVisionClient())
        _seed_knowledge(normalized)
        (source / "live_config.yaml").write_text("LIVE_LIMIT: 20\n", encoding="utf-8")
        (source / "live_lines.py").write_text("VALUE = 'current'\nprint(VALUE)\n", encoding="utf-8")
        (source / "docs" / "live_explicit.md").write_text("# Live Explicit\n\n编号：CURRENT-999\n", encoding="utf-8")
        client = TestClient(create_app(source_root=source, normalized_root=normalized, api_token="benchmark-token"))
        headers = {"Authorization": "Bearer benchmark-token"}

        def post_upload(name: str, content: bytes, tags: list[str] | None = None) -> dict:
            response = client.post(
                "/api/uploads",
                headers=headers,
                json={
                    "filename": name,
                    "content_base64": base64.b64encode(content).decode("ascii"),
                    "tags": tags or ["benchmark"],
                },
            )
            return response.json()

        cases = _cases(client, headers, post_upload, source=source, normalized=normalized)
        results: list[dict[str, Any]] = []
        for case in cases:
            try:
                output = case.run()
                passed = bool(case.check(output))
                error = None
            except Exception as exc:  # pragma: no cover - reported as benchmark data
                output = None
                passed = False
                error = str(exc)
            results.append({"name": case.name, "passed": passed, "error": error})
        passed_count = sum(1 for item in results if item["passed"])
        pass_rate = passed_count / len(results) if results else 0.0
        return {
            "pass_rate": pass_rate,
            "passed": passed_count,
            "total": len(results),
            "threshold": BENCHMARK_THRESHOLD,
            "ok": pass_rate >= BENCHMARK_THRESHOLD,
            "work_dir": str(root),
            "source_root": str(source),
            "normalized_root": str(normalized),
            "results": results,
        }
    finally:
        if temp is not None:
            temp.cleanup()


def benchmark_scope_check_count() -> int:
    class _UnreachableClient:
        def get(self, *_args, **_kwargs):
            raise RuntimeError("benchmark metadata count must not execute cases")

        def post(self, *_args, **_kwargs):
            raise RuntimeError("benchmark metadata count must not execute cases")

        def put(self, *_args, **_kwargs):
            raise RuntimeError("benchmark metadata count must not execute cases")

    return len(
        _cases(
            _UnreachableClient(),  # type: ignore[arg-type]
            {},
            lambda _name, _content, _tags=None: {},
            source=Path("."),
            normalized=Path("."),
        )
    )


def _seed_workspace(source: Path) -> None:
    (source / "driver.py").write_text("def send_torque(value):\n    return value\n", encoding="utf-8")
    (source / "config.yaml").write_text("motor_id: 7\ncan_port: can0\n", encoding="utf-8")
    (source / ".env.example").write_text("DOTFILE_BENCHMARK_TOKEN=enabled\n", encoding="utf-8")
    (source / ".gitignore").write_text("build/\nDotIgnoreBenchmarkToken\n", encoding="utf-8")
    (source / ".git").mkdir(parents=True, exist_ok=True)
    (source / ".git" / "config").write_text("HiddenGitBenchmarkToken must not index\n", encoding="utf-8")
    (source / "live_config.yaml").write_text("LIVE_LIMIT: 10\n", encoding="utf-8")
    (source / "live_lines.py").write_text("VALUE = 'old'\nprint(VALUE)\n", encoding="utf-8")
    (source / "model_config.yaml").write_text(
        "models:\n"
        "  answer:\n"
        "    name: deepseek-chat\n"
        "    temperature: 0.2\n"
        "  normalize:\n"
        "    name: vision-model\n",
        encoding="utf-8",
    )
    (source / "src" / "robot").mkdir(parents=True, exist_ok=True)
    (source / "tests").mkdir(parents=True, exist_ok=True)
    (source / "src" / "robot" / "control.py").write_text(
        "MAX_TORQUE = 10\n\n"
        "def apply_safety_limit(value):\n"
        "    \"\"\"Clamp torque commands to the runtime safety envelope.\"\"\"\n"
        "    return min(max(value, -MAX_TORQUE), MAX_TORQUE)\n",
        encoding="utf-8",
    )
    (source / "src" / "robot" / "gripper.py").write_text(
        "def open_gripper():\n"
        "    return 'ready'\n",
        encoding="utf-8",
    )
    (source / "src" / "robot" / "widget.ts").write_text(
        "import { ref } from 'vue'\n"
        "export interface WidgetConfig { enabled: boolean }\n"
        "export type WidgetMode = 'safe' | 'fast'\n"
        "export const buildWidget = (config: WidgetConfig) => ref(config.enabled)\n",
        encoding="utf-8",
    )
    (source / "src" / "robot" / "safety.rs").write_text(
        "use crate::config::RuntimeConfig;\n"
        "pub trait SafetyGate { fn allow(&self) -> bool; }\n"
        "pub fn compute_limit(value: i32) -> i32 { value.min(10) }\n",
        encoding="utf-8",
    )
    (source / "src" / "robot" / "init.lua").write_text(
        "local json = require('dkjson')\n"
        "local function boot_agent()\n"
        "  return json.encode({ok=true})\n"
        "end\n",
        encoding="utf-8",
    )
    (source / "tests" / "test_control.py").write_text(
        "from src.robot.control import apply_safety_limit\n\n"
        "def test_apply_safety_limit_clamps_high_value():\n"
        "    assert apply_safety_limit(15) == 10\n",
        encoding="utf-8",
    )
    (source / "README.md").write_text(
        "# Benchmark Project\n\n"
        "Historical note: old prototypes mentioned apply_safety_limit as a 99 Nm limit, but implementation and tests are authoritative.\n",
        encoding="utf-8",
    )
    (source / "release_alpha.md").write_text(
        "# Release Alpha\n\nDeployment mode is beta and rollout window is Friday.\n",
        encoding="utf-8",
    )
    (source / "release_beta.md").write_text(
        "# Release Beta\n\nDeployment mode is stable and rollout window is Monday.\n",
        encoding="utf-8",
    )
    (source / "ops_plan.md").write_text(
        "---\n"
        "owner: Ada\n"
        "status: active\n"
        "release:\n"
        "  week: 7\n"
        "---\n\n"
        "# Agent Roadmap\n\n"
        "See [design spec](https://example.com/spec) for the API contract.\n\n"
        "## Retrieval Tasks\n\n"
        "- [ ] Tune evidence reranking\n"
        "- [x] Keep citations visible\n",
        encoding="utf-8",
    )
    (source / "weekly_report.md").write_text(
        "# 周报汇总\n\n"
        "## 2026年第1周\n"
        "- 完成归一化镜像整理。\n\n"
        "## 2026-W02\n"
        "- 验证 PDF、Excel、Word 解析。\n\n"
        "## Week 3\n"
        "- 调整多轮工具检索。\n",
        encoding="utf-8",
    )
    _write_minimal_docx(
        source / "manual.docx",
        ["维护手册", "减速器需要每周检查润滑。"],
        tables=[[["Maintenance Item", "Frequency"], ["Lubrication", "Weekly"]]],
        metadata={"title": "DocxMetaBenchmark Maintenance Manual", "creator": "Benchmark Word Owner"},
        extra_parts={
            "word/header1.xml": ["HeaderSafetyCode H-772"],
            "word/footer1.xml": ["FooterRevision R-2026"],
            "word/footnotes.xml": ["FootnoteCalibrationInterval 30 days"],
            "word/comments.xml": ["CommentOwner QA reviewer"],
        },
    )
    _write_docx_with_hyperlink(
        source / "linked_manual.docx",
        label="DocxLinkBenchmark safety spec",
        target="https://example.com/safety-spec",
    )
    _write_docx_with_tracked_changes(
        source / "reviewed_manual.docx",
        inserted="InsertedChangeBenchmark new inspection interval",
        deleted="DeletedChangeBenchmark obsolete torque note",
        author="Benchmark Reviewer",
    )
    _write_docx_with_content_control(
        source / "form_manual.docx",
        alias="DocxContentControlBenchmark",
        tag="benchmark.status",
        text="Approved",
        items=["Approved", "Rejected", "Pending"],
    )
    _write_docx_with_comment(
        source / "commented_manual.docx",
        author="Benchmark Word Reviewer",
        comment="DocxCommentBenchmark verify installation torque",
    )
    _write_docx_with_alt_text(
        source / "alt_manual.docx",
        title="DocxAltBenchmark wiring diagram",
        description="DocxAltBenchmark image describes the IMU cable route.",
    )
    _write_minimal_docx(source / "macro_manual.docm", ["DocmVariantBenchmarkToken macro-enabled manual."])
    _write_basic_rtf(source / "legacy_notes.rtf", "RTFLegacySignal service window is Friday.")
    _write_fake_legacy_doc(source / "old_manual.doc", "DOCLegacySignal hydraulic pressure threshold is 31 bar.")
    _write_minimal_pdf(source / "torque_spec.pdf", ["PDF overview page", "PDF page two torque limit is 12 Nm"])
    _write_minimal_pdf(source / "scanned_ticket.pdf", "")
    _write_pdf_with_link(
        source / "linked_spec.pdf",
        label="PdfLinkBenchmark external spec",
        target="https://pdf.example.com/spec",
    )
    _write_minimal_pdf(
        source / "table_spec.pdf",
        "Part    Count    Location\nPdfTableBenchmarkRotor    8    Shelf-PDF\nController    2    Shelf-Doc",
    )
    _write_pdf_with_text_annotation(
        source / "reviewed_spec.pdf",
        author="Benchmark Reviewer",
        contents="PdfAnnotationBenchmarkToken approve after torque review",
    )
    _write_pdf_with_metadata_outline(
        source / "catalog_spec.pdf",
        title="PdfMetaBenchmark Maintenance Catalog",
        author="Benchmark Metadata Team",
        outline_titles=["PdfOutlineBenchmark Calibration", "PdfOutlineBenchmark Safety"],
    )
    _write_pdf_with_attachment(
        source / "packet.pdf",
        filename="notes.txt",
        content=b"PdfAttachmentBenchmarkToken calibration packet is inside the PDF attachment.",
    )
    _write_pdf_with_form_field(
        source / "work_order.pdf",
        field_name="WorkOrder",
        value="PdfFormBenchmarkToken WO-42",
        tooltip="Work order number",
    )
    _write_minimal_png(source / "installation.png")
    _write_real_test_video(source / "real_walkthrough.mp4", duration_seconds=16)
    (source / "walkthrough.srt").write_text(
        "1\n"
        "00:00:05,000 --> 00:00:10,000\n"
        "SubtitleBenchmarkToken begin calibration review.\n\n"
        "2\n"
        "00:00:15,000 --> 00:00:20,000\n"
        "Video transcript says verify torque marker VT-19.\n",
        encoding="utf-8",
    )
    (source / "demo_captions.vtt").write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "VttBenchmarkToken explains the dashboard warning.\n",
        encoding="utf-8",
    )
    (source / "web_export.html").write_text(
        """
        <!doctype html>
        <html>
          <head>
            <title>Benchmark HTML Export</title>
            <style>.hidden { display: none; }</style>
            <script>const HiddenHtmlScriptToken = "ignore";</script>
          </head>
          <body>
            <h1>HtmlBenchmarkVisibleToken service notes</h1>
            <p>Reference the <a href="https://example.com/benchmark-html">HtmlBenchmarkLinkToken public manual</a>.</p>
            <table>
              <tr><th>Item</th><th>Status</th></tr>
              <tr><td>HtmlBenchmarkTableToken</td><td>Green</td></tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    _write_minimal_pptx(
        source / "roadmap.pptx",
        slides=[
            {
                "texts": ["Launch Roadmap", "DeckSlideCode BETA-12"],
                "tables": [[["Milestone", "Owner"], ["Pilot", "QA"]]],
                "notes": ["SpeakerNote Customer demo checkpoint"],
            }
        ],
        metadata={"title": "PptxMetaBenchmark Launch Deck", "subject": "Presentation benchmark metadata"},
    )
    _write_pptx_with_hyperlink(
        source / "linked_deck.pptx",
        label="PptxLinkBenchmark Spec",
        target="https://slides.example.com/spec",
    )
    _write_pptx_with_comment(
        source / "reviewed_deck.pptx",
        author="Benchmark Slide Reviewer",
        comment="PptCommentBenchmarkToken tighten launch claim",
    )
    _write_pptx_with_alt_text(
        source / "alt_deck.pptx",
        title="PptxAltBenchmark architecture",
        description="PptxAltBenchmark diagram shows retrieval ranking.",
    )
    _write_minimal_pptx(
        source / "macro_deck.pptm",
        slides=[{"texts": ["PptmVariantBenchmarkToken macro-enabled deck."], "notes": []}],
    )
    _write_minimal_xlsx(
        source / "metrics.xlsx",
        {
            "Metrics": [["Metric", "Value"], ["Active Users", "42"]],
            "Limits": [["Name", "Value"], ["Torque Limit", "12 Nm"]],
        },
        metadata={"title": "XlsxMetaBenchmark Metrics Workbook", "keywords": "spreadsheet benchmark metadata"},
    )
    _write_mixed_cell_xlsx(source / "cell_types.xlsx")
    _write_sparse_xlsx(source / "sparse.xlsx")
    _write_xlsx_with_hyperlink(
        source / "linked_sheet.xlsx",
        label="XlsxLinkBenchmark Spec",
        target="https://docs.example.com/spec",
    )
    _write_xlsx_with_alt_text(
        source / "alt_sheet.xlsx",
        title="XlsxAltBenchmark chart",
        description="XlsxAltBenchmark chart tracks weekly report progress.",
    )
    _write_minimal_xlsx(
        source / "template_metrics.xltx",
        {"Template": [["Metric", "Value"], ["XltxVariantBenchmarkToken", "21"]]},
    )
    _write_merged_xlsx(source / "merged.xlsx")
    _write_xlsx_with_defined_name_and_table(source / "structure.xlsx")
    _write_xlsx_with_hidden_sheets(source / "hidden_book.xlsx")
    _write_xlsx_with_data_validations(source / "validated.xlsx")
    _write_xlsx_with_pivot_table(source / "pivot_book.xlsx")
    _write_xlsx_with_chart(source / "chart_book.xlsx")
    _write_minimal_ipynb(source / "analysis.ipynb")
    _write_binary_xls(source / "legacy.xls", {"Legacy": [["Legacy Metric", "Value"], ["Old Users", "17"]]})
    (source / "inventory.csv").write_text(
        "Part,Count,Location\nBearing,8,Shelf-A\nController,2,Shelf-B\n",
        encoding="utf-8",
    )
    (source / "euro_inventory.csv").write_text(
        "Part;Count;Location\nEuroBearing;17;Shelf-Z\n",
        encoding="utf-8",
    )
    (source / "schedule.tsv").write_text(
        "Task\tOwner\tStatus\nCalibrate\tQA\tDone\nInspect\tOps\tOpen\n",
        encoding="utf-8",
    )
    embedded_build = source.parent / "embedded_archive_build"
    embedded_build.mkdir(parents=True, exist_ok=True)
    _write_minimal_docx(embedded_build / "embedded_manual.docx", ["EmbeddedArchiveDocToken service interval is monthly."])
    _write_minimal_xlsx(
        embedded_build / "embedded_metrics.xlsx",
        {"ArchiveMetrics": [["Metric", "Value"], ["EmbeddedArchiveExcelToken", "128"]]},
    )
    _write_minimal_pdf(embedded_build / "embedded_spec.pdf", "EmbeddedArchivePdfToken pressure limit is 44 bar.")
    with zipfile.ZipFile(source / "archive_bundle.zip", "w") as archive:
        archive.writestr("reports/week_01.md", "# Week 01\n\nArchiveWeeklyToken rollout summary.")
        archive.writestr("config/settings.yaml", "models:\n  answer:\n    name: archive-model\n")
        archive.writestr(
            "logs/events.ndjson",
            '{"event":"tool_call","tool":"retrieve","status":"ok"}\n'
            '{"event":"answer","summary":"ArchiveJsonlBenchmark","latency_ms":73}\n',
        )
        archive.writestr(
            "tables/euro.csv",
            "Part;Count;Location\nArchiveEuroBearing;19;Shelf-Q\n",
        )
        archive.write(embedded_build / "embedded_manual.docx", "embedded/docs/embedded_manual.docx")
        archive.write(embedded_build / "embedded_metrics.xlsx", "embedded/sheets/embedded_metrics.xlsx")
        archive.write(embedded_build / "embedded_spec.pdf", "embedded/pdfs/embedded_spec.pdf")
    deepest_archive = io.BytesIO()
    with zipfile.ZipFile(deepest_archive, "w") as archive:
        archive.writestr("deep/final.md", "# Final\n\nNestedArchiveBenchmarkToken recursive archive evidence.")
    middle_archive = io.BytesIO()
    with zipfile.ZipFile(middle_archive, "w") as archive:
        archive.writestr("inner/deeper.zip", deepest_archive.getvalue())
    with zipfile.ZipFile(source / "nested_archive_bundle.zip", "w") as archive:
        archive.writestr("packs/middle.zip", middle_archive.getvalue())
    tar_payload = b"# Operations\n\nTarArchiveBenchmarkToken confirms compressed tar normalization.\n"
    with tarfile.open(source / "ops_bundle.tar.gz", "w:gz") as archive:
        info = tarfile.TarInfo("docs/ops.md")
        info.size = len(tar_payload)
        archive.addfile(info, io.BytesIO(tar_payload))
    for index in range(1, 4):
        (source / f"inspection_{index}.md").write_text(
            f"# 巡检报告\n\n第 {index} 份巡检报告，记录 IMU 和电机状态。\n",
            encoding="utf-8",
        )
    manifest_fixture_dir = source / "_agent_workspace" / "uploads" / "originals"
    manifest_fixture_dir.mkdir(parents=True, exist_ok=True)
    (manifest_fixture_dir / "manifest_location_note.md").write_text(
        "MANIFEST-LOCATION-TOKEN is recorded in the uploaded note body.",
        encoding="utf-8",
    )
    (manifest_fixture_dir / "manifest_location_note.md.manifest.json").write_text(
        json.dumps(
            {
                "source_path": "_agent_workspace/uploads/originals/manifest_location_note.md",
                "normalized_path": "_agent_workspace/uploads/originals/manifest_location_note.md.md",
                "marker": "MANIFEST-LOCATION-TOKEN",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (source / "docs").mkdir(parents=True, exist_ok=True)
    (source / "docs" / "adjacent.md").write_text(
        "# Adjacent Context\n\n"
        "AnchorOnly marker appears in this chunk and the answer is intentionally nearby.\n\n"
        + ("context filler " * 260)
        + "\n\nRST-42 is the recovery value from the adjacent context chunk.\n",
        encoding="utf-8",
    )
    (source / "docs" / "explicit.md").write_text(
        "# Explicit Path Evidence\n\n"
        "PATH-777\n\n"
        "This short note exists to verify that explicitly mentioned files are read as strong evidence.\n",
        encoding="utf-8",
    )
    (source / "docs" / "live_explicit.md").write_text("# Live Explicit\n\n编号：OLD-001\n", encoding="utf-8")
    large_lines = [f"background filler line {index} without the answer." for index in range(140)]
    large_lines.append("LargeNeedle marker begins the deep maintenance section.")
    large_lines.extend(f"nearby filler line {index} keeps the answer in the following chunk." for index in range(60))
    large_lines.append("LARGE-CODE-8842 is the deep maintenance verification code.")
    large_lines.extend(f"trailing filler line {index} after the answer." for index in range(120))
    (source / "docs" / "large_manual.md").write_text("# Large Manual\n\n" + "\n".join(large_lines), encoding="utf-8")
    (source / "docs" / "minified.json").write_text(
        '{"blob":"' + ("x" * 6000) + '","needle":"MinifiedNeedle","answer":"MINIFIED-CODE-57"}',
        encoding="utf-8",
    )
    (source / "docs" / "events.jsonl").write_text(
        '{"event":"tool_call","tool":"read_file","status":"ok","meta":{"path":"src/robot/control.py"}}\n'
        '{"event":"answer","summary":"JsonlBenchmark final answer","latency_ms":42}\n',
        encoding="utf-8",
    )


def _seed_knowledge(normalized: Path) -> None:
    knowledge_dir = normalized / "_agent_workspace" / "knowledge"
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "query_expansions": [
            {"triggers": ["扭矩", "力矩"], "terms": ["torque"]},
            {"triggers": ["限制", "限幅"], "terms": ["limit", "clamp", "safety"]},
            {"triggers": ["过大"], "terms": ["high", "max"]},
            {"triggers": ["命令"], "terms": ["command", "commands"]},
            {"triggers": ["torque"], "terms": ["MAX_TORQUE"]},
        ]
    }
    (knowledge_dir / "query_expansions.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _cases(
    client: TestClient,
    headers: dict[str, str],
    post_upload: Callable[[str, bytes, list[str] | None], dict],
    *,
    source: Path,
    normalized: Path,
) -> list[BenchmarkCase]:
    def followup_symbol_question() -> dict:
        first = client.post(
            "/api/chat",
            headers=headers,
            json={"message": "Where is apply_safety_limit defined?", "limit": 8},
        ).json()
        return client.post(
            "/api/chat",
            headers=headers,
            json={
                "message": "Where is it defined exactly?",
                "limit": 8,
                "history": [
                    {"role": "user", "content": "Where is apply_safety_limit defined?"},
                    {
                        "role": "assistant",
                        "content": first["message"],
                        "action": first["action"],
                        "result": first["result"],
                    },
                ],
            },
        ).json()

    def stale_source_cleanup_case() -> dict[str, Any]:
        stale = source / "stale_cleanup.md"
        stale.write_text("# Stale cleanup\nStaleCleanupBenchmarkToken should vanish after deletion.\n", encoding="utf-8")
        sync_tree(source, normalized, options=SyncOptions(llm_normalize=True), vision_client=BenchmarkVisionClient())
        before = client.post("/api/search", headers=headers, json={"query": "StaleCleanupBenchmarkToken", "limit": 5}).json()
        stale.unlink()
        sync_tree(source, normalized, options=SyncOptions(llm_normalize=True), vision_client=BenchmarkVisionClient())
        after = client.post("/api/search", headers=headers, json={"query": "StaleCleanupBenchmarkToken", "limit": 5}).json()
        memory = client.post("/api/search", headers=headers, json={"query": "IMU", "limit": 5}).json()
        return {"before": before, "after": after, "memory": memory}

    return [
        BenchmarkCase("health", lambda: client.get("/api/health", headers=headers).json(), lambda data: data["ok"] is True),
        BenchmarkCase(
            "stats",
            lambda: client.get("/api/stats", headers=headers).json(),
            lambda data: data["chunk_count"] >= 11 and data["manifest_count"] >= 11,
        ),
        BenchmarkCase(
            "capabilities_contract",
            lambda: client.get("/api/capabilities", headers=headers).json(),
            lambda data: data["interfaces"]["chat"] == "/api/chat"
            and data["storage_model"]["source_policy"] == "read_only"
            and {"save_memory", "save_secret", "save_query_expansion", "build_index"}.issubset(set(data["chat_tools"]))
            and ".pdf" in data["supported_inputs"]["documents"]
            and ".docx" in data["supported_inputs"]["documents"]
            and ".docm" in data["supported_inputs"]["documents"]
            and ".pptm" in data["supported_inputs"]["documents"]
            and ".xlsx" in data["supported_inputs"]["spreadsheets"]
            and ".xltx" in data["supported_inputs"]["spreadsheets"]
            and ".xls" in data["supported_inputs"]["spreadsheets"]
            and ".jsonl" in data["supported_inputs"]["structured_data"]
            and ".ndjson" in data["supported_inputs"]["structured_data"]
            and ".html" in data["supported_inputs"]["web_pages"]
            and ".ipynb" in data["supported_inputs"]["notebooks"]
            and ".zip" in data["supported_inputs"]["archives"]
            and ".tar.gz" in data["supported_inputs"]["archives"]
            and "defined names" in data["normalization"]["excel"]
            and data["benchmark"]["threshold"] == BENCHMARK_THRESHOLD
            and data["benchmark"]["current_scope_checks"] == benchmark_scope_check_count(),
        ),
        BenchmarkCase(
            "symbol_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "send_torque", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "driver.py",
        ),
        BenchmarkCase(
            "config_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "can_port", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "config.yaml",
        ),
        BenchmarkCase(
            "config_value_question_answers_key_value",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What is can_port in config.yaml?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "config.yaml"
            and "can_port" in data["message"]
            and "can0" in data["message"]
            and any(
                citation["source_path"] == "config.yaml" and citation["evidence_type"] == "config"
                for citation in data["result"]["citations"]
            ),
        ),
        BenchmarkCase(
            "nested_config_path_answer",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What is models.answer.name in model_config.yaml?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "model_config.yaml"
            and "`models.answer.name` = `deepseek-chat`" in data["message"]
            and any(
                citation["source_path"] == "model_config.yaml" and citation["evidence_type"] == "config"
                for citation in data["result"]["citations"]
            ),
        ),
        BenchmarkCase(
            "dotfile_config_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DOTFILE_BENCHMARK_TOKEN enabled", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == ".env.example"
            and data["hits"][0]["evidence_type"] == "config",
        ),
        BenchmarkCase(
            "dot_directory_is_not_indexed",
            lambda: client.post("/api/search", headers=headers, json={"query": "HiddenGitBenchmarkToken", "limit": 5}).json(),
            lambda data: data["count"] == 0,
        ),
        BenchmarkCase(
            "live_source_grep_before_resync",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What is LIVE_LIMIT in live_config.yaml?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "source_grep")["count"] >= 1
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "live_config.yaml"
            and (
                "source_grep" in _tool_result(data, "rank_evidence")["ranked"][0]["reason"]
                or "mentioned_source_file" in _tool_result(data, "rank_evidence")["ranked"][0]["reason"]
            )
            and "`LIVE_LIMIT` = `20`" in data["message"]
            and "`LIVE_LIMIT` = `10`" not in data["message"],
        ),
        BenchmarkCase(
            "runtime_code_priority",
            lambda: client.post("/api/search", headers=headers, json={"query": "apply_safety_limit MAX_TORQUE", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "src/robot/control.py"
            and data["hits"][0]["evidence_type"] == "runtime_code",
        ),
        BenchmarkCase(
            "typescript_symbol_import_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "buildWidget WidgetConfig vue", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "src/robot/widget.ts"
            and data["hits"][0]["evidence_type"] == "runtime_code",
        ),
        BenchmarkCase(
            "rust_symbol_import_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "compute_limit SafetyGate RuntimeConfig", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "src/robot/safety.rs"
            and data["hits"][0]["evidence_type"] == "runtime_code",
        ),
        BenchmarkCase(
            "lua_symbol_import_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "boot_agent dkjson", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "src/robot/init.lua"
            and data["hits"][0]["evidence_type"] == "runtime_code",
        ),
        BenchmarkCase(
            "test_evidence_priority",
            lambda: client.post(
                "/api/search",
                headers=headers,
                json={"query": "test_apply_safety_limit_clamps_high_value", "limit": 5},
            ).json(),
            lambda data: data["hits"][0]["source_path"] == "tests/test_control.py"
            and data["hits"][0]["evidence_type"] == "test",
        ),
        BenchmarkCase(
            "test_coverage_question_links_runtime_to_test",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Which test covers apply_safety_limit when the input is 15?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "tests/test_control.py"
            and "test_apply_safety_limit_clamps_high_value" in data["message"]
            and "apply_safety_limit(15) == 10" in data["message"]
            and any(citation["source_path"] == "tests/test_control.py" and citation["evidence_type"] == "test" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "code_qa_uses_tools_and_runtime_evidence",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "apply_safety_limit 把 15 限制到多少？", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and any(item["name"] == "project_map" for item in data["tool_calls"])
            and any(item["name"] == "list_candidate_files" for item in data["tool_calls"])
            and _tool_result(data, "rank_evidence")["ranked"][0]["evidence_type"] in {"runtime_code", "test"}
            and any(citation["source_path"] in {"src/robot/control.py", "tests/test_control.py"} for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "implementation_question_returns_code_snippet",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Show the implementation of apply_safety_limit.", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "src/robot/control.py"
            and "```python" in data["message"]
            and "def apply_safety_limit" in data["message"]
            and "return min(max(value, -MAX_TORQUE), MAX_TORQUE)" in data["message"]
            and any(citation["source_path"] == "src/robot/control.py" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "reference_question_returns_call_site_not_definition",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Where is apply_safety_limit called?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "tests/test_control.py"
            and "调用/引用位置" in data["message"]
            and "`tests/test_control.py` L4" in data["message"]
            and "定义在 `src/robot/control.py`" not in data["message"]
            and any(citation["source_path"] == "tests/test_control.py" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "code_qa_runs_read_only_validation",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "apply_safety_limit MAX_TORQUE 这段代码在哪里？", "limit": 8},
            ).json(),
            lambda data: any(item["name"] == "read_only_command" for item in data["tool_calls"])
            and any(
                command.get("root_kind") == "source"
                and
                "src/robot/control.py" in "\n".join(command.get("stdout_preview", [])).replace("\\", "/")
                for command in _tool_result(data, "read_only_command").get("commands", [])
            ),
        ),
        BenchmarkCase(
            "symbol_definition_answer_has_line_number",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Where is apply_safety_limit defined? Give the file and line.", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and any(item["name"] == "project_map" for item in data["tool_calls"])
            and any(
                item.get("symbol") == "apply_safety_limit"
                and item.get("source_path") == "src/robot/control.py"
                and item.get("line") == 3
                for item in _tool_result(data, "project_map")["relevant_symbols"]
            )
            and "src/robot/control.py" in data["message"]
            and "L3" in data["message"]
            and any(citation["source_path"] == "src/robot/control.py" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "followup_question_uses_conversation_history",
            followup_symbol_question,
            lambda data: data["action"] == "answer"
            and any(item["name"] == "conversation_context" for item in data["tool_calls"])
            and "apply_safety_limit" in data["message"]
            and "src/robot/control.py" in data["message"]
            and "L3" in data["message"]
            and any(citation["source_path"] == "src/robot/control.py" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "location_fallback_skips_manifest_metadata_field",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Where is MANIFEST-LOCATION-TOKEN exactly?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "source_path` =" not in data["message"]
            and "_agent_workspace/uploads/originals/manifest_location_note.md" in data["message"]
            and any(
                citation["source_path"] == "_agent_workspace/uploads/originals/manifest_location_note.md"
                for citation in data["result"]["citations"]
            ),
        ),
        BenchmarkCase(
            "missing_symbol_does_not_hallucinate_evidence",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Where is NonexistentSymbolXYZ defined?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and not data["result"]["citations"]
            and not data["result"]["hits"]
            and "没有找到足够证据" in data["message"],
        ),
        BenchmarkCase(
            "natural_language_query_expansion_finds_code",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "过大的扭矩命令在哪里被限制？", "limit": 8},
            ).json(),
            lambda data: any(item["name"] == "expand_queries" for item in data["tool_calls"])
            and any(
                token in " ".join(_tool_result(data, "expand_queries")["queries"])
                for token in ("MAX_TORQUE", "apply_safety_limit", "clamp", "torque")
            )
            and any(citation["source_path"] in {"src/robot/control.py", "tests/test_control.py"} for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "multi_query_runs_full_search_budget",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "apply_safety_limit MAX_TORQUE 的真实限制在哪里？", "limit": 3},
            ).json(),
            lambda data: len([item for item in data["tool_calls"] if item["name"] == "retrieve"])
            == len(_tool_result(data, "expand_queries")["queries"])
            and len(_tool_result(data, "expand_queries")["queries"]) > 1,
        ),
        BenchmarkCase(
            "adjacent_chunk_context_is_read",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "AnchorOnly 对应的恢复值是什么？", "limit": 8},
            ).json(),
            lambda data: any(item["name"] == "read_adjacent_chunks" for item in data["tool_calls"])
            and any(
                hit["source_path"] == "docs/adjacent.md" and "RST-42" in hit["text"]
                for hit in data["result"]["hits"]
            ),
        ),
        BenchmarkCase(
            "large_file_uses_local_chunk_and_adjacent_context",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "LargeNeedle 对应的 deep maintenance verification code 是什么？", "limit": 8},
            ).json(),
            lambda data: any(item["name"] == "read_adjacent_chunks" for item in data["tool_calls"])
            and any(
                hit["source_path"] == "docs/large_manual.md"
                and "LARGE-CODE-8842" in hit["text"]
                and len(hit["text"]) < 3200
                for hit in data["result"]["hits"]
            ),
        ),
        BenchmarkCase(
            "single_line_large_file_is_chunked",
            lambda: client.get("/api/inspect?path=docs/minified.json", headers=headers).json(),
            lambda data: len((data.get("attributes") or {}).get("chunks", [])) >= 2
            and max(len(chunk.get("text", "")) for chunk in (data.get("attributes") or {}).get("chunks", [])) <= 2500,
        ),
        BenchmarkCase(
            "jsonl_structured_data_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "JsonlBenchmark latency_ms 42", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "docs/events.jsonl"
            and data["hits"][0]["span"] == "record:2"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "explicit_path_is_read_as_tool",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "请阅读 docs/explicit.md，里面的编号是什么？", "limit": 8},
            ).json(),
            lambda data: any(item["name"] == "read_mentioned_files" for item in data["tool_calls"])
            and any(hit["source_path"] == "docs/explicit.md" and "PATH-777" in hit["text"] for hit in data["result"]["hits"])
            and any(citation["source_path"] == "docs/explicit.md" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "mentioned_file_reads_live_source_before_resync",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "请阅读 docs/live_explicit.md，里面的编号是什么？", "limit": 8},
            ).json(),
            lambda data: any(item["name"] == "read_mentioned_files" for item in data["tool_calls"])
            and data["result"]["hits"][0]["source_path"] == "docs/live_explicit.md"
            and "mentioned_source_file" in data["result"]["hits"][0]["reason"]
            and "CURRENT-999" in data["message"]
            and "OLD-001" not in data["message"],
        ),
        BenchmarkCase(
            "stale_doc_ranked_below_authoritative_code",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "apply_safety_limit 的真实限制是 99 还是 10？", "limit": 8},
            ).json(),
            lambda data: _tool_result(data, "rank_evidence")["ranked"][0]["source_path"]
            in {"src/robot/control.py", "tests/test_control.py"},
        ),
        BenchmarkCase(
            "verify_evidence_flags_stale_doc_conflict",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "apply_safety_limit 的真实限制是 99 还是 10？", "limit": 8},
            ).json(),
            lambda data: "numeric_disagreement" in _tool_result(data, "verify_evidence")["conflict_signals"]
            and _tool_result(data, "verify_evidence")["authoritative_sources"],
        ),
        BenchmarkCase(
            "comparison_question_keeps_multiple_sources",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Compare deployment mode in release_alpha.md and release_beta.md.", "limit": 4},
            ).json(),
            lambda data: data["action"] == "answer"
            and {"release_alpha.md", "release_beta.md"}.issubset(
                {item["source_path"] for item in _tool_result(data, "rank_evidence")["ranked"]}
            )
            and "comparison_requested" in _tool_result(data, "verify_evidence")["conflict_signals"]
            and "beta" in data["message"]
            and "stable" in data["message"],
        ),
        BenchmarkCase(
            "project_map_contains_code_test_config",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "这个项目有哪些运行时代码、测试和配置证据？", "limit": 8},
            ).json(),
            lambda data: {"runtime_code", "test", "config"}.issubset(
                {item["evidence_type"] for item in _tool_result(data, "project_map")["evidence_types"]}
            ),
        ),
        BenchmarkCase(
            "inspect_candidate_file_attributes",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "请概览 manual.docx 的结构、标签和证据块", "limit": 6},
            ).json(),
            lambda data: any(item["name"] == "inspect_candidate_files" for item in data["tool_calls"])
            and any(
                item.get("source_path") == "manual.docx"
                and {"docx", "metadata", "table", "header"}.issubset(set(item.get("tags") or []))
                for item in _tool_result(data, "inspect_candidate_files")["files"]
            )
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "manual.docx"
            and _tool_result(data, "rank_evidence")["ranked"][0]["span"] == "inspect",
        ),
        BenchmarkCase(
            "file_inventory_lists_python_files",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What Python files are in this project?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["filter"] == "python_files"
            and {
                "driver.py",
                "src/robot/control.py",
                "tests/test_control.py",
            }.issubset({item["source_path"] for item in _tool_result(data, "aggregate_evidence")["files"]})
            and "文件清单" in data["message"]
            and "`driver.py`" in data["message"]
            and "`src/robot/control.py`" in data["message"]
            and "`tests/test_control.py`" in data["message"],
        ),
        BenchmarkCase(
            "directory_inventory_filters_by_path_prefix",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "List files under src/robot", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["filter"] == "directory:src/robot"
            and {
                "src/robot/control.py",
                "src/robot/init.lua",
                "src/robot/safety.rs",
                "src/robot/widget.ts",
            }.issubset({item["source_path"] for item in _tool_result(data, "aggregate_evidence")["files"]})
            and all(
                item["source_path"].startswith("src/robot/")
                for item in _tool_result(data, "aggregate_evidence")["files"]
            )
            and "`src/robot/control.py`" in data["message"]
            and "`src/robot/widget.ts`" in data["message"]
            and "`driver.py`" not in data["message"],
        ),
        BenchmarkCase(
            "symbol_inventory_lists_file_functions",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What functions are in src/robot/control.py?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["mode"] == "symbol_inventory"
            and _tool_result(data, "aggregate_evidence")["filter"] == "function"
            and {
                ("src/robot/control.py", "apply_safety_limit", "function", 3),
            }.issubset(
                {
                    (
                        item["source_path"],
                        item["symbol"],
                        item["kind"],
                        item["line"],
                    )
                    for item in _tool_result(data, "aggregate_evidence")["symbols"]
                }
            )
            and "符号清单" in data["message"]
            and "`apply_safety_limit` (function) - `src/robot/control.py` L3" in data["message"],
        ),
        BenchmarkCase(
            "import_inventory_lists_imports_with_line_numbers",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What imports are in tests/test_control.py?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["mode"] == "symbol_inventory"
            and _tool_result(data, "aggregate_evidence")["filter"] == "import"
            and {
                ("tests/test_control.py", "src.robot.control", "import", 1),
            }.issubset(
                {
                    (
                        item["source_path"],
                        item["symbol"],
                        item["kind"],
                        item["line"],
                    )
                    for item in _tool_result(data, "aggregate_evidence")["symbols"]
                }
            )
            and "`src.robot.control` (import) - `tests/test_control.py` L1" in data["message"],
        ),
        BenchmarkCase(
            "line_range_reads_exact_requested_lines",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Read src/robot/control.py L3-L5", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["mode"] == "line_range"
            and _tool_result(data, "aggregate_evidence")["ranges"][0]["span"] == "L3-L5"
            and "```python" in data["message"]
            and "def apply_safety_limit(value):" in data["message"]
            and "return min(max(value, -MAX_TORQUE), MAX_TORQUE)" in data["message"]
            and "MAX_TORQUE = 10" not in _tool_result(data, "aggregate_evidence")["ranges"][0]["text"],
        ),
        BenchmarkCase(
            "line_range_reads_live_source_before_resync",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Read live_lines.py L1-L1", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["mode"] == "line_range"
            and _tool_result(data, "aggregate_evidence")["source_current"] is True
            and _tool_result(data, "aggregate_evidence")["ranges"][0]["text"] == "VALUE = 'current'"
            and "VALUE = 'old'" not in data["message"],
        ),
        BenchmarkCase(
            "docx_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "润滑", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "manual.docx",
        ),
        BenchmarkCase(
            "docx_table_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Maintenance Frequency Weekly", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "manual.docx",
        ),
        BenchmarkCase(
            "docx_extra_parts_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "HeaderSafetyCode FootnoteCalibrationInterval", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "manual.docx"
            and {"header", "footnote"}.issubset(set(data["hits"][0]["tags"])),
        ),
        BenchmarkCase(
            "docx_hyperlink_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DocxLinkBenchmark safety spec example.com/safety-spec", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "linked_manual.docx"
            and data["hits"][0]["evidence_type"] == "doc"
            and "links" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "docx_tracked_changes_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DeletedChangeBenchmark obsolete torque note Benchmark Reviewer", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "reviewed_manual.docx"
            and data["hits"][0]["span"] == "tracked_changes"
            and data["hits"][0]["evidence_type"] == "doc"
            and "tracked_changes" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "docx_content_control_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DocxContentControlBenchmark benchmark.status Approved Pending", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "form_manual.docx"
            and data["hits"][0]["span"] == "content_controls"
            and data["hits"][0]["evidence_type"] == "doc"
            and "content_controls" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "docx_comment_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DocxCommentBenchmark installation torque Benchmark Word Reviewer", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "commented_manual.docx"
            and data["hits"][0]["span"] == "comments"
            and data["hits"][0]["evidence_type"] == "doc"
            and "comment" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "ooxml_metadata_search",
            lambda: {
                "docx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "DocxMetaBenchmark Maintenance Manual", "limit": 5},
                ).json(),
                "pptx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "PptxMetaBenchmark Launch Deck", "limit": 5},
                ).json(),
                "xlsx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "XlsxMetaBenchmark Metrics Workbook", "limit": 5},
                ).json(),
            },
            lambda data: data["docx"]["hits"][0]["source_path"] == "manual.docx"
            and data["docx"]["hits"][0]["span"] == "metadata"
            and data["docx"]["hits"][0]["evidence_type"] == "doc"
            and data["pptx"]["hits"][0]["source_path"] == "roadmap.pptx"
            and data["pptx"]["hits"][0]["span"] == "metadata"
            and data["pptx"]["hits"][0]["evidence_type"] == "doc"
            and data["xlsx"]["hits"][0]["source_path"] == "metrics.xlsx"
            and data["xlsx"]["hits"][0]["span"] == "metadata"
            and data["xlsx"]["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "ooxml_alt_text_search",
            lambda: {
                "docx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "DocxAltBenchmark IMU cable route", "limit": 5},
                ).json(),
                "pptx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "PptxAltBenchmark retrieval ranking", "limit": 5},
                ).json(),
                "xlsx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "XlsxAltBenchmark weekly report progress", "limit": 5},
                ).json(),
            },
            lambda data: data["docx"]["hits"][0]["source_path"] == "alt_manual.docx"
            and data["docx"]["hits"][0]["span"] == "alt_text"
            and data["docx"]["hits"][0]["evidence_type"] == "doc"
            and data["pptx"]["hits"][0]["source_path"] == "alt_deck.pptx"
            and data["pptx"]["hits"][0]["span"] == "alt_text"
            and data["pptx"]["hits"][0]["evidence_type"] == "doc"
            and data["xlsx"]["hits"][0]["source_path"] == "alt_sheet.xlsx"
            and data["xlsx"]["hits"][0]["span"] == "alt_text"
            and data["xlsx"]["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "ooxml_variant_extension_search",
            lambda: {
                "docm": client.post("/api/search", headers=headers, json={"query": "DocmVariantBenchmarkToken manual", "limit": 5}).json(),
                "pptm": client.post("/api/search", headers=headers, json={"query": "PptmVariantBenchmarkToken deck", "limit": 5}).json(),
                "xltx": client.post("/api/search", headers=headers, json={"query": "XltxVariantBenchmarkToken 21", "limit": 5}).json(),
            },
            lambda data: data["docm"]["hits"][0]["source_path"] == "macro_manual.docm"
            and data["docm"]["hits"][0]["evidence_type"] == "doc"
            and data["pptm"]["hits"][0]["source_path"] == "macro_deck.pptm"
            and data["pptm"]["hits"][0]["evidence_type"] == "doc"
            and data["xltx"]["hits"][0]["source_path"] == "template_metrics.xltx"
            and data["xltx"]["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "docx_qa_uses_doc_citation",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What frequency does manual.docx list for Lubrication?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and any(item["name"] == "read_mentioned_files" for item in data["tool_calls"])
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "manual.docx"
            and "Weekly" in data["message"]
            and any(citation["source_path"] == "manual.docx" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "rtf_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "RTFLegacySignal service window Friday", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "legacy_notes.rtf"
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "legacy_doc_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DOCLegacySignal hydraulic pressure 31 bar", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "old_manual.doc"
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "pdf_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "torque limit", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "torque_spec.pdf",
        ),
        BenchmarkCase(
            "pdf_page_citation",
            lambda: client.post("/api/search", headers=headers, json={"query": "page two torque limit", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "torque_spec.pdf" and data["hits"][0]["span"] == "P2",
        ),
        BenchmarkCase(
            "pdf_page_qa_uses_page_citation",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What does the PDF second page say about torque limit?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and any(item["name"] == "read_evidence" for item in data["tool_calls"])
            and any(citation["source_path"] == "torque_spec.pdf" and citation["span"] == "P2" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "pdf_link_annotation_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PdfLinkBenchmark pdf.example.com/spec", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "linked_spec.pdf"
            and data["hits"][0]["span"] == "links"
            and data["hits"][0]["evidence_type"] == "doc"
            and "links" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "pdf_table_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PdfTableBenchmarkRotor Count Location Shelf-PDF", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "table_spec.pdf"
            and data["hits"][0]["span"] == "tables"
            and data["hits"][0]["evidence_type"] == "data"
            and "tables" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "pdf_text_annotation_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PdfAnnotationBenchmarkToken torque review Benchmark Reviewer", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "reviewed_spec.pdf"
            and data["hits"][0]["span"] == "annotations"
            and data["hits"][0]["evidence_type"] == "doc"
            and "annotations" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "pdf_metadata_outline_search",
            lambda: {
                "metadata": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "PdfMetaBenchmark Maintenance Catalog", "limit": 5},
                ).json(),
                "outline": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "PdfOutlineBenchmark Calibration", "limit": 5},
                ).json(),
            },
            lambda data: data["metadata"]["hits"][0]["source_path"] == "catalog_spec.pdf"
            and data["metadata"]["hits"][0]["span"] == "metadata"
            and data["outline"]["hits"][0]["source_path"] == "catalog_spec.pdf"
            and data["outline"]["hits"][0]["span"] == "outline",
        ),
        BenchmarkCase(
            "pdf_attachment_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PdfAttachmentBenchmarkToken calibration packet", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "packet.pdf"
            and data["hits"][0]["span"].startswith("attachment:notes.txt:")
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "pdf_form_field_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PdfFormBenchmarkToken WO-42", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "work_order.pdf"
            and data["hits"][0]["span"] == "form_fields"
            and data["hits"][0]["evidence_type"] == "doc"
            and "form_fields" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "scanned_pdf_visual_fallback_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "ScannedPdfBenchmarkToken PDF-88", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "scanned_ticket.pdf"
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "image_ocr_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "IMU FRONT SAFE-MOUNT", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "installation.png"
            and data["hits"][0]["evidence_type"] == "media",
        ),
        BenchmarkCase(
            "image_qa_uses_media_citation",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What visible text is in installation.png?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "installation.png"
            and "SAFE-MOUNT" in data["message"]
            and any(citation["source_path"] == "installation.png" and citation["evidence_type"] == "media" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "srt_subtitle_timeline_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "SubtitleBenchmarkToken calibration", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "walkthrough.srt"
            and data["hits"][0]["span"] == "00:00:05.000-00:00:10.000"
            and data["hits"][0]["evidence_type"] == "media",
        ),
        BenchmarkCase(
            "vtt_subtitle_timeline_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "VttBenchmarkToken dashboard warning", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "demo_captions.vtt"
            and data["hits"][0]["evidence_type"] == "media",
        ),
        BenchmarkCase(
            "html_visible_text_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "HtmlBenchmarkVisibleToken service notes", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "web_export.html"
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "html_link_and_table_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "HtmlBenchmarkTableToken Green HtmlBenchmarkLinkToken", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "web_export.html"
            and data["hits"][0]["evidence_type"] in {"data", "doc"}
            and "HiddenHtmlScriptToken" not in data["hits"][0]["text"],
        ),
        BenchmarkCase(
            "markdown_structure_search",
            lambda: client.get("/api/inspect?path=ops_plan.md", headers=headers).json(),
            lambda data: {"markdown", "headings", "front_matter", "tasks", "links"}.issubset(set(data["attributes"]["tags"]))
            and {"owner", "status", "release.week"}.issubset(set(data["attributes"]["config_keys"]))
            and any(
                item.get("name") == "Retrieval Tasks" and item.get("kind") == "h2" and item.get("line") == 12
                for item in data["attributes"]["symbol_details"]
            )
            and any(
                item.get("name") == "Tune evidence reranking" and item.get("kind") == "task_open"
                for item in data["attributes"]["symbol_details"]
            )
            and any(chunk.get("span") == "L12-L15" for chunk in data["attributes"]["chunks"]),
        ),
        BenchmarkCase(
            "pptx_slide_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "DeckSlideCode BETA-12 Pilot QA", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "roadmap.pptx"
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "pptx_notes_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "SpeakerNote Customer demo checkpoint", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "roadmap.pptx"
            and "notes" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "pptx_hyperlink_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PptxLinkBenchmark slides.example.com/spec", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "linked_deck.pptx"
            and data["hits"][0]["evidence_type"] == "doc"
            and "links" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "pptx_comment_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PptCommentBenchmarkToken launch claim Benchmark Slide Reviewer", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "reviewed_deck.pptx"
            and data["hits"][0]["span"] == "comments"
            and data["hits"][0]["evidence_type"] == "doc"
            and "comment" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "xlsx_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Active Users", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "metrics.xlsx",
        ),
        BenchmarkCase(
            "xlsx_multisheet_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Limits Torque Limit 12 Nm", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "metrics.xlsx",
        ),
        BenchmarkCase(
            "xlsx_mixed_cell_types_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "InlineNote FormulaResult 84 TRUE", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "cell_types.xlsx",
        ),
        BenchmarkCase(
            "xlsx_formula_without_cached_value_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "PendingFormula SUM 1 2", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "cell_types.xlsx"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "xlsx_comment_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Reviewer approved threshold CellCommentToken", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "cell_types.xlsx"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "xlsx_sparse_cell_coordinates_search",
            lambda: client.get("/api/files/node?kind=normalized&path=sparse.xlsx.md", headers=headers).json(),
            lambda data: "| SparseHeaderA | Column 2 | SparseHeaderC |" in data["content"]
            and "| SparseValueA |  | SparseValueC |" in data["content"],
        ),
        BenchmarkCase(
            "xlsx_hyperlink_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "XlsxLinkBenchmark docs.example.com/spec", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "linked_sheet.xlsx"
            and data["hits"][0]["evidence_type"] == "data"
            and "links" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "xlsx_merged_cell_context_search",
            lambda: client.get("/api/files/node?kind=normalized&path=merged.xlsx.md", headers=headers).json(),
            lambda data: "| MergedHeaderBenchmark | MergedHeaderBenchmark | MergedHeaderBenchmark |" in data["content"]
            and "| Region | Owner | Status |" in data["content"],
        ),
        BenchmarkCase(
            "xlsx_workbook_structure_search",
            lambda: {
                "defined": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "NamedRangeBenchmark ConfigThreshold", "limit": 5},
                ).json(),
                "defined_range": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "NamedBlockBenchmark RangeKeyBenchmark BlockValueBenchmark", "limit": 5},
                ).json(),
                "table": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "TableBenchmarkRecords Status Owner", "limit": 5},
                ).json(),
            },
            lambda data: data["defined"]["hits"][0]["source_path"] == "structure.xlsx"
            and data["defined"]["hits"][0]["span"] == "workbook_structure"
            and data["defined_range"]["hits"][0]["source_path"] == "structure.xlsx"
            and data["defined_range"]["hits"][0]["span"] == "workbook_structure"
            and data["table"]["hits"][0]["source_path"] == "structure.xlsx"
            and data["table"]["hits"][0]["span"] == "workbook_structure",
        ),
        BenchmarkCase(
            "xlsx_hidden_sheet_state_search",
            lambda: {
                "content": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "HiddenSheetBenchmark secret threshold", "limit": 5},
                ).json(),
                "state": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "HiddenBenchmarkConfig state hidden", "limit": 5},
                ).json(),
                "very_hidden": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "VeryHiddenBenchmarkConfig state veryHidden", "limit": 5},
                ).json(),
            },
            lambda data: data["content"]["hits"][0]["source_path"] == "hidden_book.xlsx"
            and "hidden_sheets" in data["content"]["hits"][0]["tags"]
            and data["state"]["hits"][0]["source_path"] == "hidden_book.xlsx"
            and data["state"]["hits"][0]["span"] == "workbook_structure"
            and data["very_hidden"]["hits"][0]["source_path"] == "hidden_book.xlsx"
            and data["very_hidden"]["hits"][0]["span"] == "workbook_structure",
        ),
        BenchmarkCase(
            "xlsx_data_validation_search",
            lambda: {
                "list": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "ValidationBenchmark Approved Rejected Pending", "limit": 5},
                ).json(),
                "range": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "ValidationLimitBenchmark 1 10", "limit": 5},
                ).json(),
            },
            lambda data: data["list"]["hits"][0]["source_path"] == "validated.xlsx"
            and data["list"]["hits"][0]["span"] == "workbook_structure"
            and "data_validations" in data["list"]["hits"][0]["tags"]
            and data["range"]["hits"][0]["source_path"] == "validated.xlsx"
            and data["range"]["hits"][0]["span"] == "workbook_structure",
        ),
        BenchmarkCase(
            "xlsx_pivot_table_search",
            lambda: client.post(
                "/api/search",
                headers=headers,
                json={"query": "PivotBenchmarkSummary RevenuePivotBenchmark Region Status", "limit": 5},
            ).json(),
            lambda data: data["hits"][0]["source_path"] == "pivot_book.xlsx"
            and data["hits"][0]["span"] == "workbook_structure"
            and data["hits"][0]["evidence_type"] == "data"
            and "pivot_tables" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "xlsx_chart_search",
            lambda: client.post(
                "/api/search",
                headers=headers,
                json={"query": "ChartBenchmarkRevenue TrendSeriesBenchmark Q1 Q2", "limit": 5},
            ).json(),
            lambda data: data["hits"][0]["source_path"] == "chart_book.xlsx"
            and data["hits"][0]["span"] == "workbook_structure"
            and data["hits"][0]["evidence_type"] == "data"
            and "charts" in data["hits"][0]["tags"],
        ),
        BenchmarkCase(
            "complex_structured_office_retrieval_matrix",
            lambda: {
                "docx": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "DocxCommentBenchmark installation torque Benchmark Word Reviewer", "limit": 5},
                ).json(),
                "xlsx_range": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "NamedBlockBenchmark RangeKeyBenchmark BlockValueBenchmark", "limit": 5},
                ).json(),
                "pdf_table": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "PdfTableBenchmarkRotor Count Location Shelf-PDF", "limit": 5},
                ).json(),
                "xlsx_chart": client.post(
                    "/api/search",
                    headers=headers,
                    json={"query": "ChartBenchmarkRevenue TrendSeriesBenchmark Q1 Q2", "limit": 5},
                ).json(),
            },
            lambda data: data["docx"]["hits"][0]["span"] == "comments"
            and data["xlsx_range"]["hits"][0]["span"] == "workbook_structure"
            and data["pdf_table"]["hits"][0]["span"] == "tables"
            and data["xlsx_chart"]["hits"][0]["span"] == "workbook_structure"
            and data["docx"]["hits"][0]["source_path"] == "commented_manual.docx"
            and data["xlsx_range"]["hits"][0]["source_path"] == "structure.xlsx"
            and data["pdf_table"]["hits"][0]["source_path"] == "table_spec.pdf"
            and data["xlsx_chart"]["hits"][0]["source_path"] == "chart_book.xlsx",
        ),
        BenchmarkCase(
            "complex_structured_office_chat_multi_tool",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={
                    "message": "DocxCommentBenchmark NamedBlockBenchmark PdfTableBenchmarkRotor ChartBenchmarkRevenue 分别在哪些文件？",
                    "limit": 12,
                },
            ).json(),
            _complex_structured_office_chat_passed,
        ),
        BenchmarkCase(
            "ipynb_markdown_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "NotebookDecisionToken safe rollout", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "analysis.ipynb"
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "ipynb_code_and_output_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "notebook_transform NOTEBOOK_RESULT NotebookOutputToken", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "analysis.ipynb"
            and data["hits"][0]["evidence_type"] == "runtime_code",
        ),
        BenchmarkCase(
            "xlsx_qa_uses_data_citation",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What value does metrics.xlsx list for Active Users?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and any(item["name"] == "read_mentioned_files" for item in data["tool_calls"])
            and _tool_result(data, "rank_evidence")["ranked"][0]["source_path"] == "metrics.xlsx"
            and "42" in data["message"]
            and any(citation["source_path"] == "metrics.xlsx" and citation["evidence_type"] == "data" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "csv_table_sum_qa",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What total Count does inventory.csv list?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "Count total = 10" in data["message"]
            and any(citation["source_path"] == "inventory.csv" and citation["evidence_type"] == "data" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "csv_table_filtered_sum_qa",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What total Count does inventory.csv list for Shelf-A?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "Count total = 8" in data["message"]
            and any(citation["source_path"] == "inventory.csv" and citation["evidence_type"] == "data" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "csv_table_average_qa",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What average Count does inventory.csv list?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "Count average = 5" in data["message"]
            and any(citation["source_path"] == "inventory.csv" and citation["evidence_type"] == "data" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "csv_table_highest_qa",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Which Part has the highest Count in inventory.csv?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "Part = Bearing" in data["message"]
            and "Count = 8" in data["message"]
            and any(citation["source_path"] == "inventory.csv" and citation["evidence_type"] == "data" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "xls_binary_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Legacy Metric Old Users 17", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "legacy.xls"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "csv_table_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Bearing Shelf-A", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "inventory.csv"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "semicolon_csv_table_structure",
            lambda: client.get("/api/files/node?kind=normalized&path=euro_inventory.csv.md", headers=headers).json(),
            lambda data: "Delimiter: `semicolon`" in data["content"]
            and "| Part | Count | Location |" in data["content"]
            and "| EuroBearing | 17 | Shelf-Z |" in data["content"],
        ),
        BenchmarkCase(
            "tsv_table_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "Calibrate QA Done", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "schedule.tsv"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "tsv_table_row_count_qa",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "How many tasks in schedule.tsv have Status Done?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "matching rows = 1" in data["message"]
            and any(citation["source_path"] == "schedule.tsv" and citation["evidence_type"] == "data" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "zip_archive_entry_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "ArchiveWeeklyToken", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"].startswith("reports/week_01.md:")
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "zip_archive_config_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "models.answer.name archive-model", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"].startswith("config/settings.yaml:")
            and data["hits"][0]["evidence_type"] == "config",
        ),
        BenchmarkCase(
            "zip_embedded_jsonl_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "ArchiveJsonlBenchmark latency_ms 73", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"] == "logs/events.ndjson:record:2"
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "zip_embedded_csv_table_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "ArchiveEuroBearing Shelf-Q", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"].startswith("tables/euro.csv:")
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "zip_embedded_csv_table_qa",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "What Location does ArchiveEuroBearing list?", "limit": 8},
            ).json(),
            lambda data: data["action"] == "answer"
            and "Location = Shelf-Q" in data["message"]
            and any(citation["source_path"] == "archive_bundle.zip" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "zip_embedded_docx_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "EmbeddedArchiveDocToken monthly", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"].startswith("embedded/docs/embedded_manual.docx:")
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "zip_embedded_xlsx_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "EmbeddedArchiveExcelToken 128", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"].startswith("embedded/sheets/embedded_metrics.xlsx:")
            and data["hits"][0]["evidence_type"] == "data",
        ),
        BenchmarkCase(
            "zip_embedded_pdf_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "EmbeddedArchivePdfToken pressure", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "archive_bundle.zip"
            and data["hits"][0]["span"].startswith("embedded/pdfs/embedded_spec.pdf:P1")
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "zip_nested_archive_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "NestedArchiveBenchmarkToken recursive", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "nested_archive_bundle.zip"
            and data["hits"][0]["span"].startswith("packs/middle.zip:inner/deeper.zip:deep/final.md:")
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "tar_gz_archive_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "TarArchiveBenchmarkToken compressed tar", "limit": 5}).json(),
            lambda data: data["hits"][0]["source_path"] == "ops_bundle.tar.gz"
            and data["hits"][0]["span"].startswith("docs/ops.md:")
            and data["hits"][0]["evidence_type"] == "doc",
        ),
        BenchmarkCase(
            "native_chat",
            lambda: client.post("/api/chat", headers=headers, json={"message": "你好", "limit": 5}).json(),
            lambda data: data["action"] == "conversation" and not data["result"]["citations"],
        ),
        BenchmarkCase(
            "generic_count",
            lambda: client.post("/api/chat", headers=headers, json={"message": "我一共有几份巡检报告", "limit": 10}).json(),
            lambda data: data["action"] == "answer"
            and " 3 " in data["message"]
            and any(item["name"] == "project_map" for item in data["tool_calls"])
            and any(item["name"] == "list_candidate_files" for item in data["tool_calls"])
            and any(item["name"] == "aggregate_evidence" for item in data["tool_calls"]),
        ),
        BenchmarkCase(
            "weekly_report_count_inside_single_file",
            lambda: client.post("/api/chat", headers=headers, json={"message": "我一共有几周的周报？", "limit": 10}).json(),
            lambda data: data["action"] == "answer"
            and _tool_result(data, "aggregate_evidence")["mode"] == "count_distinct_week_marker"
            and _tool_result(data, "aggregate_evidence")["count"] == 3
            and " 3 周" in data["message"]
            and any(item.get("source_path") == "weekly_report.md" for item in _tool_result(data, "aggregate_evidence")["items"])
            and any(citation["source_path"] == "weekly_report.md" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "save_query_expansion_knowledge",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "以后把 夹爪 当作 gripper 搜索", "limit": 5},
            ).json(),
            lambda data: data["action"] == "save_knowledge"
            and data["result"]["path"] == "_agent_workspace/knowledge/query_expansions.json"
            and any(item["name"] == "save_query_expansion" for item in data["tool_calls"]),
        ),
        BenchmarkCase(
            "query_expansion_knowledge_search",
            lambda: client.post("/api/chat", headers=headers, json={"message": "夹爪控制在哪里？", "limit": 8}).json(),
            lambda data: data["action"] == "answer"
            and "gripper" in " ".join(_tool_result(data, "expand_queries")["queries"]).casefold()
            and any(citation["source_path"] == "src/robot/gripper.py" for citation in data["result"]["citations"]),
        ),
        BenchmarkCase(
            "save_memory",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "记住 IMU 安装方向要优先检查线缆朝向", "limit": 5},
            ).json(),
            lambda data: data["action"] == "save_memory",
        ),
        BenchmarkCase(
            "memory_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "线缆朝向", "limit": 5}).json(),
            lambda data: data["count"] >= 1 and data["hits"][0]["evidence_type"] == "memory",
        ),
        BenchmarkCase(
            "secret_save",
            lambda: client.post(
                "/api/chat",
                headers=headers,
                json={"message": "帮我记一下 benchmark apikey 是 " + "sk-" + "benchmark123456", "limit": 5},
            ).json(),
            lambda data: data["action"] == "save_secret",
        ),
        BenchmarkCase(
            "secret_not_indexed",
            lambda: client.post("/api/search", headers=headers, json={"query": "benchmark123456", "limit": 5}).json(),
            lambda data: data["count"] == 0,
        ),
        BenchmarkCase(
            "upload_text",
            lambda: post_upload("wiring.txt", "上传资料：红线接 VIN，黑线接 GND。".encode("utf-8"), ["benchmark"]),
            lambda data: data["source_path"].startswith("_agent_workspace/uploads/originals/"),
        ),
        BenchmarkCase(
            "uploaded_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "红线 VIN", "limit": 5}).json(),
            lambda data: data["count"] >= 1 and data["hits"][0]["source_path"].startswith("_agent_workspace/uploads/"),
        ),
        BenchmarkCase(
            "inspect",
            lambda: client.get("/api/inspect?path=driver.py", headers=headers).json(),
            lambda data: data["manifest"]["source_path"] == "driver.py" and data["attributes"]["chunks"],
        ),
        BenchmarkCase(
            "source_readonly",
            lambda: client.put(
                "/api/files/node",
                headers=headers,
                json={"kind": "source", "path": "driver.py", "content": "bad"},
            ),
            lambda response: response.status_code == 403,
        ),
        BenchmarkCase(
            "normalized_edit",
            lambda: client.put(
                "/api/files/node",
                headers=headers,
                json={"kind": "normalized", "path": "driver.py.md", "content": "# Edited\n"},
            ),
            lambda response: response.status_code == 200,
        ),
        BenchmarkCase(
            "path_escape_rejected",
            lambda: client.get("/api/files/node?kind=normalized&path=../outside.txt", headers=headers),
            lambda response: response.status_code == 400,
        ),
        BenchmarkCase(
            "video_upload_import",
            lambda: post_upload("clip.mp4", b"fake video bytes", ["video", "benchmark"]),
            lambda data: data["status"] == "pending" and "video" in data["tags"],
        ),
        BenchmarkCase(
            "normalized_artifact_integrity",
            lambda: _artifact_integrity(client, headers),
            lambda data: data["ok"] is True,
        ),
        BenchmarkCase(
            "video_searchable_without_llm",
            lambda: client.post("/api/search", headers=headers, json={"query": "clip mp4 video", "limit": 5}).json(),
            lambda data: data["count"] >= 1 and data["hits"][0]["evidence_type"] == "media",
        ),
        BenchmarkCase(
            "real_video_llm_frame_sampling_search",
            lambda: client.post("/api/search", headers=headers, json={"query": "RealVideoBenchmarkToken sampled frames", "limit": 5}).json(),
            lambda data: data["count"] >= 1
            and data["hits"][0]["source_path"] == "real_walkthrough.mp4"
            and data["hits"][0]["evidence_type"] == "media",
        ),
        BenchmarkCase(
            "real_video_llm_frame_sampling_inspect",
            lambda: client.get("/api/inspect?path=real_walkthrough.mp4", headers=headers).json(),
            lambda data: data["manifest"]["status"] == "active"
            and data["attributes"]["segments"]
            and [item["time"] for item in data["attributes"]["segments"]] == ["0s", "5s", "10s"]
            and "sample_interval:5s" in data["attributes"]["tags"]
            and "sampled_frames:3" in data["attributes"]["tags"],
        ),
        BenchmarkCase(
            "deleted_source_file_is_pruned_from_index",
            stale_source_cleanup_case,
            lambda data: data["before"]["count"] >= 1 and data["after"]["count"] == 0,
        ),
    ]


def _tool_result(data: dict[str, Any], name: str) -> dict[str, Any]:
    for item in data.get("tool_calls", []):
        if item.get("name") == name and isinstance(item.get("result"), dict):
            return item["result"]
    return {}


def _complex_structured_office_chat_passed(data: dict[str, Any]) -> bool:
    tool_calls = data.get("tool_calls") or data.get("result", {}).get("tool_calls") or []
    result = data.get("result") if isinstance(data.get("result"), dict) else {}
    citations = result.get("citations") or []
    hits = result.get("hits") or data.get("hits") or []
    evidence_paths = {
        item.get("source_path")
        for item in [*citations, *hits]
        if isinstance(item, dict) and item.get("source_path")
    }
    required_paths = {
        "commented_manual.docx",
        "structure.xlsx",
        "table_spec.pdf",
        "chart_book.xlsx",
    }
    tool_names = [item.get("name") for item in tool_calls if isinstance(item, dict)]
    return (
        data.get("action") == "answer"
        and tool_names.count("retrieve") >= 4
        and "rank_evidence" in tool_names
        and "verify_evidence" in tool_names
        and "read_evidence" in tool_names
        and required_paths.issubset(evidence_paths)
    )


def _artifact_integrity(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def inspect(path: str) -> dict[str, Any]:
        return client.get(f"/api/inspect?path={path}", headers=headers).json()

    def record(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    required = {
        "driver.py": {"evidence": "runtime_code", "tags_any": ["py", "send_torque"]},
        ".env.example": {"evidence": "config", "tags_any": ["env", "DOTFILE_BENCHMARK_TOKEN"]},
        "ops_plan.md": {"evidence": "doc", "tags_any": ["markdown", "front_matter", "tasks", "links"]},
        "src/robot/widget.ts": {"evidence": "runtime_code", "tags_any": ["ts", "WidgetConfig", "buildWidget"]},
        "src/robot/safety.rs": {"evidence": "runtime_code", "tags_any": ["rs", "SafetyGate", "compute_limit"]},
        "src/robot/init.lua": {"evidence": "runtime_code", "tags_any": ["lua", "boot_agent"]},
        "manual.docx": {"evidence": "doc", "tags_any": ["docx", "table", "header", "footnote", "comment"]},
        "linked_manual.docx": {"evidence": "doc", "tags_any": ["docx", "links"]},
        "alt_manual.docx": {"evidence": "doc", "tags_any": ["docx", "alt_text"]},
        "legacy_notes.rtf": {"evidence": "doc", "tags_any": ["rtf", "document"]},
        "old_manual.doc": {"evidence": "doc", "tags_any": ["doc", "legacy_word"]},
        "torque_spec.pdf": {"evidence": "doc", "tags_any": ["pdf", "pages:2"]},
        "linked_spec.pdf": {"evidence": "doc", "tags_any": ["pdf", "links"]},
        "catalog_spec.pdf": {"evidence": "doc", "tags_any": ["pdf", "metadata", "outline"]},
        "scanned_ticket.pdf": {"evidence": "doc", "tags_any": ["pdf", "visual_pdf", "llm_normalized", "ocr"]},
        "installation.png": {"evidence": "media", "tags_any": ["image", "ocr", "imu", "llm_normalized"]},
        "real_walkthrough.mp4": {"evidence": "media", "tags_any": ["video", "llm_normalized", "real_video", "sample_interval:5s", "sampled_frames:3"]},
        "walkthrough.srt": {"evidence": "media", "tags_any": ["subtitle", "transcript", "segments:2"]},
        "demo_captions.vtt": {"evidence": "media", "tags_any": ["subtitle", "transcript", "segments:1"]},
        "web_export.html": {"evidence": "doc", "tags_any": ["html", "document", "table", "links"]},
        "roadmap.pptx": {"evidence": "doc", "tags_any": ["pptx", "presentation", "slides:1", "notes", "table"]},
        "linked_deck.pptx": {"evidence": "doc", "tags_any": ["pptx", "links"]},
        "alt_deck.pptx": {"evidence": "doc", "tags_any": ["pptx", "alt_text"]},
        "metrics.xlsx": {"evidence": "data", "tags_any": ["xlsx", "Metrics", "Limits"]},
        "cell_types.xlsx": {"evidence": "data", "tags_any": ["xlsx", "CellTypes", "comment"]},
        "sparse.xlsx": {"evidence": "data", "tags_any": ["xlsx", "Sparse"]},
        "linked_sheet.xlsx": {"evidence": "data", "tags_any": ["xlsx", "links"]},
        "alt_sheet.xlsx": {"evidence": "data", "tags_any": ["xlsx", "alt_text"]},
        "merged.xlsx": {"evidence": "data", "tags_any": ["xlsx", "Merged"]},
        "structure.xlsx": {"evidence": "data", "tags_any": ["xlsx", "defined_names", "tables"]},
        "analysis.ipynb": {"evidence": "runtime_code", "tags_any": ["ipynb", "notebook", "notebook_transform", "outputs"]},
        "legacy.xls": {"evidence": "data", "tags_any": ["xls", "spreadsheet", "Legacy"]},
        "inventory.csv": {"evidence": "data", "tags_any": ["csv", "table", "Part"]},
        "schedule.tsv": {"evidence": "data", "tags_any": ["tsv", "table", "Task"]},
        "archive_bundle.zip": {"evidence": "doc", "tags_any": ["zip", "archive", "ArchiveWeeklyToken", "models.answer.name"]},
        "docs/large_manual.md": {"evidence": "doc", "tags_any": ["md"]},
        "docs/minified.json": {"evidence": "config", "tags_any": ["json"]},
    }
    for path, expectation in required.items():
        data = inspect(path)
        manifest = data.get("manifest") or {}
        attrs = data.get("attributes") or {}
        chunks = attrs.get("chunks") or []
        chunk_ids = [chunk.get("chunk_id") for chunk in chunks]
        tags = set(attrs.get("tags") or [])
        record(f"{path}:manifest_attrs_match", manifest.get("chunk_ids") == chunk_ids and bool(chunks))
        record(f"{path}:evidence_type", any(chunk.get("evidence_type") == expectation["evidence"] for chunk in chunks))
        record(f"{path}:tags", set(expectation["tags_any"]).intersection(tags), sorted(tags)[:12])
        record(f"{path}:normalized_exists", bool(manifest.get("normalized_path")) and bool(manifest.get("attributes_path")))

    pdf = inspect("torque_spec.pdf")
    pdf_spans = {chunk.get("span") for chunk in (pdf.get("attributes") or {}).get("chunks", [])}
    record("pdf:page_spans", {"P1", "P2"}.issubset(pdf_spans), sorted(pdf_spans))

    control = inspect("src/robot/control.py")
    control_details = (control.get("attributes") or {}).get("symbol_details", [])
    record(
        "symbols:code_line_details",
        any(item.get("name") == "apply_safety_limit" and item.get("kind") == "function" and item.get("line") == 3 for item in control_details),
        control_details,
    )
    config = inspect("config.yaml")
    config_details = (config.get("attributes") or {}).get("symbol_details", [])
    record(
        "symbols:config_line_details",
        any(item.get("name") == "can_port" and item.get("kind") == "config_key" and item.get("line") == 2 for item in config_details),
        config_details,
    )

    memory_response = client.get("/api/memory", headers=headers).json()
    memory_items = memory_response.get("items", []) if isinstance(memory_response, dict) else memory_response
    memory_path = (memory_items[0] or {}).get("path") if memory_items else ""
    if memory_path:
        memory = inspect(memory_path)
        memory_attrs = memory.get("attributes") or {}
        record("memory:inspectable", memory.get("manifest", {}).get("source_path", "").startswith("_agent_workspace/memory/"))
        record("memory:evidence_type", any(chunk.get("evidence_type") == "memory" for chunk in memory_attrs.get("chunks", [])))
    else:
        record("memory:inspectable", False, "no memory items")

    video_search = client.post("/api/search", headers=headers, json={"query": "clip mp4 video", "limit": 5}).json()
    video_path = ((video_search.get("hits") or [{}])[0]).get("source_path", "")
    if video_path:
        video = inspect(video_path)
        video_attrs = video.get("attributes") or {}
        record("video:inspectable", video.get("manifest", {}).get("file_type") == "mp4")
        record("video:media_chunk", any(chunk.get("evidence_type") == "media" for chunk in video_attrs.get("chunks", [])))
        record("video:tags", "video" in set(video_attrs.get("tags") or []), video_attrs.get("tags"))
    else:
        record("video:inspectable", False, "no video hit")

    real_video = inspect("real_walkthrough.mp4")
    real_video_attrs = real_video.get("attributes") or {}
    real_segments = real_video_attrs.get("segments") or []
    record("real_video:sampled_three_frames", [item.get("time") for item in real_segments] == ["0s", "5s", "10s"], real_segments)
    record(
        "real_video:sample_tags",
        {"sample_interval:5s", "sampled_frames:3"}.issubset(set(real_video_attrs.get("tags") or [])),
        real_video_attrs.get("tags"),
    )

    return {"ok": all(item["passed"] for item in checks), "checks": checks}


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
        f'<w:comment w:id="0" w:author="{html.escape(author)}" w:initials="BR" w:date="2026-06-01T08:00:00Z">'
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
    object_ids = [1, 2, *sum(([page_id, content_id] for page_id, content_id in zip(page_ids, content_ids)), []), font_id]
    object_offsets = dict(zip(object_ids, offsets[1:]))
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
            "/Subject": "Searchable metadata and outline benchmark",
            "/Keywords": "PdfMetaBenchmark PdfOutlineBenchmark",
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


def _write_minimal_xlsx(path: Path, sheets: dict[str, list[list[str]]], *, metadata: dict[str, str] | None = None) -> None:
    shared = [value for rows in sheets.values() for row in rows for value in row]
    shared_items = "".join(f"<si><t>{html.escape(value)}</t></si>" for value in shared)
    shared_index = 0
    worksheet_xml: list[str] = []
    for rows in sheets.values():
        row_xml = []
        for row_index, row in enumerate(rows, start=1):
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
  <c r="A1" t="inlineStr"><is><t>MergedHeaderBenchmark</t></is></c>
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


def _write_xlsx_with_defined_name_and_table(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<definedNames>
<definedName name="NamedRangeBenchmark">Data!$B$2</definedName>
<definedName name="NamedBlockBenchmark">Data!$A$40:$B$41</definedName>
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
<row r="40"><c r="A40" t="inlineStr"><is><t>RangeKeyBenchmark</t></is></c><c r="B40" t="inlineStr"><is><t>BlockValueBenchmark</t></is></c></row>
<row r="41"><c r="A41" t="inlineStr"><is><t>RangeTailBenchmark</t></is></c><c r="B41" t="inlineStr"><is><t>BlockTailValue</t></is></c></row>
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
            """<table xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" id="1" name="TableBenchmarkRecords" displayName="TableBenchmarkRecords" ref="A1:B2">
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
  <sheet name="HiddenBenchmarkConfig" sheetId="2" state="hidden" r:id="rId2"/>
  <sheet name="VeryHiddenBenchmarkConfig" sheetId="3" state="veryHidden" r:id="rId3"/>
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
<row r="1"><c r="A1" t="inlineStr"><is><t>HiddenSheetBenchmark</t></is></c><c r="B1" t="inlineStr"><is><t>secret threshold</t></is></c></row>
</sheetData></worksheet>""",
        )
        archive.writestr(
            "xl/worksheets/sheet3.xml",
            """<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>VeryHiddenSheetBenchmark</t></is></c><c r="B1" t="inlineStr"><is><t>audit flag</t></is></c></row>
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
    <formula1>"ValidationBenchmark,Approved,Rejected,Pending"</formula1>
  </dataValidation>
  <dataValidation type="whole" operator="between" sqref="B2:B20" errorTitle="Range error" error="ValidationLimitBenchmark must be between 1 and 10">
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
<row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Status</t></is></c><c r="C1" t="inlineStr"><is><t>RevenuePivotBenchmark</t></is></c></row>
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
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" name="PivotBenchmarkSummary" cacheId="1" dataCaption="Values">
<location ref="A3:C9" firstHeaderRow="1" firstDataRow="2" firstDataCol="1"/>
<pivotFields count="3"><pivotField name="Region"/><pivotField name="Status"/><pivotField name="RevenuePivotBenchmark"/></pivotFields>
<rowFields count="1"><field x="0"/></rowFields>
<colFields count="1"><field x="1"/></colFields>
<dataFields count="1"><dataField name="Sum of RevenuePivotBenchmark" fld="2" subtotal="sum"/></dataFields>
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
<row r="1"><c r="A1" t="inlineStr"><is><t>Quarter</t></is></c><c r="B1" t="inlineStr"><is><t>TrendSeriesBenchmark</t></is></c></row>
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
<c:chart><c:title><c:tx><c:rich><a:p><a:r><a:t>ChartBenchmarkRevenue</a:t></a:r></a:p></c:rich></c:tx></c:title>
<c:plotArea><c:lineChart><c:ser>
<c:tx><c:v>TrendSeriesBenchmark</c:v></c:tx>
<c:cat><c:strCache><c:pt idx="0"><c:v>Q1</c:v></c:pt><c:pt idx="1"><c:v>Q2</c:v></c:pt></c:strCache></c:cat>
<c:val><c:numCache><c:pt idx="0"><c:v>10</c:v></c:pt><c:pt idx="1"><c:v>18</c:v></c:pt></c:numCache></c:val>
</c:ser></c:lineChart></c:plotArea></c:chart></c:chartSpace>""",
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


def _write_real_test_video(path: Path, *, duration_seconds: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for real video benchmark coverage")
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


def _write_fake_legacy_doc(path: Path, text: str) -> None:
    ole_header = bytes.fromhex("d0cf11e0a1b11ae1")
    path.write_bytes(ole_header + b"\x00" * 64 + text.encode("utf-16le") + b"\x00" * 16)


def _write_minimal_png(path: Path) -> None:
    path.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
            "0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082"
        )
    )
