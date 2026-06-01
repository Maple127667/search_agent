from __future__ import annotations

from pathlib import Path
import json
import sqlite3
import zipfile

from search_agent.indexer import build_index, inspect_path
from search_agent.cli import main
from search_agent.normalizer import SyncOptions, sync_tree
from search_agent.retrieval import ask, retrieve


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


def test_sync_normalizes_text_code_image_video_and_spreadsheet(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "robot.py").write_text("import os\n\ndef apply_action(cmd):\n    return cmd\n", encoding="utf-8")
    _write_minimal_png(source / "imu.png")
    _write_minimal_xlsx(source / "parts.xlsx", [["Name", "Count"], ["Bolt", "4"]])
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

    assert result.manifest_count == 4
    assert (normalized / "robot.py.md").exists()
    assert (normalized / "imu.png.md").exists()
    assert (normalized / "demo.mp4.md").exists()
    assert (normalized / "parts.xlsx.md").exists()
    assert (normalized / "index.sqlite").exists()
    assert calls == {"interval_seconds": 5, "max_frames": 60, "max_duration_seconds": 600}

    image_attrs = json.loads((normalized / "attributes" / "imu.png.attributes.json").read_text(encoding="utf-8"))
    video_attrs = json.loads((normalized / "attributes" / "demo.mp4.attributes.json").read_text(encoding="utf-8"))
    code_attrs = json.loads((normalized / "attributes" / "robot.py.attributes.json").read_text(encoding="utf-8"))

    assert image_attrs["ocr"] == "IMU FRONT"
    assert "IMU" in image_attrs["tags"]
    assert video_attrs["segments"][0]["description"]
    assert "apply_action" in code_attrs["symbols"]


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


def _write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    shared = [value for row in rows for value in row]
    shared_items = "".join(f"<si><t>{value}</t></si>" for value in shared)
    row_xml = []
    shared_index = 0
    for row_index, row in enumerate(rows, start=1):
        cells = []
        for column_index, _value in enumerate(row):
            ref = f"{chr(ord('A') + column_index)}{row_index}"
            cells.append(f'<c r="{ref}" t="s"><v>{shared_index}</v></c>')
            shared_index += 1
        row_xml.append(f'<row r="{row_index}">{"".join(cells)}</row>')

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            """<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Sheet" sheetId="1" r:id="rId1"/></sheets></workbook>""",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>""",
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{shared_items}</sst>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{"".join(row_xml)}</sheetData></worksheet>',
        )
