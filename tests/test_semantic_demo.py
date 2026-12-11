"""Unit tests for the semantic_demo.py CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import semantic_demo

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS = REPO_ROOT / "metrics.json"


def test_local_input_prints_description(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["semantic_demo.py", "--input", str(METRICS), "--series", "0"],
    )
    semantic_demo.main()
    out = capsys.readouterr().out
    assert "=== 指标 ===" in out
    assert "=== 语义描述 ===" in out


def test_json_out_written(monkeypatch, tmp_path, capsys):
    out_json = tmp_path / "result.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "semantic_demo.py",
            "--input",
            str(METRICS),
            "--series",
            "0",
            "--json-out",
            str(out_json),
        ],
    )
    semantic_demo.main()
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "segments" in payload
    assert payload["point_count"] > 0
    assert "已写入" in capsys.readouterr().out


def test_prom_url_path_uses_fetch(monkeypatch, capsys, matrix_payload):
    captured = {}

    def fake_fetch(base_url, query, start, end, step):
        captured["args"] = (base_url, query, start, end, step)
        return matrix_payload["data"]["result"]

    monkeypatch.setattr(semantic_demo, "fetch_matrix_range", fake_fetch)
    monkeypatch.setattr(
        "sys.argv",
        [
            "semantic_demo.py",
            "--prom-url",
            "https://prom.example.com",
            "--query",
            "up",
            "--series",
            "0",
        ],
    )
    semantic_demo.main()
    assert captured["args"][0] == "https://prom.example.com"
    assert captured["args"][1] == "up"
    assert "=== 语义描述 ===" in capsys.readouterr().out


def test_exits_on_empty_series(monkeypatch, tmp_path):
    payload = {"status": "success", "data": {"resultType": "matrix", "result": []}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["semantic_demo.py", "--input", str(path)])
    with pytest.raises(SystemExit):
        semantic_demo.main()


def test_exits_on_out_of_range_series(monkeypatch, tmp_path):
    payload = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [{"metric": {}, "values": [[0, "1"]]}],
        },
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv", ["semantic_demo.py", "--input", str(path), "--series", "9"]
    )
    with pytest.raises(SystemExit):
        semantic_demo.main()
