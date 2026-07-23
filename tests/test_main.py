"""Unit tests for the main.py CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import main

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS = REPO_ROOT / "metrics.json"


@pytest.fixture
def captured_plot(monkeypatch):
    """Replace the real matplotlib rendering with a recorder."""
    calls = {}

    def fake_plot(original, lttb, output, title, show, layout):
        calls["original"] = original
        calls["lttb"] = lttb
        calls["output"] = output
        calls["title"] = title
        calls["layout"] = layout

    monkeypatch.setattr(main, "plot_grafana_compare", fake_plot)
    return calls


def test_main_runs_on_real_metrics(monkeypatch, captured_plot, tmp_path, capsys):
    out = tmp_path / "compare.png"
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--input",
            str(METRICS),
            "--series",
            "0",
            "--n-out",
            "50",
            "--output",
            str(out),
            "--layout",
            "stack",
        ],
    )
    main.main()

    assert captured_plot["layout"] == "stack"
    assert captured_plot["lttb"].shape[0] == 50
    assert captured_plot["original"].shape[0] > 50
    printed = capsys.readouterr().out
    assert "已保存" in printed


def _write_payload(tmp_path, result):
    payload = {"status": "success", "data": {"resultType": "matrix", "result": result}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_main_exits_on_empty_result(monkeypatch, captured_plot, tmp_path):
    path = _write_payload(tmp_path, [])
    monkeypatch.setattr("sys.argv", ["main.py", "--input", str(path)])
    with pytest.raises(SystemExit):
        main.main()


def test_main_exits_on_out_of_range_series(monkeypatch, captured_plot, tmp_path):
    path = _write_payload(tmp_path, [{"metric": {}, "values": [[0, "1"]]}])
    monkeypatch.setattr(
        "sys.argv", ["main.py", "--input", str(path), "--series", "9"]
    )
    with pytest.raises(SystemExit):
        main.main()


def test_main_truncates_long_title(monkeypatch, captured_plot, tmp_path):
    labels = {f"label_{i}": "x" * 20 for i in range(20)}
    path = _write_payload(
        tmp_path, [{"metric": labels, "values": [[0, "1"], [1, "2"], [2, "3"]]}]
    )
    monkeypatch.setattr("sys.argv", ["main.py", "--input", str(path)])
    main.main()
    assert len(captured_plot["title"]) == 180
    assert captured_plot["title"].endswith("...")
