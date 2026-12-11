"""Unit tests for plot_lttb_compare (rendered with the Agg backend)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from plot_lttb_compare import (
    apply_grafana_fonts,
    plot_grafana_compare,
    unix_seconds_to_matplotlib_dates,
)


def _sample_series():
    times = np.arange(0, 20, dtype=np.float64) + 1_700_000_000
    original = np.column_stack([times, np.sin(times / 3.0)])
    lttb = original[::4]
    return original, lttb


def test_unix_seconds_to_matplotlib_dates_monotonic():
    seconds = np.array([1_700_000_000, 1_700_000_060, 1_700_000_120], dtype=np.float64)
    result = unix_seconds_to_matplotlib_dates(seconds)
    assert result.shape == (3,)
    assert result[0] < result[1] < result[2]


def test_apply_grafana_fonts_sets_rcparams():
    apply_grafana_fonts()
    assert "DejaVu Sans" in plt.rcParams["font.sans-serif"]
    assert plt.rcParams["axes.unicode_minus"] is False


@pytest.mark.parametrize("layout", ["overlay", "stack"])
def test_plot_grafana_compare_writes_png(tmp_path, layout):
    original, lttb = _sample_series()
    output = tmp_path / f"out_{layout}.png"
    before = len(plt.get_fignums())
    plot_grafana_compare(original, lttb, output, "{job=\"api\"}", False, layout)
    assert output.exists()
    assert output.stat().st_size > 0
    # Figure is closed to avoid leaking state across renders.
    assert len(plt.get_fignums()) == before


@pytest.mark.parametrize("layout", ["overlay", "stack"])
def test_plot_grafana_compare_handles_empty_series(tmp_path, layout):
    empty = np.zeros((0, 2), dtype=np.float64)
    output = tmp_path / f"empty_{layout}.png"
    plot_grafana_compare(empty, empty, output, "empty", False, layout)
    assert output.exists()
