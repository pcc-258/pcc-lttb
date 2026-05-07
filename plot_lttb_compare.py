"""
Grafana 风格 LTTB 对比图：仅依赖 matplotlib，与语义模块无关。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.dates import DateFormatter


def unix_seconds_to_matplotlib_dates(seconds_array: np.ndarray) -> np.ndarray:
    datetimes = [
        datetime.fromtimestamp(float(seconds), tz=timezone.utc)
        for seconds in seconds_array
    ]
    return mdates.date2num(datetimes)


def apply_grafana_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti SC",
        "Hiragino Sans GB",
        "Arial Unicode MS",
        "Helvetica Neue",
        "Arial",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _style_time_axis(axis, text_color: str, grid_color: str) -> None:
    axis.xaxis.set_major_formatter(DateFormatter("%H:%M:%S", tz=timezone.utc))
    axis.xaxis.set_major_locator(mdates.AutoDateLocator())
    axis.grid(True, color=grid_color, linestyle="-", linewidth=0.6, alpha=0.85)
    axis.tick_params(colors=text_color)
    for spine in axis.spines.values():
        spine.set_color(grid_color)


def plot_grafana_compare(
    points_original: np.ndarray,
    points_lttb: np.ndarray,
    output_path: Path,
    title_suffix: str,
    show_window: bool,
    layout: str,
) -> None:
    apply_grafana_fonts()

    background = "#0f1115"
    grid_color = "#2a2f36"
    text_color = "#d8dee9"
    line_original = "#5794f2"
    line_lttb = "#73bf69"
    marker_color = "#ff9830"

    value_min = float("inf")
    value_max = float("-inf")
    for series in (points_original, points_lttb):
        if series.shape[0] > 0:
            value_min = min(value_min, float(np.min(series[:, 1])))
            value_max = max(value_max, float(np.max(series[:, 1])))
    if value_min == float("inf"):
        value_min, value_max = 0.0, 1.0
    pad = (value_max - value_min) * 0.06 or 0.1
    y_lim = (value_min - pad, value_max + pad)

    if layout == "stack":
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(14, 8),
            facecolor=background,
            sharex=True,
            layout="constrained",
            gridspec_kw={"height_ratios": [1, 1]},
        )
        for axis in axes:
            axis.set_facecolor(background)
        axis_top, axis_bottom = axes[0], axes[1]

        if points_original.shape[0] > 0:
            time_original = unix_seconds_to_matplotlib_dates(points_original[:, 0])
            axis_top.plot(
                time_original,
                points_original[:, 1],
                color=line_original,
                linewidth=1.1,
                alpha=0.9,
                label=f"原始 ({points_original.shape[0]} 点)",
            )
        axis_top.set_ylim(y_lim)
        axis_top.set_ylabel("值", color=text_color, fontsize=10)
        axis_top.legend(
            loc="upper left",
            framealpha=0.92,
            facecolor="#1e2026",
            edgecolor=grid_color,
            labelcolor=text_color,
        )
        axis_top.set_title(
            title_suffix,
            color=text_color,
            fontsize=11,
            pad=8,
            loc="left",
        )
        _style_time_axis(axis_top, text_color, grid_color)

        if points_lttb.shape[0] > 0:
            time_lttb = unix_seconds_to_matplotlib_dates(points_lttb[:, 0])
            axis_bottom.plot(
                time_lttb,
                points_lttb[:, 1],
                color=line_lttb,
                linewidth=2.0,
                label=f"LTTB ({points_lttb.shape[0]} 点)",
            )
            axis_bottom.scatter(
                time_lttb,
                points_lttb[:, 1],
                color=marker_color,
                s=20,
                zorder=4,
                edgecolors=background,
                linewidths=0.6,
            )
        axis_bottom.set_ylim(y_lim)
        axis_bottom.set_ylabel("值", color=text_color, fontsize=10)
        axis_bottom.set_xlabel("时间 (UTC)", color=text_color, fontsize=10)
        axis_bottom.legend(
            loc="upper left",
            framealpha=0.92,
            facecolor="#1e2026",
            edgecolor=grid_color,
            labelcolor=text_color,
        )
        _style_time_axis(axis_bottom, text_color, grid_color)
        fig.autofmt_xdate(rotation=12)
    else:
        fig, axis = plt.subplots(figsize=(14, 6), facecolor=background)
        axis.set_facecolor(background)

        if points_original.shape[0] > 0:
            time_original = unix_seconds_to_matplotlib_dates(points_original[:, 0])
            axis.plot(
                time_original,
                points_original[:, 1],
                color=line_original,
                linewidth=1.0,
                alpha=0.45,
                label=f"原始 ({points_original.shape[0]} 点)",
                zorder=1,
            )

        if points_lttb.shape[0] > 0:
            time_lttb = unix_seconds_to_matplotlib_dates(points_lttb[:, 0])
            axis.plot(
                time_lttb,
                points_lttb[:, 1],
                color=line_lttb,
                linewidth=2.0,
                label=f"LTTB ({points_lttb.shape[0]} 点)",
                zorder=3,
            )
            axis.scatter(
                time_lttb,
                points_lttb[:, 1],
                color=marker_color,
                s=18,
                zorder=4,
                edgecolors=background,
                linewidths=0.6,
            )

        axis.set_title(title_suffix, color=text_color, fontsize=11, pad=12, loc="left")
        axis.legend(
            loc="upper left",
            framealpha=0.92,
            facecolor="#1e2026",
            edgecolor=grid_color,
            labelcolor=text_color,
        )
        _style_time_axis(axis, text_color, grid_color)
        fig.autofmt_xdate()
        axis.set_xlabel("时间 (UTC)", color=text_color, fontsize=10)
        axis.set_ylabel("值", color=text_color, fontsize=10)
        fig.tight_layout()

    fig.savefig(output_path, dpi=160, facecolor=background, edgecolor="none")
    if show_window:
        plt.show()
    plt.close(fig)
