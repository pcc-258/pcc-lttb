"""
时序语义化：用现成库做变点分段 + 模板生成中文描述；不依赖 LTTB 或 Prometheus。
输入仅为 (n,2) 的 numpy 点列。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import ruptures as rpt


@dataclass(frozen=True)
class ValueSegment:
    start_index: int
    end_index: int


def _format_utc_seconds(seconds: float) -> str:
    return datetime.fromtimestamp(float(seconds), tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def _format_duration_human(total_seconds: float) -> str:
    if total_seconds < 0:
        total_seconds = 0.0
    if total_seconds < 60:
        return f"{total_seconds:.0f} 秒"
    minutes, sec = divmod(int(round(total_seconds)), 60)
    if minutes < 60:
        if sec == 0:
            return f"{minutes} 分钟"
        return f"{minutes} 分 {sec} 秒"
    hours, minutes = divmod(minutes, 60)
    if minutes == 0 and sec == 0:
        return f"{hours} 小时"
    return f"{hours} 小时 {minutes} 分"


def _smart_float(value: float) -> str:
    ax = abs(value)
    if ax >= 1000 or (ax > 0 and ax < 1e-3):
        return f"{value:.6g}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _value_range(points: np.ndarray) -> float:
    if points.shape[0] == 0:
        return 1.0
    span = float(np.ptp(points[:, 1]))
    return span if span > 0 else 1.0


def segments_from_ruptures(
    points: np.ndarray,
    penalty: float | None = None,
    min_segment_size: int = 2,
) -> list[ValueSegment]:
    """
    使用 ruptures 的 PELT（l2）在数值序列上找变点，再转为闭区间段索引。
    predict 返回的 breakpoints 以「每段结束后的下一索引」形式给出，末项为 n。
    penalty 为 None 时使用内置较大启发式以减少碎段。
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points 形状应为 (n, 2)，实际为 {points.shape}")
    values = np.asarray(points[:, 1], dtype=np.float64)
    count = len(values)
    if count == 0:
        return []
    if not np.all(np.isfinite(values)):
        raise ValueError("数值序列含非有限值（NaN/Inf），无法进行变点检测。")
    if count == 1:
        return [ValueSegment(0, 0)]

    signal = values.reshape(-1, 1)
    n = signal.shape[0]
    if penalty is None:
        # 惩罚越大段越少；与后续「按最小边界合并」配合保留大变点
        penalty = max(35.0 * np.log(max(n, 3)) ** 1.15, 55.0)

    algo = rpt.Pelt(model="l2", min_size=min_segment_size, jump=1).fit(signal)
    breakpoints = algo.predict(pen=float(penalty))

    segments: list[ValueSegment] = []
    previous = 0
    for breakpoint_index in breakpoints:
        breakpoint_index = int(breakpoint_index)
        if breakpoint_index > previous:
            segments.append(ValueSegment(previous, breakpoint_index - 1))
            previous = breakpoint_index

    return segments if segments else [ValueSegment(0, count - 1)]


def merge_segments_by_mean(
    points: np.ndarray,
    segments: list[ValueSegment],
    merge_fraction_of_range: float,
) -> list[ValueSegment]:
    if len(segments) <= 1:
        return segments
    span = _value_range(points)
    merge_threshold = max(span * merge_fraction_of_range, 1e-12)
    values = points[:, 1]

    def mean_for(segment: ValueSegment) -> float:
        chunk = values[segment.start_index : segment.end_index + 1]
        return float(np.mean(chunk))

    merged: list[ValueSegment] = []
    current = segments[0]
    for next_segment in segments[1:]:
        if abs(mean_for(next_segment) - mean_for(current)) <= merge_threshold:
            current = ValueSegment(current.start_index, next_segment.end_index)
        else:
            merged.append(current)
            current = next_segment
    merged.append(current)
    return merged


def merge_segments_to_count(
    points: np.ndarray,
    segments: list[ValueSegment],
    max_segments: int,
) -> list[ValueSegment]:
    """
    将段数压到至多 max_segments：反复合并「相邻段均值差最小」的一对边界。

    这样会优先抹平小台阶、保留大变点，关键趋势（大跳变）对应的边界会最后被合并。
    """
    if len(segments) <= max_segments or len(segments) <= 1:
        return segments
    values = points[:, 1]
    working = list(segments)

    def segment_mean(segment: ValueSegment) -> float:
        return float(np.mean(values[segment.start_index : segment.end_index + 1]))

    while len(working) > max_segments:
        best_index = 0
        smallest_gap = float("inf")
        for boundary_index in range(len(working) - 1):
            gap = abs(
                segment_mean(working[boundary_index])
                - segment_mean(working[boundary_index + 1])
            )
            if gap < smallest_gap:
                smallest_gap = gap
                best_index = boundary_index
        merged_segment = ValueSegment(
            working[best_index].start_index,
            working[best_index + 1].end_index,
        )
        working = (
            working[:best_index]
            + [merged_segment]
            + working[best_index + 2 :]
        )
    return working


def describe_segments_zh(
    points: np.ndarray,
    segments: list[ValueSegment],
) -> str:
    if not segments or points.shape[0] == 0:
        return "（无有效数据点）"

    values = points[:, 1]
    times = points[:, 0]
    span = _value_range(points)
    lines: list[str] = []

    series_start = float(times[segments[0].start_index])
    series_end = float(times[segments[-1].end_index])
    lines.append(
        f"整体时间：{_format_utc_seconds(series_start)} — {_format_utc_seconds(series_end)}，"
        f"跨度约 {_format_duration_human(series_end - series_start)}。"
    )
    lines.append(f"采样点数：{points.shape[0]}；数值极差约 {_smart_float(span)}。")
    lines.append("分段走势（变点检测：ruptures PELT / l2）：")

    previous_mean: float | None = None

    for order, segment in enumerate(segments, start=1):
        start_time = float(times[segment.start_index])
        end_time = float(times[segment.end_index])
        chunk = values[segment.start_index : segment.end_index + 1]
        mean_v = float(np.mean(chunk))
        min_v = float(np.min(chunk))
        max_v = float(np.max(chunk))
        duration = end_time - start_time
        stable = (max_v - min_v) <= max(span * 0.02, 1e-9)

        lead = ""
        if previous_mean is not None:
            delta = mean_v - previous_mean
            ratio = abs(delta) / span if span > 0 else 0.0
            if ratio < 0.02:
                tone = "小幅波动至"
            elif ratio < 0.12:
                tone = "过渡至" if abs(delta) < span * 0.08 else ("上升至" if delta > 0 else "回落至")
            else:
                tone = "快速上升至" if delta > 0 else "快速下降至"
            lead = f"相对上一段{tone}约 {_smart_float(mean_v)}。"

        if stable:
            body = (
                f"{order}. {_format_utc_seconds(start_time)} 至 {_format_utc_seconds(end_time)}，"
                f"数值基本稳定在约 {_smart_float(mean_v)}，持续约 {_format_duration_human(duration)}。"
            )
        else:
            body = (
                f"{order}. {_format_utc_seconds(start_time)} 至 {_format_utc_seconds(end_time)}，"
                f"数值在 {_smart_float(min_v)}～{_smart_float(max_v)} 之间波动，"
                f"均值约 {_smart_float(mean_v)}，持续约 {_format_duration_human(duration)}。"
            )

        if lead:
            lines.append(lead)
        lines.append(body)
        previous_mean = mean_v

    return "\n".join(lines)


def build_semantic_json(
    points: np.ndarray,
    segments: list[ValueSegment],
    metric_labels: dict[str, Any],
) -> dict[str, Any]:
    values = points[:, 1]
    times = points[:, 0]
    segment_payload = []
    for segment in segments:
        chunk_v = values[segment.start_index : segment.end_index + 1]
        chunk_t = times[segment.start_index : segment.end_index + 1]
        segment_payload.append(
            {
                "start_time_utc": _format_utc_seconds(float(chunk_t[0])),
                "end_time_utc": _format_utc_seconds(float(chunk_t[-1])),
                "duration_seconds": float(chunk_t[-1] - chunk_t[0]),
                "value_mean": float(np.mean(chunk_v)),
                "value_min": float(np.min(chunk_v)),
                "value_max": float(np.max(chunk_v)),
            }
        )
    return {
        "metric": metric_labels,
        "series_time_range": {
            "start_utc": _format_utc_seconds(float(times[0])),
            "end_utc": _format_utc_seconds(float(times[-1])),
        },
        "point_count": int(points.shape[0]),
        "segments": segment_payload,
    }


def metric_title_string(metric: dict[str, Any]) -> str:
    parts = [f'{key}="{value}"' for key, value in sorted(metric.items())]
    return "{" + ", ".join(parts) + "}"


def summarize_series(
    points: np.ndarray,
    *,
    metric: dict[str, Any] | None = None,
    penalty: float | None = None,
    merge_pct: float = 10.0,
    max_segments: int = 12,
) -> tuple[str, dict[str, Any]]:
    """
    对单条序列点列生成中文描述 + 结构化 JSON 字典。
    merge_pct：相邻段均值相差小于 极差×merge_pct/100 时先行合并。
    max_segments：最终段数上限；在粗分段后再按「最小边界跳变」贪心合并以减碎段。
    """
    merge_fraction = max(merge_pct, 0.0) / 100.0
    max_segments = max(int(max_segments), 1)

    segments = segments_from_ruptures(points, penalty=penalty)
    segments = merge_segments_by_mean(points, segments, merge_fraction)
    segments = merge_segments_to_count(points, segments, max_segments)

    text = describe_segments_zh(points, segments)
    payload = build_semantic_json(points, segments, metric or {})
    return text, payload
