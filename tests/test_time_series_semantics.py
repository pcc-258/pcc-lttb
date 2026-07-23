"""Unit tests for time_series_semantics segmentation + description helpers."""

from __future__ import annotations

import numpy as np
import pytest

from time_series_semantics import (
    ValueSegment,
    _format_duration_human,
    _format_utc_seconds,
    _smart_float,
    _value_range,
    build_semantic_json,
    describe_segments_zh,
    merge_segments_by_mean,
    merge_segments_to_count,
    metric_title_string,
    segments_from_ruptures,
    summarize_series,
)


class TestFormatUtcSeconds:
    def test_epoch(self):
        assert _format_utc_seconds(0) == "1970-01-01 00:00:00 UTC"

    def test_known_timestamp(self):
        assert _format_utc_seconds(1_700_000_000) == "2023-11-14 22:13:20 UTC"


class TestFormatDurationHuman:
    @pytest.mark.parametrize(
        "seconds,expected",
        [
            (-5, "0 秒"),
            (0, "0 秒"),
            (45, "45 秒"),
            (60, "1 分钟"),
            (90, "1 分 30 秒"),
            (3600, "1 小时"),
            (3660, "1 小时 1 分"),
            (3725, "1 小时 2 分"),
        ],
    )
    def test_durations(self, seconds, expected):
        assert _format_duration_human(seconds) == expected


class TestSmartFloat:
    def test_large_uses_sig_figs(self):
        assert _smart_float(12345.678) == "12345.7"

    def test_tiny_uses_sig_figs(self):
        assert _smart_float(0.0001234) == "0.0001234"

    def test_mid_range_trims_trailing_zeros(self):
        assert _smart_float(1.5000) == "1.5"

    def test_integer_like_trims_dot(self):
        assert _smart_float(3.0) == "3"


class TestValueRange:
    def test_empty_returns_one(self):
        assert _value_range(np.zeros((0, 2))) == 1.0

    def test_constant_series_returns_one(self):
        points = np.array([[0.0, 4.0], [1.0, 4.0]])
        assert _value_range(points) == 1.0

    def test_normal_span(self):
        points = np.array([[0.0, 1.0], [1.0, 5.0]])
        assert _value_range(points) == 4.0


class TestSegmentsFromRuptures:
    def test_empty(self):
        assert segments_from_ruptures(np.zeros((0, 2))) == []

    def test_single_point(self):
        points = np.array([[0.0, 7.0]])
        assert segments_from_ruptures(points) == [ValueSegment(0, 0)]

    def test_detects_step_change(self, step_points):
        segments = segments_from_ruptures(step_points, penalty=1.0)
        # Segments must tile [0, n-1] contiguously.
        assert segments[0].start_index == 0
        assert segments[-1].end_index == step_points.shape[0] - 1
        for prev, nxt in zip(segments, segments[1:]):
            assert nxt.start_index == prev.end_index + 1

    def test_high_penalty_yields_single_segment(self, step_points):
        segments = segments_from_ruptures(step_points, penalty=1e9)
        assert segments == [ValueSegment(0, step_points.shape[0] - 1)]


class TestMergeSegmentsByMean:
    def test_single_segment_passthrough(self, step_points):
        segs = [ValueSegment(0, 9)]
        assert merge_segments_by_mean(step_points, segs, 0.1) is segs

    def test_merges_similar_means(self, step_points):
        segs = [ValueSegment(0, 1), ValueSegment(2, 4)]
        # Both in the value==1.0 region -> merged.
        merged = merge_segments_by_mean(step_points, segs, 0.1)
        assert merged == [ValueSegment(0, 4)]

    def test_keeps_distinct_means(self, step_points):
        segs = [ValueSegment(0, 4), ValueSegment(5, 9)]
        merged = merge_segments_by_mean(step_points, segs, 0.1)
        assert merged == segs


class TestMergeSegmentsToCount:
    def test_under_limit_passthrough(self, step_points):
        segs = [ValueSegment(0, 4), ValueSegment(5, 9)]
        assert merge_segments_to_count(step_points, segs, 5) == segs

    def test_reduces_to_max(self):
        times = np.arange(6, dtype=np.float64)
        values = np.array([1.0, 1.1, 5.0, 5.1, 9.0, 9.1])
        points = np.column_stack([times, values])
        segs = [
            ValueSegment(0, 0),
            ValueSegment(1, 1),
            ValueSegment(2, 2),
            ValueSegment(3, 3),
            ValueSegment(4, 4),
            ValueSegment(5, 5),
        ]
        merged = merge_segments_to_count(points, segs, 3)
        assert len(merged) == 3
        # Tiling preserved.
        assert merged[0].start_index == 0
        assert merged[-1].end_index == 5


class TestDescribeSegmentsZh:
    def test_empty(self):
        assert describe_segments_zh(np.zeros((0, 2)), []) == "（无有效数据点）"

    def test_stable_segment_wording(self, step_points):
        text = describe_segments_zh(step_points, [ValueSegment(0, 4)])
        assert "采样点数：10" in text
        assert "基本稳定在约" in text

    def test_fluctuating_segment_wording(self):
        times = np.arange(5, dtype=np.float64)
        values = np.array([1.0, 9.0, 2.0, 8.0, 3.0])
        points = np.column_stack([times, values])
        text = describe_segments_zh(points, [ValueSegment(0, 4)])
        assert "之间波动" in text

    def test_transition_lead_between_segments(self, step_points):
        text = describe_segments_zh(
            step_points, [ValueSegment(0, 4), ValueSegment(5, 9)]
        )
        assert "相对上一段" in text
        assert "快速上升至" in text

    def test_mid_transition_tone(self):
        # span == 100. seg1->seg2 delta 3 (ratio 0.03, |delta|<8) -> "过渡至".
        times = np.arange(9, dtype=np.float64)
        values = np.array([0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 100.0, 100.0, 100.0])
        points = np.column_stack([times, values])
        segments = [ValueSegment(0, 2), ValueSegment(3, 5), ValueSegment(6, 8)]
        text = describe_segments_zh(points, segments)
        assert "过渡至" in text

    def test_tiny_fluctuation_tone(self):
        # Two segments with nearly identical means -> "小幅波动至".
        times = np.arange(6, dtype=np.float64)
        values = np.array([10.0, 10.0, 10.0, 10.05, 10.05, 999.0])
        points = np.column_stack([times, values])
        segments = [ValueSegment(0, 2), ValueSegment(3, 4)]
        text = describe_segments_zh(points, segments)
        assert "小幅波动至" in text


class TestBuildSemanticJson:
    def test_structure(self, step_points):
        segments = [ValueSegment(0, 4), ValueSegment(5, 9)]
        payload = build_semantic_json(step_points, segments, {"job": "api"})
        assert payload["metric"] == {"job": "api"}
        assert payload["point_count"] == 10
        assert len(payload["segments"]) == 2
        first = payload["segments"][0]
        assert set(first) == {
            "start_time_utc",
            "end_time_utc",
            "duration_seconds",
            "value_mean",
            "value_min",
            "value_max",
        }
        assert first["value_mean"] == 1.0
        assert payload["series_time_range"]["start_utc"].endswith("UTC")


class TestMetricTitleString:
    def test_sorted_labels(self):
        title = metric_title_string({"job": "api", "__name__": "up"})
        assert title == '{__name__="up", job="api"}'

    def test_empty(self):
        assert metric_title_string({}) == "{}"


class TestSummarizeSeries:
    def test_returns_text_and_payload(self, step_points):
        text, payload = summarize_series(step_points, metric={"job": "api"})
        assert isinstance(text, str) and text
        assert payload["metric"] == {"job": "api"}
        assert payload["point_count"] == 10

    def test_defaults_metric_to_empty(self, step_points):
        _, payload = summarize_series(step_points)
        assert payload["metric"] == {}

    def test_max_segments_respected(self, step_points):
        _, payload = summarize_series(step_points, max_segments=1)
        assert len(payload["segments"]) == 1
