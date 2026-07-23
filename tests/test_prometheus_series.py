"""Unit tests for prometheus_series parsing / fetching helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest

import prometheus_series
from prometheus_series import (
    ensure_strictly_increasing_time,
    fetch_matrix_range,
    load_matrix_from_path,
    parse_matrix_response,
    points_from_series_entry,
    values_to_points,
)


class TestEnsureStrictlyIncreasingTime:
    def test_single_row_passthrough(self):
        points = np.array([[5.0, 9.0]], dtype=np.float64)
        result = ensure_strictly_increasing_time(points)
        np.testing.assert_array_equal(result, points)

    def test_empty_passthrough(self):
        points = np.zeros((0, 2), dtype=np.float64)
        result = ensure_strictly_increasing_time(points)
        assert result.shape == (0, 2)

    def test_sorts_by_time(self):
        points = np.array([[3.0, 1.0], [1.0, 2.0], [2.0, 3.0]], dtype=np.float64)
        result = ensure_strictly_increasing_time(points)
        np.testing.assert_array_equal(result[:, 0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(result[:, 1], [2.0, 3.0, 1.0])

    def test_duplicate_timestamps_keep_last_sample(self):
        # mergesort is stable, so the later-listed duplicate is retained.
        points = np.array([[1.0, 10.0], [1.0, 20.0], [2.0, 30.0]], dtype=np.float64)
        result = ensure_strictly_increasing_time(points)
        np.testing.assert_array_equal(result[:, 0], [1.0, 2.0])
        assert result[0, 1] == 20.0


class TestValuesToPoints:
    def test_empty_values(self):
        result = values_to_points([])
        assert result.shape == (0, 2)
        assert result.dtype == np.float64

    def test_parses_string_values(self):
        result = values_to_points([[1000, "1.5"], [1015, "2.5"]])
        np.testing.assert_array_equal(result[:, 0], [1000.0, 1015.0])
        np.testing.assert_array_equal(result[:, 1], [1.5, 2.5])

    def test_normalizes_ordering_and_dedup(self):
        result = values_to_points([[30, "3"], [10, "1"], [10, "9"]])
        np.testing.assert_array_equal(result[:, 0], [10.0, 30.0])
        assert result[0, 1] == 9.0


class TestParseMatrixResponse:
    def test_valid_payload(self, matrix_payload):
        result = parse_matrix_response(matrix_payload)
        assert isinstance(result, list)
        assert result[0]["metric"]["job"] == "api"

    def test_non_success_status_raises(self):
        with pytest.raises(ValueError, match="status is not success"):
            parse_matrix_response({"status": "error"})

    def test_wrong_result_type_raises(self):
        payload = {"status": "success", "data": {"resultType": "vector"}}
        with pytest.raises(ValueError, match="Expected resultType matrix"):
            parse_matrix_response(payload)

    def test_missing_data_defaults(self):
        payload = {"status": "success"}
        with pytest.raises(ValueError, match="Expected resultType matrix"):
            parse_matrix_response(payload)

    def test_missing_result_returns_empty_list(self):
        payload = {"status": "success", "data": {"resultType": "matrix"}}
        assert parse_matrix_response(payload) == []


class TestLoadMatrixFromPath:
    def test_reads_and_parses_file(self, tmp_path, matrix_payload):
        path = tmp_path / "m.json"
        path.write_text(json.dumps(matrix_payload), encoding="utf-8")
        result = load_matrix_from_path(path)
        assert len(result) == 1
        assert result[0]["metric"]["__name__"] == "up"


class TestPointsFromSeriesEntry:
    def test_extracts_values(self, matrix_payload):
        entry = matrix_payload["data"]["result"][0]
        points = points_from_series_entry(entry)
        assert points.shape == (3, 2)
        np.testing.assert_array_equal(points[:, 1], [1.0, 2.0, 3.0])

    def test_entry_without_values(self):
        points = points_from_series_entry({"metric": {}})
        assert points.shape == (0, 2)


class TestFetchMatrixRange:
    def test_builds_request_and_parses(self, monkeypatch, matrix_payload):
        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                captured["raised"] = True

            def json(self):
                return matrix_payload

        def fake_get(url, params, timeout):
            captured["url"] = url
            captured["params"] = params
            captured["timeout"] = timeout
            return FakeResponse()

        monkeypatch.setattr(prometheus_series.requests, "get", fake_get)

        result = fetch_matrix_range(
            "https://prom.example.com/",
            "up",
            100.0,
            200.0,
            step="30s",
            timeout_seconds=5.0,
        )

        assert captured["url"] == "https://prom.example.com/api/v1/query_range"
        assert captured["params"] == {
            "query": "up",
            "start": "100.0",
            "end": "200.0",
            "step": "30s",
        }
        assert captured["timeout"] == 5.0
        assert captured["raised"] is True
        assert result[0]["metric"]["job"] == "api"

    def test_strips_trailing_slashes_from_base_url(self, monkeypatch, matrix_payload):
        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return matrix_payload

        def fake_get(url, params, timeout):
            captured["url"] = url
            return FakeResponse()

        monkeypatch.setattr(prometheus_series.requests, "get", fake_get)
        fetch_matrix_range("https://prom.example.com///", "up", 0, 1)
        assert captured["url"] == "https://prom.example.com/api/v1/query_range"
