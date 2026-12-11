"""Unit tests for lttb_module.downsample_points."""

from __future__ import annotations

import numpy as np
import pytest

from lttb_module import downsample_points


def test_empty_input_returns_same_empty_array():
    points = np.zeros((0, 2), dtype=np.float64)
    result = downsample_points(points, 10)
    assert result.size == 0
    assert result is points


def test_three_or_fewer_points_returns_float_copy():
    points = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], dtype=np.float64)
    result = downsample_points(points, 3)
    assert result.shape == (3, 2)
    assert result.dtype == np.float64
    # A copy, not the same object.
    assert result is not points
    np.testing.assert_array_equal(result, points)


def test_two_points_returns_copy():
    points = np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    result = downsample_points(points, 5)
    assert result.shape == (2, 2)
    np.testing.assert_array_equal(result, points)


def test_downsamples_to_requested_count():
    times = np.arange(0, 100, dtype=np.float64)
    values = np.sin(times / 5.0)
    points = np.column_stack([times, values])
    result = downsample_points(points, 20)
    assert result.shape == (20, 2)
    # Endpoints are preserved by LTTB.
    assert result[0, 0] == points[0, 0]
    assert result[-1, 0] == points[-1, 0]


def test_target_below_three_is_clamped_to_three():
    times = np.arange(0, 50, dtype=np.float64)
    points = np.column_stack([times, times * 2])
    result = downsample_points(points, 1)
    assert result.shape[0] == 3


def test_target_above_length_is_clamped_to_length():
    times = np.arange(0, 10, dtype=np.float64)
    points = np.column_stack([times, times])
    result = downsample_points(points, 999)
    assert result.shape[0] == 10


def test_integer_points_are_cast_to_float64():
    points = np.arange(20, dtype=np.int64).reshape(10, 2)
    result = downsample_points(points, 5)
    assert result.dtype == np.float64


@pytest.mark.parametrize("target", [3.9, "7"])
def test_non_int_target_is_coerced(target):
    times = np.arange(0, 30, dtype=np.float64)
    points = np.column_stack([times, times])
    result = downsample_points(points, target)
    assert result.shape[0] == int(float(target))
