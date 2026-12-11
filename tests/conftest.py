"""Shared pytest fixtures / configuration for the LTTB-Test suite."""

from __future__ import annotations

import matplotlib

# Use a non-interactive backend so figures never try to open a window.
matplotlib.use("Agg")

import numpy as np
import pytest


@pytest.fixture
def step_points() -> np.ndarray:
    """A clean two-level step series (10 points) with strictly increasing time."""
    times = np.arange(1_000, 1_100, 10, dtype=np.float64)
    values = np.array(
        [1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64
    )
    return np.column_stack([times, values])


@pytest.fixture
def matrix_payload() -> dict:
    """A minimal, valid Prometheus query_range matrix payload."""
    return {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {
                    "metric": {"__name__": "up", "job": "api"},
                    "values": [
                        [1000, "1"],
                        [1015, "2"],
                        [1030, "3"],
                    ],
                }
            ],
        },
    }
