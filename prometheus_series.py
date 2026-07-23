"""
Prometheus HTTP API / 本地 JSON 中的 matrix 结果解析为 numpy 点列。
与 LTTB、语义化模块解耦，仅负责「拿到规范化的时序点」。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import requests


def ensure_strictly_increasing_time(points: np.ndarray) -> np.ndarray:
    """按时间排序；同一时间戳保留最后一个样本。"""
    if points.shape[0] <= 1:
        return points
    order = np.argsort(points[:, 0], kind="mergesort")
    sorted_points = points[order]
    time_column = sorted_points[:, 0]
    mask = np.empty(len(time_column), dtype=bool)
    mask[:-1] = np.diff(time_column) > 0
    mask[-1] = True
    return sorted_points[mask]


def values_to_points(values: list) -> np.ndarray:
    """Prometheus values: [[unix_seconds, \"str\"], ...] → (n, 2) float64。"""
    if not values:
        return np.zeros((0, 2), dtype=np.float64)
    timestamps = np.array([float(row[0]) for row in values], dtype=np.float64)
    numeric_values = np.array([float(row[1]) for row in values], dtype=np.float64)
    points = np.column_stack([timestamps, numeric_values])
    return ensure_strictly_increasing_time(points)


def parse_matrix_response(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """校验 Prometheus query / query_range 的 matrix 负载，返回 result 列表。"""
    if payload.get("status") != "success":
        raise ValueError(f"Prometheus status is not success: {payload.get('status')}")
    data = payload.get("data") or {}
    if data.get("resultType") != "matrix":
        raise ValueError(f"Expected resultType matrix, got {data.get('resultType')}")
    return list(data.get("result") or [])


def load_matrix_from_path(path: Path) -> list[dict[str, Any]]:
    """从本地 JSON 文件读取（与 API 返回结构相同）。"""
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    return parse_matrix_response(payload)


def fetch_matrix_range(
    base_url: str,
    query: str,
    start_unix_seconds: float,
    end_unix_seconds: float,
    step: str = "15s",
    timeout_seconds: float = 60.0,
) -> list[dict[str, Any]]:
    """
    通过 HTTP GET 调用 Prometheus /api/v1/query_range，返回 matrix 的 result 列表。

    base_url: 例如 https://prom.example.com（不要带末尾路径）
    """
    url = base_url.rstrip("/") + "/api/v1/query_range"
    params = {
        "query": query,
        "start": str(start_unix_seconds),
        "end": str(end_unix_seconds),
        "step": step,
    }
    response = requests.get(url, params=params, timeout=timeout_seconds)
    response.raise_for_status()
    payload = response.json()
    return parse_matrix_response(payload)


def points_from_series_entry(entry: dict[str, Any]) -> np.ndarray:
    """单条 result 元素 → (n,2) 点列。"""
    return values_to_points(entry.get("values") or [])


def select_series(
    series_list: list[dict[str, Any]],
    index: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    从 result 列表中按下标取一条序列，返回 (metric 标签, (n,2) 点列)。

    列表为空或下标越界时抛出 IndexError，调用方（CLI）可转成友好的退出信息。
    """
    count = len(series_list)
    if count == 0:
        raise IndexError("result 为空，没有可绘制的序列")
    if index < 0 or index >= count:
        raise IndexError(f"series 下标越界，有效范围 0..{count - 1}")
    entry = series_list[index]
    metric = entry.get("metric") or {}
    return metric, points_from_series_entry(entry)
