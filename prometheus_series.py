"""
Prometheus HTTP API / 本地 JSON 中的 matrix 结果解析为 numpy 点列。
与 LTTB、语义化模块解耦，仅负责「拿到规范化的时序点」。
"""

from __future__ import annotations

import json
from json import JSONDecodeError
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
    """Prometheus values: [[unix_seconds, \"str\"], ...] → (n, 2) float64。

    对结构非法、无法转为数值或含非有限值（NaN/Inf）的样本抛出带定位信息的
    ValueError，避免坏数据被静默转成 NaN 后污染下游降采样与语义分析。
    """
    if not values:
        return np.zeros((0, 2), dtype=np.float64)
    timestamps = np.empty(len(values), dtype=np.float64)
    numeric_values = np.empty(len(values), dtype=np.float64)
    for index, row in enumerate(values):
        try:
            raw_timestamp, raw_value = row[0], row[1]
        except (TypeError, IndexError, KeyError) as error:
            raise ValueError(
                f'样本 #{index} 结构非法，期望 [unix_seconds, "value"]，实际为 {row!r}'
            ) from error
        try:
            timestamps[index] = float(raw_timestamp)
            numeric_values[index] = float(raw_value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"样本 #{index} 无法解析为数值："
                f"timestamp={raw_timestamp!r}, value={raw_value!r}"
            ) from error

    if not np.all(np.isfinite(timestamps)):
        bad = int(np.count_nonzero(~np.isfinite(timestamps)))
        raise ValueError(f"时间戳包含 {bad} 个非有限值（NaN/Inf）。")
    non_finite = int(np.count_nonzero(~np.isfinite(numeric_values)))
    if non_finite:
        raise ValueError(
            f"检测到 {non_finite} 个非有限数值（NaN/Inf），无法用于降采样/语义分析；"
            "请在查询侧过滤缺失点或清洗后再输入。"
        )

    points = np.column_stack([timestamps, numeric_values])
    return ensure_strictly_increasing_time(points)


def parse_matrix_response(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """校验 Prometheus query / query_range 的 matrix 负载，返回 result 列表。"""
    if not isinstance(payload, dict):
        raise ValueError(
            f"Prometheus 响应不是 JSON 对象，实际类型为 {type(payload).__name__}"
        )
    if payload.get("status") != "success":
        raise ValueError(f"Prometheus status is not success: {payload.get('status')}")
    data = payload.get("data") or {}
    if data.get("resultType") != "matrix":
        raise ValueError(f"Expected resultType matrix, got {data.get('resultType')}")
    return list(data.get("result") or [])


def load_matrix_from_path(path: Path) -> list[dict[str, Any]]:
    """从本地 JSON 文件读取（与 API 返回结构相同）。"""
    try:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"输入文件不存在：{path}") from error
    except JSONDecodeError as error:
        raise ValueError(f"输入文件 {path} 不是合法 JSON：{error}") from error
    except OSError as error:
        raise OSError(f"无法读取输入文件 {path}：{error}") from error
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
    try:
        response = requests.get(url, params=params, timeout=timeout_seconds)
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"请求 Prometheus 失败（{url}）：{error}") from error
    try:
        payload = response.json()
    except ValueError as error:
        raise ValueError(
            f"Prometheus 响应不是合法 JSON（{url}，HTTP {response.status_code}）：{error}"
        ) from error
    return parse_matrix_response(payload)


def points_from_series_entry(entry: dict[str, Any]) -> np.ndarray:
    """单条 result 元素 → (n,2) 点列。"""
    return values_to_points(entry.get("values") or [])
