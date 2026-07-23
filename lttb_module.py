"""
LTTB 抽稀：仅依赖 numpy 与 lttb，与数据源、语义化无关。
"""

from __future__ import annotations

import numpy as np
from lttb import downsample


def downsample_points(points: np.ndarray, target_count: int) -> np.ndarray:
    """
    Largest Triangle Three Buckets 抽稀。

    points: shape (n, 2)，第一列为 Unix 秒（须严格递增），第二列为数值。
    target_count: 目标点数，至少为 3（若原始点数不足则返回副本）。
    """
    if points.size == 0:
        return points
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"points 形状应为 (n, 2)，实际为 {points.shape}"
        )
    if not np.all(np.isfinite(points)):
        raise ValueError("points 含非有限值（NaN/Inf），无法进行 LTTB 抽稀。")
    target_count = max(3, min(int(target_count), points.shape[0]))
    if points.shape[0] <= 3:
        return np.asarray(points, dtype=np.float64).copy()
    return downsample(np.asarray(points, dtype=np.float64), n_out=target_count)
