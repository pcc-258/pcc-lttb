"""
时间相关的公共小工具：统一「Unix 秒 → UTC datetime」的转换，
供绘图与语义化模块共享，避免各处重复 datetime.fromtimestamp(..., tz=utc)。
"""

from __future__ import annotations

from datetime import datetime, timezone


def unix_to_utc_datetime(seconds: float) -> datetime:
    """Unix 秒 → 带 UTC 时区的 datetime。"""
    return datetime.fromtimestamp(float(seconds), tz=timezone.utc)
