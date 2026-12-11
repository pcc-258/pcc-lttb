"""
使用本地 metrics.json（或 Prometheus HTTP）拉取 matrix，输出 ruptures 分段后的中文语义描述。
与 lttb_module 无依赖；若需先抽稀再语义化，可在此处自行串联。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prometheus_series import (
    fetch_matrix_range,
    load_matrix_from_path,
    points_from_series_entry,
)
from time_series_semantics import metric_title_string, summarize_series


def main() -> None:
    parser = argparse.ArgumentParser(description="时序语义化（ruptures + 模板）")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "metrics.json",
        help="本地 Prometheus JSON（与 API 结构相同）",
    )
    parser.add_argument("--series", type=int, default=5, help="result 序列下标")
    parser.add_argument(
        "--pen",
        type=float,
        default=None,
        help="ruptures PELT penalty，越大段越少；默认内置启发式",
    )
    parser.add_argument(
        "--merge-pct",
        type=float,
        default=10.0,
        dest="merge_pct",
        help="先行合并：相邻段均值差小于极差×该百分数/100，默认 10",
    )
    parser.add_argument(
        "--max-segments",
        type=int,
        default=12,
        dest="max_segments",
        help="最终段数上限；按最小边界跳变贪心合并，默认 12",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="可选：写出结构化 JSON",
    )
    parser.add_argument(
        "--prom-url",
        type=str,
        default="",
        help="若设置，则用 requests 请求该 Prometheus 根 URL（忽略 --input）",
    )
    parser.add_argument("--query", type=str, default="", help="与 --prom-url 配合的 PromQL")
    parser.add_argument("--start", type=float, default=0.0, help="range 起始 Unix 秒")
    parser.add_argument("--end", type=float, default=0.0, help="range 结束 Unix 秒")
    parser.add_argument("--step", type=str, default="15s", help="query_range step")

    args = parser.parse_args()
    try:
        _run(args)
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"错误：{error}") from error


def _run(args: argparse.Namespace) -> None:
    if args.prom_url and args.query:
        series_list = fetch_matrix_range(
            args.prom_url,
            args.query,
            args.start,
            args.end,
            step=args.step,
        )
    else:
        series_list = load_matrix_from_path(args.input)

    if not series_list:
        raise SystemExit("无序列数据")
    if args.series < 0 or args.series >= len(series_list):
        raise SystemExit(f"series 越界，共 {len(series_list)} 条")

    entry = series_list[args.series]
    metric = entry.get("metric") or {}
    points = points_from_series_entry(entry)

    title = metric_title_string(metric)
    if len(title) > 220:
        title = title[:217] + "..."

    text, payload = summarize_series(
        points,
        metric=metric,
        penalty=args.pen,
        merge_pct=args.merge_pct,
        max_segments=args.max_segments,
    )

    print("=== 指标 ===")
    print(title)
    print()
    print("=== 语义描述 ===")
    print(text)

    if args.json_out:
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print()
        print(f"已写入: {args.json_out}")


if __name__ == "__main__":
    main()
