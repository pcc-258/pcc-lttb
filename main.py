"""
CLI：从 Prometheus matrix JSON 读取一条序列 → LTTB → Grafana 风格对比图。
数据解析见 prometheus_series，抽稀见 lttb_module，绘图见 plot_lttb_compare。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lttb_module import downsample_points
from plot_lttb_compare import plot_grafana_compare
from prometheus_series import load_matrix_from_path, points_from_series_entry
from time_series_semantics import metric_title_string


def main() -> None:
    parser = argparse.ArgumentParser(description="Prometheus matrix + LTTB 对比图")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "metrics.json",
        help="Prometheus API 返回的 JSON 文件路径",
    )
    parser.add_argument(
        "--series",
        type=int,
        default=0,
        help="data.result 中的序列下标（从 0 开始）",
    )
    parser.add_argument(
        "--n-out",
        type=int,
        default=120,
        dest="n_out",
        help="LTTB 目标点数（至少 3，且不超过原始点数）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "examples" / "lttb_compare.png",
        help="输出 PNG 路径",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="除保存 PNG 外弹出交互窗口（需图形环境）",
    )
    parser.add_argument(
        "--layout",
        choices=("overlay", "stack"),
        default="overlay",
        help="overlay=原始与 LTTB 叠在同一张图；stack=上下两幅、共用 Y 范围",
    )
    args = parser.parse_args()
    try:
        _run(args)
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"错误：{error}") from error


def _run(args: argparse.Namespace) -> None:
    series_list = load_matrix_from_path(args.input)
    print(f"共 {len(series_list)} 条序列")
    if not series_list:
        raise SystemExit("result 为空，没有可绘制的序列")
    if args.series < 0 or args.series >= len(series_list):
        raise SystemExit(f"series 下标越界，有效范围 0..{len(series_list) - 1}")

    entry = series_list[args.series]
    metric = entry.get("metric") or {}
    points = points_from_series_entry(entry)

    print(f"序列 {args.series}: {len(points)} 个原始点")
    downsampled = downsample_points(points, args.n_out)
    print(f"LTTB n_out={args.n_out} → {len(downsampled)} 个点")

    title = metric_title_string(metric)
    if len(title) > 180:
        title = title[:177] + "..."

    plot_grafana_compare(
        points,
        downsampled,
        args.output,
        title,
        args.show,
        args.layout,
    )
    print(f"已保存: {args.output}")


if __name__ == "__main__":
    main()
