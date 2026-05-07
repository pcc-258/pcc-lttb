# LTTB-Test

基于 LTTB (Largest Triangle Three Buckets) 的时序数据降采样工具集，支持 Prometheus 数据源、Grafana 风格可视化对比，以及基于 ruptures 变点检测的时序语义化分析。

## 功能

- **LTTB 降采样**：对高密度时序数据进行智能抽稀，保留关键趋势
- **Prometheus 集成**：支持本地 JSON 文件和 HTTP API (`query_range`) 两种数据源
- **Grafana 风格可视化**：深色主题对比图，支持 overlay（叠加）和 stack（上下对比）两种布局
- **时序语义化**：基于 ruptures PELT 算法进行变点分段，生成中文走势描述

## 安装

```bash
pip install -r requirements.txt
```

## 依赖

- Python >= 3.10
- lttb >= 0.3.1
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- requests >= 2.28.0
- ruptures >= 1.1.9

## 用法

### LTTB 降采样 + 对比图

```bash
# 使用默认参数（从 metrics.json 读取，输出到 examples/lttb_compare.png）
python main.py

# 自定义参数
python main.py \
  --input metrics.json \
  --series 0 \
  --n-out 200 \
  --layout stack \
  --output examples/my_compare.png
```

### 时序语义化分析

```bash
# 使用本地 JSON 文件
python semantic_demo.py --input metrics.json --series 0

# 从 Prometheus HTTP API 获取
python semantic_demo.py \
  --prom-url https://prom.example.com \
  --query 'rate(http_requests_total[5m])' \
  --start 1774405510 \
  --end 1774407810 \
  --step 15s

# 输出结构化 JSON
python semantic_demo.py --input metrics.json --json-out result.json
```

## 模块说明

| 文件 | 职责 |
|------|------|
| `main.py` | CLI 入口：LTTB 降采样 + Grafana 风格对比图 |
| `lttb_module.py` | LTTB 抽稀核心逻辑（封装 lttb 库） |
| `plot_lttb_compare.py` | Matplotlib 深色主题可视化（overlay / stack） |
| `prometheus_series.py` | Prometheus matrix JSON 解析 + HTTP 查询 |
| `time_series_semantics.py` | ruptures 变点分段 + 中文语义描述 |
| `semantic_demo.py` | CLI 入口：时序语义化分析 |

## 示例

![LTTB 对比图 - overlay](examples/lttb_compare.png)

![LTTB 对比图 - stack](examples/lttb_compare_stack.png)

更多示例见 [examples/](examples/) 目录。

## License

MIT
