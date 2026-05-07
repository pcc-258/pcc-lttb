---

## 2026-05-07 17:43:27 — chencheng.peng

### 意图摘要（Agent 理解）
- 整理仓库代码和示例文件，使其适合发布到 GitHub
- 添加 .gitignore 排除 Python 构建产物、虚拟环境、IDE 配置及根目录输出图片
- 创建 README.md 说明项目功能、安装方式、用法和模块结构
- 将生成的 PNG 示例图片归入 `examples/` 目录便于展示
- 更新 `main.py` 默认输出路径指向 `examples/`
- 清理 `.idea/` 和 `.opencode/` 等不应提交的配置目录

### 代码改动摘要
- 新增 `.gitignore`：排除 `__pycache__/`、`.venv/`、`.idea/`、`.opencode/`、根目录 `*.png`
- 新增 `README.md`：包含项目介绍、安装、用法示例、模块说明表、License
- 移动 8 张 PNG 示例图从根目录到 `examples/`
- 修改 `main.py`：默认 `--output` 路径改为 `examples/lttb_compare.png`
- 清理 Git 索引中已暂存的 `.idea/` 和 `.opencode/` 文件
