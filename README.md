# Auto-Survey Agent: 多智能体协作文献综述生成系统

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-teal.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Auto-Survey Agent 是一个面向学术/技术调研场景的自动化文献综述系统。输入一个研究主题后，系统会自动执行“任务拆解 -> 搜索检索 -> 向量化存储 -> 聚类总结 -> 报告写作 -> 自我评审迭代”完整流程，并通过 SSE 提供实时执行进度。

## 功能特性

- 多智能体协作：Supervisor、Executor、Synthesis、Writer、Reviewer 分工执行。
- 联网检索：通过 Tavily 获取外部资料。
- RAG 知识库：使用 Chroma 持久化向量存储，支持会话隔离。
- 自动评审与迭代：评分低于阈值时自动重新规划任务并重试。
- 双入口运行：
  - FastAPI 后端接口（SSE 流式）
  - Streamlit 可视化前端

## 项目结构

```text
.
|- agent.py           # 多智能体流程与核心逻辑
|- api.py             # FastAPI 服务入口
|- app.py             # Streamlit 前端入口
|- requirements.txt   # Python 依赖
|- .env.example       # 环境变量模板
`- README.md
```

## 环境要求

- Python 3.10+
- 建议使用虚拟环境（venv/conda）
- 可用网络（用于搜索与模型 API 调用）

## 快速开始

### 1) 安装依赖

```bash
pip install -r requirements.txt
```

### 2) 配置环境变量

复制模板并填写你的密钥：

```bash
cp .env.example .env
```

在 `.env` 中至少配置：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
TAVILY_API_KEY=your_tavily_api_key
```

可选调试项：

```env
DEBUG_STREAM=false
DEBUG_STREAM_LOG=debug_stream.log
```

### 3) 启动后端 API

```bash
python api.py
```

默认监听 `http://localhost:8000`。

### 4) 启动前端（可选）

```bash
streamlit run app.py
```

前端默认请求 `http://localhost:8000`，若后端未启动会尝试自动拉起 `api.py`。

## API 说明

### `GET /`

健康检查。

### `GET /generate_survey?topic=...&session_id=...`

流式返回 SSE 事件，常见事件包括：

- `node`: 各节点执行日志
- `report`: 生成中的报告正文
- `score`: 评审分数
- `error`: 错误信息
- `done`: 流程完成

示例：

```bash
curl "http://localhost:8000/generate_survey?topic=大模型在医疗问答中的应用" -N
```

### `DELETE /clear_knowledge`

清空知识库集合。

## 手动验证清单（推荐上传前执行）

1. `python -m py_compile app.py api.py agent.py`
2. 启动 `python api.py`，访问 `http://localhost:8000/` 返回 200
3. 请求 `/generate_survey`，确认可收到 SSE 事件
4. 启动 `streamlit run app.py` 并完成一次完整生成流程
5. 执行一次清空知识库操作，确认接口返回成功

## 常见问题

- 缺少 API Key：请检查 `.env` 是否正确填写并已被加载。
- 首次运行较慢：`sentence-transformers` 可能需要下载模型。
- Windows 控制台中文乱码：项目已做日志编码兜底，但建议使用 UTF-8 终端。

## 安全与仓库建议

- 不要提交真实 `.env` 文件。
- 不要提交 `chroma_db/`、日志文件和 IDE 临时文件。
- 若用于公开仓库，建议在 Issue/README 明确模型服务与搜索服务的成本说明。

## License

本项目使用 [MIT License](LICENSE)。
