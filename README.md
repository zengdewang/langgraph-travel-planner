# LangGraph Travel Planner

> 基于 **LangGraph + MCP 协议** 的多智能体旅行规划系统

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal)
![MCP](https://img.shields.io/badge/MCP-高德地图-orange)
![Pydantic](https://img.shields.io/badge/Pydantic-V2-red)

输入目的地城市与日期，系统自动并行调用**景点 / 天气 / 酒店**三个 Agent 采集高德地图实时数据，再由 **DeepSeek** 编排生成完整行程。

![前端界面](前端图片.png)

![行程结果](前端截图2.png)

---

## ✨ 核心特性

- **⚡ 扇出并行 fan-out / fan-in** — LangGraph StateGraph 三 Agent 并行采集，串行 6s → 并行 2.5s
- **🗺 MCP 协议集成高德地图** — MultiServerMCPClient 对接高德官方 Streamable HTTP MCP，自动发现 15 个工具
- **🤖 DeepSeek 行程编排** — LLM 根据景点/天气/酒店数据生成自然语言行程，地理就近 + 天气感知 + 预算控制
- **🛡 17 个 Pydantic V2 模型** — 全链路 API / State 类型安全校验，禁止裸 dict
- **🔀 Mock / MCP 双模式** — 离线模拟数据与真实高德数据自由切换，接口异常自动降级兜底

---

## 🏗 系统架构

```mermaid
graph LR
    START([START]) --> SPOT[景点 Agent<br/>POI 搜索]
    START --> WEATHER[天气 Agent<br/>天气预报]
    START --> HOTEL[酒店 Agent<br/>周边检索]
    SPOT --> AGG[聚合规划<br/>DeepSeek]
    WEATHER --> AGG
    HOTEL --> AGG
    AGG --> ITIN[Itinerary<br/>完整行程]
```

### 状态机流转

```
init → fanout(并行) → aggregate(扇入) → done
```

---

## 🚀 快速开始

### 环境准备

```bash
# 1. 创建虚拟环境
python -m venv venv

# 2. 激活（Windows）
venv\Scripts\activate
# 或 Mac / Linux
source venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt
```

### 配置密钥（可选）

```bash
# 复制模板，填入高德地图 / DeepSeek 密钥
cp .env.example .env
```

> 不配置密钥也能运行 —— 默认使用 **Mock 模式**（内置模拟数据，离线可用）。

### 一键启动

**Windows**：双击项目根目录 `start.bat`（自动启动服务器 + 打开浏览器）

**手动启动**：

```bash
cd trip_planner
uvicorn main:app --host 0.0.0.0 --port 8001
```

访问：
- 前端界面：http://127.0.0.1:8001/ui
- API 文档：http://127.0.0.1:8001/docs

---

## 📸 效果展示

### 并行执行验证

三个 Agent 同一时刻启动（扇出并行），实际耗时明显低于串行：

```
[hotel_agent]   START @ 20:00:44.244 | city=杭州 | mode=MCP
[spot_agent]    START @ 20:00:44.551 | city=杭州 | mode=MCP
[weather_agent] START @ 20:00:44.551 | city=杭州 | days=3 | mode=MCP
[weather_agent] DONE @ 20:00:47.489 | elapsed 2.938s | 4 days [MCP]
[spot_agent]    DONE @ 20:00:47.562 | elapsed 3.011s | 20 spots [MCP]
[hotel_agent]   DONE @ 20:00:47.654 | elapsed 3.411s | 10 hotels [MCP]
[aggregate]     DONE @ 20:00:48.172 | elapsed 0.516s | planner=DeepSeek

actual wall time: 3.934s
serial theoretical: 9.8s
speedup: 2.5x
```

### FastAPI 自动文档

![FastAPI 文档](FastAPI截图.png)

---

## 🔌 API

### `POST /api/plan-trip`

请求体：

```json
{
  "city": "杭州",
  "start_date": "2026-05-01",
  "end_date": "2026-05-03",
  "budget": 5000,
  "num_travelers": 2,
  "preferences": ["自然风光", "美食"],
  "use_mcp": true
}
```

响应字段：

| 字段 | 说明 |
|------|------|
| `request_id` | 请求唯一 ID |
| `mode` | `mock` / `mcp` 数据模式 |
| `planner` | `DeepSeek` / `fallback` 规划引擎 |
| `elapsed_seconds` | 总耗时（秒） |
| `itinerary` | 完整行程（每日计划 / 预算 / 贴士） |

---

## 📁 项目结构

```
LangGrph/
├── start.bat                # 一键启动脚本
├── requirements.txt         # Python 依赖
├── .env.example             # 环境变量模板
└── trip_planner/
    ├── main.py              # FastAPI 入口 + 前端页面
    ├── test_graph.py        # 本地并行效果调试脚本
    ├── graph/
    │   ├── state.py         # 17 个 Pydantic V2 模型 + TripState
    │   ├── nodes.py         # 3 个 Agent 节点 + 聚合规划节点
    │   └── graph_builder.py # LangGraph StateGraph 并行调度（核心）
    ├── amap_mcp/
    │   └── amap_server.py   # 高德地图 MCP 服务封装
    └── utils/
        └── llm.py           # DeepSeek LLM 实例封装
```

---

## 🛠 技术栈

| 技术 | 用途 |
|------|------|
| LangGraph | StateGraph 扇出并行 / 扇入聚合 |
| langchain-mcp-adapters | MultiServerMCPClient 对接高德 MCP |
| FastAPI | HTTP 服务 + 前端页面 |
| Pydantic V2 | 17 个数据模型全链路类型校验 |
| DeepSeek | 行程编排 LLM |
| 高德地图 MCP | 景点 / 酒店 POI / 天气数据源 |

---

## 📄 License

[MIT](LICENSE)
