"""
main.py —— FastAPI 入口

启动: uvicorn main:app --reload --host 0.0.0.0 --port 8000

接口:
  GET  /              API 文档
  POST /api/plan-trip  旅行规划（支持 mock / MCP 双模式）
"""

from __future__ import annotations

import time
import uuid
from datetime import date, datetime
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

# 加载 .env（MCP / LLM 模式需要）
load_dotenv()

from graph.graph_builder import trip_graph
from graph.nodes import set_use_mcp
from graph.state import City, GeoCoord, TravelRequest

# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="LangGraph Travel Planner",
    description="基于 LangGraph + MCP 协议的多智能体旅行规划系统",
    version="1.0.0",
)


# ============================================================
# 请求模型
# ============================================================
class PlanTripRequest(BaseModel):
    """POST /api/plan-trip 请求体"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "city": "杭州",
                "start_date": "2026-05-01",
                "end_date": "2026-05-03",
                "budget": 5000,
                "num_travelers": 2,
                "preferences": ["自然风光", "历史文化", "美食"],
                "use_mcp": True,
            }
        },
    )

    city: str = Field(min_length=1, description="目标城市")
    start_date: date = Field(description="出发日期")
    end_date: date = Field(description="返程日期")
    budget: float = Field(default=5000, ge=0, description="预算（元）")
    num_travelers: int = Field(default=1, ge=1, le=20, description="出行人数")
    preferences: list[str] = Field(
        default_factory=list, max_length=10,
        description="偏好标签，如 ['自然风光', '美食', '历史文化']"
    )
    use_mcp: bool = Field(default=True, description="true=高德MCP真实数据, false=内置mock数据")

    @field_validator("end_date")
    @classmethod
    def end_after_start(cls, v: date, info: Any) -> date:
        start = info.data.get("start_date")
        if start is not None and v < start:
            raise ValueError(f"end_date ({v}) cannot be before start_date ({start})")
        return v

    @property
    def days(self) -> int:
        return (self.end_date - self.start_date).days + 1


# ============================================================
# 响应模型
# ============================================================
class PlanTripResponse(BaseModel):
    """POST /api/plan-trip 响应体"""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(description="请求唯一 ID")
    success: bool = Field(default=True)
    elapsed_seconds: float = Field(ge=0, description="总耗时（秒）")
    mode: str = Field(description="数据模式: mock | mcp")
    planner: str = Field(description="规划器: deepseek | fallback")
    itinerary: Optional[dict[str, Any]] = Field(default=None, description="行程（Itinerary JSON）")
    error: str = Field(default="", description="错误信息")


class ErrorResponse(BaseModel):
    """统一错误响应"""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(default="")
    success: bool = Field(default=False)
    error: str = Field(description="错误描述")
    detail: str = Field(default="", description="详细错误信息")


# ============================================================
# 全局异常处理
# ============================================================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """捕获所有未处理异常，返回友好 JSON"""
    rid = getattr(request.state, "request_id", "")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            request_id=rid,
            error="internal_server_error",
            detail=str(exc),
        ).model_dump(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """HTTP 异常统一格式"""
    rid = getattr(request.state, "request_id", "")
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            request_id=rid,
            error="http_error",
            detail=exc.detail,
        ).model_dump(),
    )


# ============================================================
# 路由
# ============================================================

@app.get("/")
async def root() -> dict[str, Any]:
    """根路由 — API 文档"""
    return {
        "service": "LangGraph Travel Planner",
        "version": "1.0.0",
        "description": "基于 LangGraph + MCP 协议的多智能体旅行规划系统",
        "endpoints": {
            "POST /api/plan-trip": "旅行规划接口",
            "GET /api/demo-request": "查看示例请求体",
        },
        "features": {
            "langgraph": "StateGraph fan-out/fan-in 并行调度",
            "mcp": "高德地图 MCP Streamable HTTP 集成",
            "llm": "DeepSeek 行程规划（自动降级硬编码兜底）",
            "models": "17 个 Pydantic V2 模型，全链路类型校验",
            "dual_mode": "mock 离线模拟 / MCP 真实数据双模式",
        },
        "usage": {
            "mock_mode": "设置 use_mcp=false，无需 API Key",
            "mcp_mode": "设置 use_mcp=true，需 .env 配置 AMAP_API_KEY",
            "example": 'curl -X POST http://localhost:8000/api/plan-trip -H "Content-Type: application/json" -d \'{"city":"杭州","start_date":"2026-05-01","end_date":"2026-05-03","budget":5000,"num_travelers":2,"preferences":["自然风光","美食"],"use_mcp":false}\'',
        },
    }


@app.get("/api/demo-request")
async def demo_request() -> dict[str, Any]:
    """返回示例请求体"""
    return {
        "description": "复制此 JSON 到 POST /api/plan-trip 即可体验",
        "example": PlanTripRequest.model_json_schema().get("examples", [{}])[0] if PlanTripRequest.model_json_schema().get("examples") else {
            "city": "杭州",
            "start_date": "2026-05-01",
            "end_date": "2026-05-03",
            "budget": 5000,
            "num_travelers": 2,
            "preferences": ["自然风光", "历史文化", "美食"],
            "use_mcp": False,
        },
    }


@app.post("/api/plan-trip", response_model=PlanTripResponse)
async def plan_trip(body: PlanTripRequest, request: Request) -> PlanTripResponse:
    """
    旅行规划接口。

    流程：
    1. 校验入参（Pydantic 自动）
    2. 构造 TripState（TypedDict + Pydantic 双重约束）
    3. 设置 mock / MCP 模式
    4. 调用 LangGraph graph.ainvoke → 扇出并行 → 扇入聚合
    5. 返回完整 Itinerary JSON
    """
    rid = str(uuid.uuid4())[:8]
    request.state.request_id = rid
    total_start = time.perf_counter()

    # ---- 1. 设置数据模式 ----
    set_use_mcp(body.use_mcp)
    data_mode = "mcp" if body.use_mcp else "mock"

    # ---- 2. 构造 TripState ----
    internal_req = TravelRequest(
        city=body.city,
        start_date=body.start_date,
        end_date=body.end_date,
        budget=body.budget,
        preferences=body.preferences,
        num_travelers=body.num_travelers,
    )

    initial_state: dict[str, Any] = {
        "messages": [],
        "request": internal_req,
        "city": City(name=body.city, province=""),
        "attractions": None,
        "weather": None,
        "hotels": None,
        "itinerary": None,
        "current_step": "init",
        "error": None,
    }

    # ---- 3. 调用 LangGraph ----
    print(f"\n  [api] request_id={rid} city={body.city} dates={body.start_date}~{body.end_date} mode={data_mode}")

    final_state = await trip_graph.ainvoke(initial_state)

    total_elapsed = time.perf_counter() - total_start

    # ---- 4. 判断规划器类型 ----
    itinerary = final_state.get("itinerary")
    error = final_state.get("error")

    if error:
        raise HTTPException(status_code=500, detail=f"图执行错误: {error}")
    if itinerary is None:
        raise HTTPException(status_code=500, detail="聚合节点未产出 itinerary")

    planner = final_state.get("planner_used", "unknown")

    print(f"  [api] request_id={rid} DONE | elapsed={total_elapsed:.2f}s planner={planner} mode={data_mode}")

    return PlanTripResponse(
        request_id=rid,
        success=True,
        elapsed_seconds=round(total_elapsed, 3),
        mode=data_mode,
        planner=planner,
        itinerary=itinerary.model_dump(mode="json"),
    )


# ============================================================
# 前端页面
# ============================================================

@app.get("/ui", response_class=HTMLResponse)
async def ui_page() -> str:
    """自包含单页前端 — 输入目的地，查看行程"""
    return _UI_HTML


_UI_HTML: str = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LangGraph 多智能体旅行规划</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font:14px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f2f5;color:#333;min-height:100vh}
.header{background:linear-gradient(135deg,#2563eb,#1e40af);color:#fff;padding:24px;text-align:center}
.header h1{font-size:22px;margin-bottom:4px}.header p{opacity:.8;font-size:13px}
.container{max-width:900px;margin:0 auto;padding:20px}
.card{background:#fff;border-radius:10px;padding:24px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.card h2{font-size:16px;margin-bottom:16px;color:#1e40af}
.form-row{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.form-group{flex:1;min-width:120px}
.form-group label{display:block;font-size:12px;font-weight:600;margin-bottom:4px;color:#666}
.form-group input,.form-group select{width:100%;padding:8px 12px;border:1px solid #d1d5db;border-radius:6px;font-size:14px;outline:none;transition:border-color .2s}
.form-group input:focus,.form-group select:focus{border-color:#2563eb}
.check-row{display:flex;align-items:center;gap:16px;margin-top:8px}
.check-row label{display:flex;align-items:center;gap:6px;font-size:13px;cursor:pointer}
.btn{width:100%;padding:12px;background:linear-gradient(135deg,#2563eb,#1e40af);color:#fff;border:none;border-radius:8px;font-size:15px;font-weight:600;cursor:pointer;transition:opacity .2s;margin-top:12px}
.btn:hover{opacity:.9}.btn:disabled{opacity:.5;cursor:not-allowed}
.loading{display:none;text-align:center;padding:32px}
.loading.active{display:block}
.spinner{width:40px;height:40px;border:4px solid #e5e7eb;border-top:4px solid #2563eb;border-radius:50%;animation:spin 1s linear infinite;margin:0 auto 12px}
@keyframes spin{to{transform:rotate(360deg)}}
.error{background:#fef2f2;border:1px solid #fca5a5;color:#b91c1c;padding:12px;border-radius:8px;display:none;margin-bottom:16px}
.error.active{display:block}
.result{display:none}
.result.active{display:block}
.day-card{background:#f8fafc;border-radius:8px;padding:16px;margin-bottom:12px;border-left:3px solid #2563eb}
.day-card h3{font-size:15px;margin-bottom:8px;color:#1e40af}
.day-card .weather-tag{display:inline-block;background:#dbeafe;color:#1e40af;padding:2px 8px;border-radius:4px;font-size:12px;margin-left:8px}
.slot{margin:4px 0;font-size:13px}
.slot .label{display:inline-block;width:48px;color:#888;font-size:12px}
.hotel-row{margin-top:8px;font-size:13px;color:#555}
.notes{margin-top:6px;font-size:12px;color:#888}
.notes li{margin-left:16px}
.budget-table{width:100%;font-size:13px;border-collapse:collapse;margin-top:8px}
.budget-table td{padding:6px 8px;border-bottom:1px solid #f0f0f0}
.budget-table td:last-child{text-align:right;font-weight:600}
.tip-item{font-size:13px;padding:6px 0;border-bottom:1px solid #f0f0f0}
.tip-item .stars{color:#f59e0b;margin-right:4px}
.summary-bar{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;margin-bottom:16px}
.summary-bar span{background:#f0f2f5;padding:4px 12px;border-radius:4px}
</style>
</head>
<body>

<div class="header">
  <h1>LangGraph 多智能体旅行规划</h1>
  <p>LangGraph 扇出并行 + MCP高德地图 + DeepSeek 行程编排</p>
</div>

<div class="container">

  <!-- 表单 -->
  <div class="card">
    <h2>填写行程需求</h2>
    <form id="planForm">
      <div class="form-row">
        <div class="form-group">
          <label>城市 *</label>
          <input name="city" value="杭州" required placeholder="e.g. 北京, 杭州">
        </div>
        <div class="form-group">
          <label>出发日期 *</label>
          <input name="start_date" type="date" value="2026-05-01" required>
        </div>
        <div class="form-group">
          <label>返程日期 *</label>
          <input name="end_date" type="date" value="2026-05-02" required>
        </div>
      </div>
      <div class="form-row">
        <div class="form-group">
          <label>预算（元）</label>
          <input name="budget" type="number" value="3000" min="0">
        </div>
        <div class="form-group">
          <label>出行人数</label>
          <input name="num_travelers" type="number" value="2" min="1" max="20">
        </div>
        <div class="form-group">
          <label>偏好（逗号分隔）</label>
          <input name="preferences" value="自然风光,美食,历史文化" placeholder="e.g. 美食,户外,购物">
        </div>
      </div>
      <div class="check-row">
        <label><input type="radio" name="use_mcp" value="false" checked> Mock 模式（离线、无需密钥、速度快）</label>
        <label><input type="radio" name="use_mcp" value="true"> MCP 模式（实时高德地图数据）</label>
      </div>
      <button type="submit" class="btn" id="submitBtn">开始规划行程</button>
    </form>
  </div>

  <!-- Loading -->
  <div class="loading" id="loading">
    <div class="spinner"></div>
    <p id="loadingText">DeepSeek AI 正在规划行程...</p>
  </div>

  <!-- Error -->
  <div class="error" id="error"></div>

  <!-- Result -->
  <div class="result" id="result">
    <div class="card">
      <h2>行程概览</h2>
      <div class="summary-bar" id="summaryBar"></div>
      <div id="dailyPlans"></div>
    </div>
    <div class="card">
      <h2>预算明细</h2>
      <table class="budget-table" id="budgetTable"><tbody></tbody></table>
    </div>
    <div class="card">
      <h2>旅行贴士</h2>
      <div id="tipsList"></div>
    </div>
  </div>

</div>

<script>
const form = document.getElementById('planForm');
const loading = document.getElementById('loading');
const loadingText = document.getElementById('loadingText');
const errorDiv = document.getElementById('error');
const resultDiv = document.getElementById('result');
const submitBtn = document.getElementById('submitBtn');

const messages = [
  '正在查询高德地图景点数据...',
  '正在查询天气预报信息...',
  '正在搜索周边酒店...',
  'DeepSeek 正在编排行程方案...',
  '即将完成，整理最终结果...'
];
let msgIdx = -1;

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorDiv.classList.remove('active');
  resultDiv.classList.remove('active');
  loading.classList.add('active');
  submitBtn.disabled = true;

  msgIdx = -1;
  const msgTimer = setInterval(() => {
    msgIdx = (msgIdx + 1) % messages.length;
    loadingText.textContent = messages[msgIdx];
  }, 8000);

  try {
    const fd = new FormData(form);
    const body = {
      city: fd.get('city'),
      start_date: fd.get('start_date'),
      end_date: fd.get('end_date'),
      budget: Number(fd.get('budget')),
      num_travelers: Number(fd.get('num_travelers')),
      preferences: fd.get('preferences').split(',').map(s => s.trim()).filter(Boolean),
      use_mcp: fd.get('use_mcp') === 'true'
    };

    const resp = await fetch('/api/plan-trip', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });

    clearInterval(msgTimer);
    const data = await resp.json();

    if (!resp.ok || !data.success) {
      throw new Error(data.detail || data.error || '未知错误');
    }

    renderResult(data);
  } catch (err) {
    errorDiv.textContent = '出错了：' + err.message;
    errorDiv.classList.add('active');
  } finally {
    clearInterval(msgTimer);
    loading.classList.remove('active');
    submitBtn.disabled = false;
  }
});

function renderResult(data) {
  const it = data.itinerary;
  if (!it) { errorDiv.textContent='未返回有效行程数据'; errorDiv.classList.add('active'); return; }

  // 摘要栏
  document.getElementById('summaryBar').innerHTML =
    `<span>目的地: <b>${esc(it.city)}</b></span>` +
    `<span>日期: <b>${it.start_date} ~ ${it.end_date}</b></span>` +
    `<span>预估花费: <b>${it.total_estimated_cost} 元</b></span>` +
    `<span>数据模式: <b>${data.mode === 'mcp' ? 'MCP高德实时' : 'Mock模拟'}</b></span>` +
    `<span>规划引擎: <b>${data.planner === 'DeepSeek' ? 'DeepSeek AI' : '内置兜底'}</b></span>` +
    `<span>请求ID: <b>${data.request_id}</b></span>` +
    `<span>总耗时: <b>${data.elapsed_seconds}秒</b></span>`;

  // Weather
  if (it.weather_summary) {
    document.getElementById('summaryBar').innerHTML +=
      `<div style="margin-top:8px;font-size:12px;color:#666;width:100%">${esc(it.weather_summary)}</div>`;
  }

  // Daily plans
  let plansHtml = '';
  (it.daily_plans || []).forEach(dp => {
    const w = dp.weather || {};
    const h = dp.hotel || {};
    const weatherStr = w.day_weather ? ` ${w.day_weather} ${w.day_temp}C` : '';
    plansHtml += `<div class="day-card">
      <h3>第 ${dp.day} 天 (${dp.plan_date})<span class="weather-tag">${esc(weatherStr)}</span></h3>`;
    plansHtml += slotHtml('上午', dp.morning_sights);
    plansHtml += slotHtml('下午', dp.afternoon_sights);
    plansHtml += slotHtml('晚上', dp.evening_sights);
    if (h.name) plansHtml += `<div class="hotel-row">酒店: <b>${esc(h.name)}</b> ${h.avg_price ? h.avg_price+' 元/晚' : ''} ${h.star_level ? '★'.repeat(h.star_level) : ''}</div>`;
    if (dp.notes && dp.notes.length) {
      plansHtml += '<ul class="notes">';
      dp.notes.forEach(n => plansHtml += `<li>${esc(n)}</li>`);
      plansHtml += '</ul>';
    }
    plansHtml += '</div>';
  });
  document.getElementById('dailyPlans').innerHTML = plansHtml;

  // Budget
  let budgetHtml = '';
  (it.budget_items || []).forEach(bi => {
    budgetHtml += `<tr><td>${esc(bi.category)}</td><td>${esc(bi.description)}</td><td>${bi.amount} 元</td></tr>`;
  });
  document.getElementById('budgetTable').querySelector('tbody').innerHTML = budgetHtml;

  // Tips
  let tipsHtml = '';
  (it.tips || []).forEach(t => {
    tipsHtml += `<div class="tip-item"><span class="stars">${'★'.repeat(t.priority)}${'☆'.repeat(3-t.priority)}</span> [${esc(t.category)}] ${esc(t.content)}</div>`;
  });
  document.getElementById('tipsList').innerHTML = tipsHtml;

  resultDiv.classList.add('active');
  resultDiv.scrollIntoView({behavior:'smooth'});
}

function slotHtml(label, sights) {
  if (!sights || !sights.length) return '';
  const names = sights.map(s => esc(s.name)).join(', ');
  return `<div class="slot"><span class="label">${label}:</span> ${names}</div>`;
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = (s || '');
  return d.innerHTML;
}
</script>
</body>
</html>"""


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
    )
