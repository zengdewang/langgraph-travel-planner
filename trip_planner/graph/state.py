"""
graph/state.py —— Pydantic V2 数据模型 + LangGraph TripState（共 17 个模型）

设计说明（面试讲解用）：
1. 全链路类型安全：请求入参→Agent 输出→State 流转→响应出参，每层 Pydantic 校验
2. TypedDict + Pydantic V2 双重约束：结构用 TypedDict，数据用 Pydantic 模型实例，禁用裸 dict
3. 扇出并行 fan-out → 扇入聚合 fan-in：3 个 Agent 结果用统一的 AgentResult 包装
4. 17 个模型覆盖：GeoCoord / TravelRequest / City / Attraction / AttractionList /
   DailyWeather / WeatherForecast / Hotel / HotelList / Restaurant / RouteInfo /
   DayPlan / Itinerary / BudgetItem / TravelTip / AgentResult / TravelResponse
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ============================================================
# 1. GeoCoord — 地理坐标（复用基础模型）
# ============================================================
class GeoCoord(BaseModel):
    """经纬度坐标，高德地图 API 返回的标准坐标"""

    model_config = ConfigDict(
        frozen=True,  # 坐标不可变，避免意外修改
        extra="forbid",
        json_schema_extra={"example": {"lng": 116.397128, "lat": 39.916527}},
    )

    lng: float = Field(description="经度（longitude）", ge=-180, le=180)
    lat: float = Field(description="纬度（latitude）", ge=-90, le=90)

    def __str__(self) -> str:
        return f"{self.lng},{self.lat}"


# ============================================================
# 2. TravelRequest — API 请求入参
# ============================================================
class TravelRequest(BaseModel):
    """用户发起旅行规划请求"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "city": "杭州",
                "start_date": "2026-05-01",
                "end_date": "2026-05-03",
                "budget": 3000,
                "preferences": ["自然风光", "美食"],
                "num_travelers": 2,
            }
        },
    )

    city: str = Field(min_length=1, description="目标城市名称")
    start_date: date = Field(description="出发日期")
    end_date: date = Field(description="返程日期")
    budget: float = Field(default=0.0, ge=0, description="预算总额（元）")
    preferences: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="偏好标签，如 ['自然风光', '美食', '历史文化']",
    )
    num_travelers: int = Field(default=1, ge=1, le=20, description="出行人数")

    @field_validator("end_date")
    @classmethod
    def validate_date_range(cls, v: date, info: Any) -> date:
        """确保 end_date >= start_date"""
        start = info.data.get("start_date")
        if start is not None and v < start:
            raise ValueError(f"返程日期 ({v}) 不能早于出发日期 ({start})")
        return v

    @property
    def days(self) -> int:
        """出行天数（含首尾）"""
        return (self.end_date - self.start_date).days + 1


# ============================================================
# 3. City — 城市基础信息
# ============================================================
class City(BaseModel):
    """目的地城市信息，由 MCP 高德地图查询填充"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="城市名称")
    adcode: str = Field(default="", description="高德地图行政区划代码（6位）")
    center: Optional[GeoCoord] = Field(default=None, description="城市中心经纬度")
    province: str = Field(default="", description="所在省份/直辖市")


# ============================================================
# 4. Attraction — 景点
# ============================================================
class Attraction(BaseModel):
    """单个景点，景点 Agent 通过高德 POI 搜索获取"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="景点名称")
    address: str = Field(default="", description="详细地址")
    location: Optional[GeoCoord] = Field(default=None, description="经纬度坐标")
    category: str = Field(default="", description="POI 分类，如 '风景名胜'、'公园广场'")
    rating: Optional[float] = Field(default=None, ge=0, le=5, description="评分 (0-5)")
    price: float = Field(default=0.0, ge=0, description="门票价格（元）")
    open_time: str = Field(default="", description="营业/开放时间描述")
    intro: str = Field(default="", description="景点简介")
    photos: list[str] = Field(default_factory=list, description="图片 URL 列表")
    poi_id: str = Field(default="", description="高德地图 POI 唯一 ID")


# ============================================================
# 5. AttractionList — 景点集合
# ============================================================
class AttractionList(BaseModel):
    """景点 Agent 的完整输出：城市景点集合"""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="所在城市")
    items: list[Attraction] = Field(
        default_factory=list, max_length=20, description="景点列表"
    )
    total_count: int = Field(default=0, ge=0, description="景点总数")


# ============================================================
# 6. DailyWeather — 单日天气
# ============================================================
class DailyWeather(BaseModel):
    """单日天气预报"""

    model_config = ConfigDict(extra="forbid")

    forecast_date: date = Field(description="预报日期")
    day_weather: str = Field(default="", description="白天天气现象（如 '晴'、'多云'）")
    night_weather: str = Field(default="", description="夜间天气现象")
    day_temp: float = Field(default=0.0, description="白天温度（℃）")
    night_temp: float = Field(default=0.0, description="夜间温度（℃）")
    wind_direction: str = Field(default="", description="风向")
    wind_power: str = Field(default="", description="风力等级")
    humidity: Optional[float] = Field(default=None, ge=0, le=100, description="相对湿度 (%)")
    report_time: Optional[datetime] = Field(default=None, description="预报发布时间")


# ============================================================
# 7. WeatherForecast — 多日天气预报
# ============================================================
class WeatherForecast(BaseModel):
    """天气 Agent 的完整输出：多日天气预报集合"""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="城市名称")
    adcode: str = Field(default="", description="高德行政区划代码")
    daily: list[DailyWeather] = Field(
        default_factory=list, max_length=7, description="每日天气预报（最多7天）"
    )
    update_time: Optional[datetime] = Field(default=None, description="数据更新时间")


# ============================================================
# 8. Hotel — 酒店
# ============================================================
class Hotel(BaseModel):
    """单个酒店，酒店 Agent 通过高德 POI 搜索获取"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="酒店名称")
    address: str = Field(default="", description="详细地址")
    location: Optional[GeoCoord] = Field(default=None, description="经纬度坐标")
    star_level: Optional[int] = Field(default=None, ge=1, le=5, description="星级 (1-5)")
    rating: Optional[float] = Field(default=None, ge=0, le=5, description="用户评分 (0-5)")
    avg_price: float = Field(default=0.0, ge=0, description="均价（元/晚）")
    price_range: str = Field(default="", description="价格区间描述，如 '300-500元'")
    tel: str = Field(default="", description="联系电话")
    facilities: list[str] = Field(default_factory=list, description="设施：WiFi/停车场/泳池等")
    photos: list[str] = Field(default_factory=list, description="图片 URL 列表")
    poi_id: str = Field(default="", description="高德 POI ID")


# ============================================================
# 9. HotelList — 酒店集合
# ============================================================
class HotelList(BaseModel):
    """酒店 Agent 的完整输出：城市酒店集合"""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="所在城市")
    items: list[Hotel] = Field(default_factory=list, max_length=10, description="酒店列表")
    total_count: int = Field(default=0, ge=0, description="酒店总数")


# ============================================================
# 10. Restaurant — 餐饮推荐
# ============================================================
class Restaurant(BaseModel):
    """餐饮/美食推荐"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="餐厅名称")
    address: str = Field(default="", description="详细地址")
    location: Optional[GeoCoord] = Field(default=None, description="经纬度坐标")
    cuisine: str = Field(default="", description="菜系，如 '杭帮菜'、'川菜'、'粤菜'")
    avg_price: float = Field(default=0.0, ge=0, description="人均消费（元）")
    rating: Optional[float] = Field(default=None, ge=0, le=5, description="评分")
    recommended: list[str] = Field(default_factory=list, description="推荐菜品/招牌菜")
    open_time: str = Field(default="", description="营业时间")


# ============================================================
# 11. RouteInfo — 出行路径
# ============================================================
class RouteInfo(BaseModel):
    """两点间的出行路径，由高德地图路径规划 API 返回"""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_place: str = Field(alias="from", description="起点名称")
    to_place: str = Field(description="终点名称")
    transport_mode: Literal["driving", "walking", "transit", "bicycling"] = Field(
        default="driving", description="出行方式"
    )
    distance: float = Field(default=0.0, ge=0, description="距离（米）")
    duration: float = Field(default=0.0, ge=0, description="预计耗时（秒）")
    description: str = Field(default="", description="路线描述文字")
    polyline: str = Field(default="", description="路线折线坐标（高德格式）")


# ============================================================
# 12. DayPlan — 单日行程安排
# ============================================================
class DayPlan(BaseModel):
    """每日详细行程，聚合规划节点生成"""

    model_config = ConfigDict(extra="forbid")

    day: int = Field(ge=1, description="第几天（从1开始）")
    plan_date: date = Field(description="日期")
    morning_sights: list[Attraction] = Field(default_factory=list, description="上午景点")
    afternoon_sights: list[Attraction] = Field(default_factory=list, description="下午景点")
    evening_sights: list[Attraction] = Field(default_factory=list, description="晚上景点/活动")
    restaurants: list[Restaurant] = Field(default_factory=list, description="推荐餐厅")
    routes: list[RouteInfo] = Field(default_factory=list, description="景点间路线")
    hotel: Optional[Hotel] = Field(default=None, description="当晚入住酒店")
    weather: Optional[DailyWeather] = Field(default=None, description="当日天气")
    notes: list[str] = Field(default_factory=list, description="当日注意事项")


# ============================================================
# 13. Itinerary — 完整旅行行程
# ============================================================
class Itinerary(BaseModel):
    """聚合规划节点的最终产物：完整多日行程"""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="目的地城市")
    start_date: date = Field(description="出发日期")
    end_date: date = Field(description="返程日期")
    daily_plans: list[DayPlan] = Field(default_factory=list, description="每日行程安排")
    weather_summary: str = Field(default="", description="全程天气概述")
    total_estimated_cost: float = Field(default=0.0, ge=0, description="预估总花费（元）")
    budget_items: list["BudgetItem"] = Field(default_factory=list, description="费用明细清单")
    tips: list["TravelTip"] = Field(default_factory=list, description="综合旅行建议")
    generated_at: Optional[datetime] = Field(default=None, description="行程生成时间")


# ============================================================
# 14. BudgetItem — 费用明细项
# ============================================================
class BudgetItem(BaseModel):
    """单笔消费/预算项"""

    model_config = ConfigDict(extra="forbid")

    category: Literal["交通", "住宿", "餐饮", "门票", "购物", "其他"] = Field(
        description="消费类别"
    )
    description: str = Field(min_length=1, description="明细描述")
    amount: float = Field(ge=0, description="金额（元）")
    day: Optional[int] = Field(default=None, ge=1, description="关联第几天")


# ============================================================
# 15. TravelTip — 旅行建议/贴士
# ============================================================
class TravelTip(BaseModel):
    """综合旅行建议"""

    model_config = ConfigDict(extra="forbid")

    category: Literal["交通", "天气", "安全", "美食", "购物", "文化", "通用"] = Field(
        description="建议类别"
    )
    content: str = Field(min_length=1, description="建议内容")
    priority: int = Field(default=1, ge=1, le=3, description="优先级 1=重要, 2=建议, 3=可选")


# ============================================================
# 16. AgentResult — 单个 Agent 执行结果
# ============================================================
class AgentResult(BaseModel):
    """
    扇出并行阶段每个 Agent 的统一输出包装。

    设计目的：
    - 3个 Agent（景点/天气/酒店）并行执行后各自产出 AgentResult
    - 扇入聚合节点读取 AgentResult，校验 status，汇总 data
    - elapsed 用于验证并行加速比（串行 6s → 并行 2.5s）
    """

    model_config = ConfigDict(extra="forbid")

    agent_name: Literal["attraction", "weather", "hotel"] = Field(description="Agent 名称")
    status: Literal["ok", "error"] = Field(default="ok", description="执行状态")
    data: Optional[AttractionList | WeatherForecast | HotelList] = Field(
        default=None, description="Agent 输出数据"
    )
    error: str = Field(default="", description="错误信息（status='error' 时有值）")
    elapsed_seconds: float = Field(default=0.0, ge=0, description="Agent 执行耗时（秒）")


# ============================================================
# 17. TravelResponse — API 最终响应
# ============================================================
class TravelResponse(BaseModel):
    """FastAPI 接口最终返回体"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "success": True,
                "itinerary": "...",
                "agents_elapsed": {"attraction": 1.2, "weather": 0.8, "hotel": 1.5},
                "total_elapsed": 2.5,
            }
        },
    )

    success: bool = Field(default=True, description="是否成功")
    itinerary: Optional[Itinerary] = Field(default=None, description="完整行程")
    error: str = Field(default="", description="错误信息（success=False 时有值）")
    agents_elapsed: dict[str, float] = Field(
        default_factory=dict, description="各 Agent 耗时（秒），用于验证并行效果"
    )
    total_elapsed: float = Field(default=0.0, ge=0, description="总耗时（秒）")


# ============================================================
# TripState — LangGraph TypedDict 全局状态
# ============================================================
class TripState(TypedDict, total=False):
    """
    LangGraph StateGraph 全局共享状态 / 状态机。

    【双重约束设计（面试要点）】
    - 结构层：TypedDict 定义字段名 + 类型提示，LangGraph 用它做 reducer 分发
    - 数据层：每个复杂字段的值都是 Pydantic 模型实例，读写时自动校验
    - 禁止在节点中创建裸 dict 作为中间状态

    【状态机流转】
    current_step: "init" → "fanout" → "aggregate" → "done"

    【扇出并行 → 扇入聚合数据流】
    1. init:      填充 request + city, current_step="init"
    2. fanout:    3个Agent并行执行，各自写入自己的结果字段
       - AttractionAgent → attractions
       - WeatherAgent    → weather
       - HotelAgent      → hotels
    3. aggregate: 读取3个Agent结果 → LLM规划 → 写入 itinerary
    4. done:      itinerary 就绪，等待 API 返回
    """

    # ---- LLM 对话历史（LangGraph add_messages reducer 自动管理）----
    messages: Annotated[list, add_messages]

    # ---- 用户输入（init 节点填充）----
    request: TravelRequest
    city: City

    # ---- 3 个 Agent 扇出结果（fanout 阶段填写）----
    attractions: Optional[AttractionList]
    weather: Optional[WeatherForecast]
    hotels: Optional[HotelList]

    # ---- 聚合规划产物（aggregate 节点填写）----
    itinerary: Optional[Itinerary]

    # ---- 流程控制 ----
    current_step: str  # init / fanout / aggregate / done
    error: Optional[str]
    planner_used: str  # "DeepSeek" | "fallback" | ""


# ============================================================
# 模型注册表（面试演示用：一行查看全部17个模型）
# ============================================================
ALL_MODELS: list[type[BaseModel]] = [
    GeoCoord,
    TravelRequest,
    City,
    Attraction,
    AttractionList,
    DailyWeather,
    WeatherForecast,
    Hotel,
    HotelList,
    Restaurant,
    RouteInfo,
    DayPlan,
    Itinerary,
    BudgetItem,
    TravelTip,
    AgentResult,
    TravelResponse,
]

__all__ = [
    # 17 个 Pydantic 模型
    "GeoCoord",           #  1
    "TravelRequest",      #  2
    "City",               #  3
    "Attraction",         #  4
    "AttractionList",     #  5
    "DailyWeather",       #  6
    "WeatherForecast",    #  7
    "Hotel",              #  8
    "HotelList",          #  9
    "Restaurant",         # 10
    "RouteInfo",          # 11
    "DayPlan",            # 12
    "Itinerary",          # 13
    "BudgetItem",         # 14
    "TravelTip",          # 15
    "AgentResult",        # 16
    "TravelResponse",     # 17
    # TripState TypedDict
    "TripState",
    # 工具
    "ALL_MODELS",
]
