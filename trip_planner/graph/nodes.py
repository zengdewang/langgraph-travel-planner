"""
graph/nodes.py —— 4 个 LangGraph 节点函数

节点设计（面试讲解用）：
1. spot_agent_node   — 景点搜索 Agent → AttractionList（MCP 高德 POI 搜索 / mock 兜底）
2. weather_agent_node — 天气查询 Agent → WeatherForecast（MCP 高德天气 / mock 兜底）
3. hotel_agent_node   — 酒店推荐 Agent → HotelList（MCP 高德 POI 搜索 / mock 兜底）
4. aggregate_planner_node — 扇入聚合节点，等待 3 个 Agent 全部完成 → LLM 生成 Itinerary

【MCP 模式 vs Mock 模式】
- USE_MCP=True：调用高德 MCP 工具获取真实数据，失败时自动 fallback 到 mock
- USE_MCP=False：使用内置 mock 数据 + asyncio.sleep 模拟延迟，方便离线调试

【并行关键】
3 个 Agent 节点在同一超步并行执行，聚合节点在全部完成后扇入。
graph_builder.py 的并行调度逻辑不变。
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import date, datetime, timedelta
from typing import Any

from .state import (
    TripState,
    Attraction,
    AttractionList,
    BudgetItem,
    DailyWeather,
    DayPlan,
    GeoCoord,
    Hotel,
    HotelList,
    Itinerary,
    Restaurant,
    RouteInfo,
    TravelRequest,
    TravelTip,
    WeatherForecast,
)

# ---- 运行模式 ----
USE_MCP: bool = os.getenv("USE_MCP", "").lower() in ("1", "true", "yes")

# 详情并发控制：最多同时5个 detail 请求，避免打爆 API
_DETAIL_SEMAPHORE = asyncio.Semaphore(5)


def set_use_mcp(value: bool) -> None:
    """切换 MCP / Mock 模式（由 test_graph.py 调用）"""
    global USE_MCP
    USE_MCP = value


# ============================================================
# 内部工具：MCP 原始数据 → Pydantic 模型解析
# ============================================================

# ---- POI 分类码 → 中文名映射 ----
_TYPECODE_MAP: dict[str, str] = {
    "110000": "风景名胜", "110100": "公园广场", "110200": "旅游景点",
    "140000": "文化场馆", "140100": "博物馆", "140200": "展览馆",
    "100000": "住宿服务", "100100": "星级酒店", "100200": "经济型酒店",
}


def _parse_poi_to_attraction(raw: dict[str, Any]) -> Attraction | None:
    """将高德 MCP POI 搜索结果转为 Attraction"""
    name = str(raw.get("name", "")).strip()
    if not name:
        return None

    # typecode → 分类名
    typecode = str(raw.get("typecode", ""))
    category = _TYPECODE_MAP.get(typecode, typecode)

    # 照片（可能是单张 URL 字符串）
    photo = raw.get("photo", "")
    photos: list[str] = [photo] if photo else []

    return Attraction(
        name=name,
        address=str(raw.get("address", "")),
        location=None,  # text_search 不返回坐标，需要 search_detail
        category=category,
        rating=None,
        price=0.0,
        open_time="",
        intro="",
        photos=photos,
        poi_id=str(raw.get("id", "")),
    )


def _parse_poi_to_hotel(raw: dict[str, Any]) -> Hotel | None:
    """将高德 MCP POI 搜索结果转为 Hotel"""
    name = str(raw.get("name", "")).strip()
    if not name:
        return None

    typecode = str(raw.get("typecode", ""))
    # 推断星级
    star: int | None = None
    if "100100" in typecode:
        star = 5  # 星级酒店
    elif "100200" in typecode:
        star = 3  # 经济型酒店

    photo = raw.get("photo", "")
    photos: list[str] = [photo] if photo else []

    return Hotel(
        name=name,
        address=str(raw.get("address", "")),
        location=None,
        star_level=star,
        rating=None,
        avg_price=0.0,
        price_range="",
        tel="",
        facilities=[],
        photos=photos,
        poi_id=str(raw.get("id", "")),
    )


def _parse_weather_to_daily(raw: dict[str, Any]) -> DailyWeather | None:
    """将高德天气 MCP 返回的单日 dict 转为 DailyWeather"""
    try:
        date_str = raw.get("date", "") or raw.get("forecast_date", "")
        if not date_str:
            return None
        forecast_date = date.fromisoformat(str(date_str).split(" ")[0].split("T")[0])
    except (ValueError, TypeError):
        return None

    def _to_float(val: Any) -> float:
        try:
            return float(val)
        except (ValueError, TypeError):
            return 0.0

    return DailyWeather(
        forecast_date=forecast_date,
        day_weather=str(raw.get("dayweather", raw.get("day_weather", ""))),
        night_weather=str(raw.get("nightweather", raw.get("night_weather", ""))),
        day_temp=_to_float(raw.get("daytemp_float", raw.get("daytemp", raw.get("day_temp", 0)))),
        night_temp=_to_float(raw.get("nighttemp_float", raw.get("nighttemp", raw.get("night_temp", 0)))),
        wind_direction=str(raw.get("daywind", raw.get("wind_direction", ""))),
        wind_power=str(raw.get("daypower", raw.get("wind_power", ""))),
        humidity=None,
        report_time=datetime.now(),
    )


# ============================================================
# 内部工具：POI 详情富化（maps_search_detail）
# ============================================================

async def _enrich_attraction_with_detail(attraction: Attraction) -> None:
    """
    调用 maps_search_detail 补全景点坐标、票价、评分。

    失败则保留原值，不中断流程。
    """
    if not attraction.poi_id:
        return

    async with _DETAIL_SEMAPHORE:
        try:
            try:
                from trip_planner.amap_mcp.amap_server import get_amap_manager
            except ImportError:
                from amap_mcp.amap_server import get_amap_manager
            manager = await get_amap_manager()
            detail = await manager.get_poi_detail(attraction.poi_id)
        except Exception:
            return  # 失败不中断

    if detail is None:
        return

    # --- 坐标 ---
    loc_str = str(detail.get("location", ""))
    if loc_str and "," in loc_str:
        try:
            lng_str, lat_str = loc_str.split(",", 1)
            attraction.location = GeoCoord(lng=float(lng_str), lat=float(lat_str))
        except (ValueError, TypeError):
            pass

    # --- 评分 ---
    rating_str = str(detail.get("rating", ""))
    if rating_str:
        try:
            attraction.rating = float(rating_str)
        except (ValueError, TypeError):
            pass

    # --- 票价 ---
    cost_str = str(detail.get("cost", "")).strip()
    if cost_str:
        try:
            attraction.price = float(cost_str)
        except (ValueError, TypeError):
            pass

    # --- 营业时间 ---
    opentime = str(detail.get("opentime2", "") or detail.get("open_time", ""))
    if opentime:
        attraction.open_time = opentime


async def _enrich_hotel_with_detail(hotel: Hotel) -> None:
    """
    调用 maps_search_detail 补全酒店坐标、价格、星级、电话。

    失败则保留原值，不中断流程。
    """
    if not hotel.poi_id:
        return

    async with _DETAIL_SEMAPHORE:
        try:
            try:
                from trip_planner.amap_mcp.amap_server import get_amap_manager
            except ImportError:
                from amap_mcp.amap_server import get_amap_manager
            manager = await get_amap_manager()
            detail = await manager.get_poi_detail(hotel.poi_id)
        except Exception:
            return

    if detail is None:
        return

    # --- 坐标 ---
    loc_str = str(detail.get("location", ""))
    if loc_str and "," in loc_str:
        try:
            lng_str, lat_str = loc_str.split(",", 1)
            hotel.location = GeoCoord(lng=float(lng_str), lat=float(lat_str))
        except (ValueError, TypeError):
            pass

    # --- 星级 ---
    star_str = str(detail.get("star", ""))
    if star_str:
        try:
            hotel.star_level = int(star_str)
        except (ValueError, TypeError):
            pass

    # --- 评分 ---
    rating_str = str(detail.get("rating", ""))
    if rating_str:
        try:
            hotel.rating = float(rating_str)
        except (ValueError, TypeError):
            pass

    # --- 房价 ---
    price_str = (str(detail.get("lowest_price", "")) or str(detail.get("cost", ""))).strip()
    if price_str:
        try:
            hotel.avg_price = float(price_str)
            hotel.price_range = f"{price_str}元起"
        except (ValueError, TypeError):
            pass

    # --- 电话 ---
    tel_str = str(detail.get("tel", "") or detail.get("telephone", ""))
    if tel_str:
        hotel.tel = tel_str


async def _enrich_batch(items: list, enrich_fn, max_enrich: int, label: str) -> None:
    """
    并行调用详情接口，富化前 max_enrich 条记录。

    使用 asyncio.gather 并发，单条失败不影响其他。
    """
    if not items:
        return
    to_enrich = items[:max_enrich]
    if not to_enrich:
        return

    start = time.perf_counter()
    results = await asyncio.gather(
        *(enrich_fn(item) for item in to_enrich),
        return_exceptions=True,
    )
    ok = sum(1 for r in results if r is None)  # enrich returns None on success
    fail = sum(1 for r in results if isinstance(r, Exception))
    elapsed = time.perf_counter() - start
    if ok > 0 or fail > 0:
        print(f"  [{label}] detail enrich: {ok} ok, {fail} fail in {elapsed:.2f}s")

_MOCK_SPOTS: dict[str, list[dict[str, Any]]] = {
    "杭州": [
        {"name": "西湖", "category": "风景名胜", "rating": 4.8, "price": 0,
         "address": "杭州市西湖区龙井路1号", "lng": 120.147, "lat": 30.243,
         "intro": "中国十大风景名胜之一，被誉为'人间天堂'。", "open_time": "全天开放"},
        {"name": "灵隐寺", "category": "寺庙教堂", "rating": 4.6, "price": 75,
         "address": "杭州市西湖区法云弄1号", "lng": 120.101, "lat": 30.243,
         "intro": "中国佛教禅宗十大古刹之一。", "open_time": "07:00-18:00"},
        {"name": "雷峰塔", "category": "风景名胜", "rating": 4.5, "price": 40,
         "address": "杭州市西湖区南山路15号", "lng": 120.151, "lat": 30.231,
         "intro": "西湖标志性建筑，白蛇传传说发源地。", "open_time": "08:00-20:30"},
        {"name": "西溪国家湿地公园", "category": "公园广场", "rating": 4.4, "price": 80,
         "address": "杭州市西湖区天目山路518号", "lng": 120.073, "lat": 30.270,
         "intro": "中国首个国家湿地公园。", "open_time": "08:00-17:30"},
        {"name": "宋城", "category": "主题公园", "rating": 4.3, "price": 320,
         "address": "杭州市西湖区之江路148号", "lng": 120.098, "lat": 30.195,
         "intro": "大型宋代文化主题公园。", "open_time": "09:00-21:00"},
        {"name": "龙井村茶园", "category": "风景名胜", "rating": 4.2, "price": 0,
         "address": "杭州市西湖区龙井路88号", "lng": 120.119, "lat": 30.222,
         "intro": "龙井茶原产地，可体验采茶、炒茶。", "open_time": "08:00-17:00"},
        {"name": "河坊街", "category": "特色商业街", "rating": 4.1, "price": 0,
         "address": "杭州市上城区河坊街", "lng": 120.172, "lat": 30.242,
         "intro": "杭州历史文化街区。", "open_time": "全天开放"},
        {"name": "千岛湖景区", "category": "风景名胜", "rating": 4.7, "price": 150,
         "address": "杭州市淳安县千岛湖镇", "lng": 119.044, "lat": 29.609,
         "intro": "首批国家5A级旅游景区。", "open_time": "08:00-17:00"},
    ],
}
_DEFAULT_SPOTS = _MOCK_SPOTS.get("杭州", _MOCK_SPOTS["杭州"])


def _mock_attractions(city: str) -> AttractionList:
    """生成模拟景点列表（仅限硬编码城市；未知城市返回空列表）"""
    raw_list = _MOCK_SPOTS.get(city, [])
    if not raw_list:
        print(f"  [mock] city '{city}' not in mock database, returning empty list")
    items: list[Attraction] = []
    for i, raw in enumerate(raw_list):
        items.append(Attraction(
            name=raw["name"], category=raw["category"], rating=raw["rating"],
            price=raw["price"], address=raw["address"],
            location=GeoCoord(lng=raw["lng"], lat=raw["lat"]),
            intro=raw["intro"], open_time=raw["open_time"],
            poi_id=f"B0{i:04d}",
        ))
    return AttractionList(city=city, items=items, total_count=len(items))


def _mock_weather(city: str, start: date, days: int) -> WeatherForecast:
    """生成模拟天气预报"""
    weather_types = [
        ("晴", "晴", 28.0, 18.0), ("多云", "阴", 26.0, 17.0),
        ("小雨", "多云", 24.0, 16.0), ("晴", "晴", 29.0, 19.0),
        ("多云", "小雨", 25.0, 15.0),
    ]
    daily: list[DailyWeather] = []
    for i in range(min(days, 5)):
        wt = weather_types[i]
        daily.append(DailyWeather(
            forecast_date=start + timedelta(days=i),
            day_weather=wt[0], night_weather=wt[1],
            day_temp=wt[2], night_temp=wt[3],
            wind_direction="东南风" if i % 2 == 0 else "西北风",
            wind_power=f"{2 + i % 3}级",
            humidity=60.0 + i * 5, report_time=datetime.now(),
        ))
    return WeatherForecast(city=city, adcode="", daily=daily, update_time=datetime.now())


_MOCK_HOTELS: dict[str, list[dict[str, Any]]] = {
    "杭州": [
        {"name": "杭州西湖希尔顿酒店", "star": 5, "rating": 4.7, "price": 850,
         "address": "杭州市上城区湖滨路28号", "lng": 120.163, "lat": 30.253,
         "tel": "0571-88888888", "facilities": ["WiFi", "泳池", "健身房", "商务中心", "停车场"]},
        {"name": "杭州香格里拉饭店", "star": 5, "rating": 4.8, "price": 1200,
         "address": "杭州市西湖区北山路78号", "lng": 120.141, "lat": 30.253,
         "tel": "0571-87977951", "facilities": ["WiFi", "泳池", "SPA", "行政酒廊", "停车场"]},
        {"name": "全季酒店(西湖店)", "star": 3, "rating": 4.3, "price": 380,
         "address": "杭州市西湖区教工路36号", "lng": 120.136, "lat": 30.281,
         "tel": "0571-86836666", "facilities": ["WiFi", "洗衣房", "商务中心"]},
        {"name": "如家商旅(武林广场店)", "star": 2, "rating": 4.0, "price": 220,
         "address": "杭州市下城区武林路300号", "lng": 120.166, "lat": 30.267,
         "tel": "0571-85161188", "facilities": ["WiFi", "行李寄存"]},
    ],
}
_DEFAULT_HOTELS = _MOCK_HOTELS.get("杭州", _MOCK_HOTELS["杭州"])


def _mock_hotels(city: str) -> HotelList:
    """生成模拟酒店列表（仅限硬编码城市；未知城市返回空列表）"""
    raw_list = _MOCK_HOTELS.get(city, [])
    if not raw_list:
        print(f"  [mock] city '{city}' not in mock database, returning empty list")
    items: list[Hotel] = []
    for raw in raw_list:
        items.append(Hotel(
            name=raw["name"], star_level=raw["star"], rating=raw["rating"],
            avg_price=raw["price"], price_range=f"{raw['price']}-{raw['price'] + 200}元",
            address=raw["address"],
            location=GeoCoord(lng=raw["lng"], lat=raw["lat"]),
            tel=raw["tel"], facilities=raw["facilities"],
        ))
    return HotelList(city=city, items=items, total_count=len(items))


# ============================================================
# 内部工具：行程规划（LLM 优先 + 硬编码兜底）
# ============================================================

# ---- 硬编码兜底 ----

def _build_itinerary(
    req: TravelRequest,
    attractions: AttractionList,
    weather: WeatherForecast,
    hotels: HotelList,
) -> Itinerary:
    """基于 3 个 Agent 结果生成完整行程（模拟 LLM 规划）"""
    sorted_spots = sorted(attractions.items, key=lambda x: x.rating or 0, reverse=True)
    max_spots = min(len(sorted_spots), req.days * 3)
    selected = sorted_spots[:max_spots]

    daily_plans: list[DayPlan] = []
    spot_idx = 0
    for d in range(req.days):
        plan_date = req.start_date + timedelta(days=d)
        morning: list[Attraction] = []
        afternoon: list[Attraction] = []
        evening: list[Attraction] = []

        if spot_idx < len(selected):
            morning = [selected[spot_idx]]
            spot_idx += 1
        if spot_idx < len(selected):
            afternoon = [selected[spot_idx]]
            spot_idx += 1
        if spot_idx < len(selected) and d == req.days - 1:
            evening = [selected[spot_idx]]
            spot_idx += 1

        day_weather: DailyWeather | None = None
        for dw in weather.daily:
            if dw.forecast_date == plan_date:
                day_weather = dw
                break
        # 日期不匹配时按索引兜底（高德API仅返回当期预报）
        if day_weather is None and d < len(weather.daily):
            day_weather = weather.daily[d]

        hotel = hotels.items[d % len(hotels.items)] if hotels.items else None

        notes: list[str] = []
        if day_weather:
            if "雨" in day_weather.day_weather:
                notes.append("今日有雨，建议携带雨具，优先安排室内景点")
            if day_weather.day_temp > 30:
                notes.append("气温较高，注意防暑补水")
        if morning:
            notes.append(f"上午 {morning[0].open_time} 前可到达 {morning[0].name}")

        daily_plans.append(DayPlan(
            day=d + 1, plan_date=plan_date,
            morning_sights=morning, afternoon_sights=afternoon, evening_sights=evening,
            restaurants=[], routes=[], hotel=hotel, weather=day_weather, notes=notes,
        ))

    total_tickets = sum(s.price for s in selected) * req.num_travelers
    total_hotel = sum(h.avg_price for h in hotels.items[:req.days]) * req.num_travelers
    budget_items: list[BudgetItem] = [
        BudgetItem(category="门票", description=f"{len(selected)}个景点门票", amount=total_tickets),
        BudgetItem(category="住宿", description=f"{req.days}晚酒店", amount=total_hotel),
        BudgetItem(category="餐饮", description=f"每日三餐 x {req.days}天", amount=150 * req.days * req.num_travelers),
        BudgetItem(category="交通", description="市内交通", amount=50 * req.days * req.num_travelers),
    ]

    tips: list[TravelTip] = [
        TravelTip(category="天气", content="出行前再次确认天气预报，早晚温差较大，建议带薄外套。", priority=1),
        TravelTip(category="交通", content="景区周末可能限行，建议乘坐地铁+共享单车游览。", priority=1),
        TravelTip(category="美食", content="必尝当地特色美食，避开景区周边高价餐厅。", priority=2),
        TravelTip(category="文化", content="参观宗教场所请保持安静。", priority=2),
        TravelTip(category="购物", content="特产建议在正规商店购买，比景区商铺便宜。", priority=3),
    ]
    if req.budget > 0:
        total_cost = total_tickets + total_hotel + 150 * req.days * req.num_travelers
        tips.append(TravelTip(
            category="通用",
            content=f"您的预算为 {req.budget:.0f} 元，预估总花费 {total_cost:.0f} 元。",
            priority=1,
        ))

    first_weather = weather.daily[0] if weather.daily else None
    return Itinerary(
        city=req.city, start_date=req.start_date, end_date=req.end_date,
        daily_plans=daily_plans,
        weather_summary=(
            f"{req.city}未来{req.days}天以{first_weather.day_weather if first_weather else '晴'}为主，"
            f"气温{first_weather.night_temp if first_weather else 15}°C ~ "
            f"{first_weather.day_temp if first_weather else 28}°C，适宜出游。"
        ),
        total_estimated_cost=total_tickets + total_hotel + 150 * req.days * req.num_travelers,
        budget_items=budget_items, tips=tips, generated_at=datetime.now(),
    )


# ---- LLM 规划器（DeepSeek） ----

# LLM 输出的简化结构（仅名称/字符串，LLM 不生成完整 Pydantic 嵌套对象）
from pydantic import BaseModel as _PydanticBase


class _LLMDayPlan(_PydanticBase):
    """LLM 输出的单日行程 — 仅含名称字符串"""
    day: int = 1
    morning_spots: list[str] = []
    afternoon_spots: list[str] = []
    evening_spots: list[str] = []
    hotel: str = ""
    notes: list[str] = []


class _LLMBudgetItem(_PydanticBase):
    category: str  # 交通/住宿/餐饮/门票/购物/其他
    description: str
    amount: float


class _LLMTip(_PydanticBase):
    category: str  # 交通/天气/安全/美食/购物/文化/通用
    content: str
    priority: int = 1


class _LLMItinerary(_PydanticBase):
    """LLM 输出的行程 JSON"""
    daily_plans: list[_LLMDayPlan]
    weather_summary: str = ""
    budget_items: list[_LLMBudgetItem] = []
    tips: list[_LLMTip] = []
    total_estimated_cost: float = 0.0


def _resolve_llm_output(
    llm_out: _LLMItinerary,
    req: TravelRequest,
    attractions: AttractionList,
    weather: WeatherForecast,
    hotels: HotelList,
) -> Itinerary:
    """
    将 LLM 名称输出解析为完整 Pydantic Itinerary。

    通过名称匹配将景点/酒店字符串映射回完整的 Attraction / Hotel 对象。
    匹配不到的对象静默跳过。
    """
    spot_by_name: dict[str, Attraction] = {}
    for s in attractions.items:
        spot_by_name[s.name] = s
        # 也支持部分匹配（LLM 可能输出简称）
        if s.name:
            for part in s.name.split("·"):
                spot_by_name[part.strip()] = s

    hotel_by_name: dict[str, Hotel] = {}
    for h in hotels.items:
        hotel_by_name[h.name] = h
        if h.name:
            for part in h.name.replace("(", "（").replace(")", "）").split("（")[0:1]:
                hotel_by_name[part.strip()] = h

    def _find_spot(name: str) -> Attraction | None:
        if name in spot_by_name:
            return spot_by_name[name]
        for key, val in spot_by_name.items():
            if name in key or key in name:
                return val
        return None

    def _find_hotel(name: str) -> Hotel | None:
        if name in hotel_by_name:
            return hotel_by_name[name]
        for key, val in hotel_by_name.items():
            if name in key or key in name:
                return val
        return None

    daily_plans: list[DayPlan] = []
    for dp in llm_out.daily_plans:
        plan_date = req.start_date + timedelta(days=dp.day - 1)

        # 匹配当日天气
        day_weather: DailyWeather | None = None
        for dw in weather.daily:
            if dw.forecast_date == plan_date:
                day_weather = dw
                break
        if day_weather is None and dp.day - 1 < len(weather.daily):
            day_weather = weather.daily[dp.day - 1]

        daily_plans.append(DayPlan(
            day=dp.day,
            plan_date=plan_date,
            morning_sights=[s for name in dp.morning_spots if (s := _find_spot(name))],
            afternoon_sights=[s for name in dp.afternoon_spots if (s := _find_spot(name))],
            evening_sights=[s for name in dp.evening_spots if (s := _find_spot(name))],
            hotel=_find_hotel(dp.hotel) if dp.hotel else (
                hotels.items[dp.day - 1] if dp.day - 1 < len(hotels.items) else None
            ),
            weather=day_weather,
            notes=dp.notes,
        ))

    valid_categories = {"交通", "住宿", "餐饮", "门票", "购物", "其他"}
    budget_items = [
        BudgetItem(
            category=bi.category if bi.category in valid_categories else "其他",
            description=bi.description,
            amount=bi.amount,
        )
        for bi in llm_out.budget_items
    ]

    tip_valid_categories = {"交通", "天气", "安全", "美食", "购物", "文化", "通用"}
    tips = [
        TravelTip(
            category=t.category if t.category in tip_valid_categories else "通用",
            content=t.content,
            priority=max(1, min(3, t.priority)),
        )
        for t in llm_out.tips
    ]

    return Itinerary(
        city=req.city,
        start_date=req.start_date,
        end_date=req.end_date,
        daily_plans=daily_plans,
        weather_summary=llm_out.weather_summary,
        total_estimated_cost=llm_out.total_estimated_cost,
        budget_items=budget_items,
        tips=tips,
        generated_at=datetime.now(),
    )


def _build_llm_prompt(
    req: TravelRequest,
    attractions: AttractionList,
    weather: WeatherForecast,
    hotels: HotelList,
) -> str:
    """构造发送给 DeepSeek 的行程规划 prompt"""
    import json as _json

    # 压缩景点数据（短字段名减少 token）
    spots_data: list[dict] = []
    for s in attractions.items:
        spots_data.append({
            "n": s.name,
            "r": s.rating,
            "p": s.price,
            "c": s.category,
            "a": s.address[:40],
            "t": s.open_time[:40] if s.open_time else "",
        })

    hotels_data: list[dict] = []
    for h in hotels.items:
        hotels_data.append({
            "n": h.name,
            "s": h.star_level,
            "r": h.rating,
            "p": h.avg_price,
            "a": h.address[:40],
        })

    weather_data: list[dict] = []
    for w in weather.daily:
        weather_data.append({
            "d": str(w.forecast_date),
            "dw": w.day_weather,
            "nw": w.night_weather,
            "th": w.day_temp,
            "tl": w.night_temp,
            "w": f"{w.wind_direction}{w.wind_power}",
        })

    prompt = f"""You are a travel planner. Create a {req.days}-day itinerary for {req.city}, {req.start_date} to {req.end_date}. Budget: {req.budget:.0f} yuan, {req.num_travelers} travelers, preferences: {", ".join(req.preferences) if req.preferences else "general"}.

Spots (n=name,r=rating,p=price_yuan,a=address,t=open_time): {_json.dumps(spots_data, ensure_ascii=False, separators=(",", ":"))}
Hotels (n=name,s=star,r=rating,p=price_yuan,a=address): {_json.dumps(hotels_data, ensure_ascii=False, separators=(",", ":"))}
Weather (d=date,dw=day_weather,th=temp_high,tl=temp_low): {_json.dumps(weather_data, ensure_ascii=False, separators=(",", ":"))}

Rules: 2-3 spots/day across morning/afternoon/evening. Group by geographic proximity. Indoor/cultural on rainy days. 1 hotel/night near sights. Budget items for transport/lodging/food/tickets/other. 3-5 tips (weather,food,culture,transport,safety).

Output ONLY valid JSON:
{{"daily_plans":[{{"day":1,"morning_spots":["name"],"afternoon_spots":["name"],"evening_spots":[],"hotel":"name","notes":["tip"]}}],"weather_summary":"...","budget_items":[{{"category":"交通|住宿|餐饮|门票|购物|其他","description":"...","amount":0}}],"tips":[{{"category":"天气|美食|文化|交通|安全|通用","content":"...","priority":1}}],"total_estimated_cost":0}}

Use EXACT names from the lists. ONLY JSON, no markdown."""

    return prompt


async def _llm_plan_itinerary(
    req: TravelRequest,
    attractions: AttractionList,
    weather: WeatherForecast,
    hotels: HotelList,
) -> Itinerary | None:
    """
    调用 DeepSeek LLM 生成行程。

    Returns:
        Itinerary 对象，失败时返回 None（调用方降级到硬编码兜底）
    """
    try:
        from trip_planner.utils.llm import get_llm
    except ImportError:
        from utils.llm import get_llm

    prompt = _build_llm_prompt(req, attractions, weather, hotels)
    llm = get_llm()

    # DeepSeek 兼容 OpenAI response_format JSON mode
    from langchain_core.messages import HumanMessage

    response = await llm.ainvoke([
        HumanMessage(content=prompt),
        HumanMessage(content="Respond with ONLY the JSON object. No markdown fences, no explanation."),
    ])

    raw_text = str(response.content).strip()

    # 清理 markdown fence（防御 LLM 不听话的情况）
    if raw_text.startswith("```"):
        lines = raw_text.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        raw_text = "\n".join(lines).strip()

    # 截取 JSON 部分（防御 LLM 输出额外文本）
    brace_start = raw_text.find("{")
    brace_end = raw_text.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        raw_text = raw_text[brace_start:brace_end + 1]

    import json as _json
    try:
        raw_json = _json.loads(raw_text)
    except _json.JSONDecodeError:
        return None  # JSON 解析失败，降级

    try:
        llm_output = _LLMItinerary.model_validate(raw_json)
    except Exception:
        return None  # Pydantic 校验失败，降级

    # 解析为完整 Itinerary
    return _resolve_llm_output(llm_output, req, attractions, weather, hotels)


# ============================================================
# 4 个节点函数
# ============================================================

async def spot_agent_node(state: TripState) -> dict[str, Any]:
    """
    景点搜索 Agent 节点。

    职责：查询目标城市热门景点
    - MCP 模式：调用高德 POI 搜索 → 解析为 AttractionList
    - Mock 模式：使用内置模拟数据 + 延迟
    - MCP 失败：自动 fallback 到 mock（保证图不崩溃）
    """
    node_start = time.perf_counter()
    request: TravelRequest = state["request"]
    city_info = state.get("city")
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    source = "MCP" if USE_MCP else "mock"
    print(f"  [spot_agent]   START @ {now_str} | city={request.city} | "
          f"province={city_info.province if city_info else '?'} | mode={source}")

    attractions: AttractionList | None = None

    # ---- MCP 优先 ----
    if USE_MCP:
        try:
            try:
                from trip_planner.amap_mcp.amap_server import get_amap_manager
            except ImportError:
                from amap_mcp.amap_server import get_amap_manager
            manager = await get_amap_manager()
            raw_list = await manager.search_attractions(request.city)
            items = [a for a in (_parse_poi_to_attraction(r) for r in raw_list) if a is not None]
            items = items[:20]
            # MCP 模式：无论有无结果都直接使用（空列表也接受，不降级 mock）
            await _enrich_batch(items, _enrich_attraction_with_detail, max_enrich=min(10, len(items)), label="spot_agent")
            attractions = AttractionList(city=request.city, items=items, total_count=len(items))
            if items:
                print(f"  [spot_agent]   MCP returned {len(items)} spots")
            else:
                print(f"  [spot_agent]   MCP returned 0 results for '{request.city}' — returning empty list")
        except Exception as e:
            print(f"  [spot_agent]   MCP failed: {e}  --> fallback to mock")

    # ---- Mock 兜底（关闭 MCP 或 MCP 失败时）----
    if attractions is None:
        if not USE_MCP:
            await asyncio.sleep(1.2)  # 模拟网络延迟（仅纯 mock 模式）
        attractions = _mock_attractions(request.city)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [spot_agent]   DONE @ {now_str} | "
          f"elapsed {elapsed:.3f}s | {attractions.total_count} spots [{source}]")

    return {"attractions": attractions}


async def weather_agent_node(state: TripState) -> dict[str, Any]:
    """
    天气查询 Agent 节点。

    职责：查询目标城市出行期间天气预报
    """
    node_start = time.perf_counter()
    request: TravelRequest = state["request"]
    city_info = state.get("city")
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    source = "MCP" if USE_MCP else "mock"
    print(f"  [weather_agent] START @ {now_str} | city={request.city} | days={request.days} | "
          f"province={city_info.province if city_info else '?'} | mode={source}")

    if request.days > 7:
        print(f"  [weather_agent] WARNING: {request.days} days requested, "
              f"Amap weather only provides 4-day near-term forecast; long-range data is unreliable")

    weather: WeatherForecast | None = None

    # ---- MCP 优先 ----
    if USE_MCP:
        try:
            try:
                from trip_planner.amap_mcp.amap_server import get_amap_manager
            except ImportError:
                from amap_mcp.amap_server import get_amap_manager
            manager = await get_amap_manager()
            raw_list = await manager.get_weather(request.city)
            daily = []
            for r in raw_list:
                dw = _parse_weather_to_daily(r)
                if dw is not None:
                    daily.append(dw)
            # MCP 模式：有结果就用，没有就保持 None 等兜底
            if daily:
                weather = WeatherForecast(city=request.city, adcode="", daily=daily, update_time=datetime.now())
                print(f"  [weather_agent] MCP returned {len(daily)} days forecast")
            else:
                print(f"  [weather_agent] MCP returned 0 results for '{request.city}'")
            # 高德天气MCP仅返回当前时刻起未来数日的短期预报
            print(f"  [weather_agent] NOTE: Amap MCP weather only provides near-term forecast; "
                  f"trip dates ({request.start_date}) may differ from forecast dates "
                  f"({daily[0].forecast_date if daily else 'N/A'})")
        except Exception as e:
            print(f"  [weather_agent] MCP failed: {e}  --> fallback to mock")

    # ---- Mock 兜底 ----
    if weather is None:
        if not USE_MCP:
            await asyncio.sleep(0.8)
        weather = _mock_weather(request.city, request.start_date, request.days)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [weather_agent] DONE @ {now_str} | "
          f"elapsed {elapsed:.3f}s | {len(weather.daily)} days [{source}]")

    return {"weather": weather}


async def hotel_agent_node(state: TripState) -> dict[str, Any]:
    """
    酒店推荐 Agent 节点。

    职责：查询目标城市酒店
    """
    node_start = time.perf_counter()
    request: TravelRequest = state["request"]
    city_info = state.get("city")
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    source = "MCP" if USE_MCP else "mock"
    print(f"  [hotel_agent]   START @ {now_str} | city={request.city} | "
          f"province={city_info.province if city_info else '?'} | mode={source}")

    hotels: HotelList | None = None

    # ---- MCP 优先 ----
    if USE_MCP:
        try:
            try:
                from trip_planner.amap_mcp.amap_server import get_amap_manager
            except ImportError:
                from amap_mcp.amap_server import get_amap_manager
            manager = await get_amap_manager()
            raw_list = await manager.search_hotels(request.city)
            items = [h for h in (_parse_poi_to_hotel(r) for r in raw_list) if h is not None]
            items = items[:10]
            # MCP 模式：无论有无结果都直接使用（空列表也接受，不降级 mock）
            await _enrich_batch(items, _enrich_hotel_with_detail, max_enrich=min(5, len(items)), label="hotel_agent")
            hotels = HotelList(city=request.city, items=items, total_count=len(items))
            if items:
                print(f"  [hotel_agent]   MCP returned {len(items)} hotels")
            else:
                print(f"  [hotel_agent]   MCP returned 0 results for '{request.city}' — returning empty list")
        except Exception as e:
            print(f"  [hotel_agent]   MCP failed: {e}  --> fallback to mock")

    # ---- Mock 兜底 ----
    if hotels is None:
        if not USE_MCP:
            await asyncio.sleep(1.5)
        hotels = _mock_hotels(request.city)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [hotel_agent]   DONE @ {now_str} | "
          f"elapsed {elapsed:.3f}s | {hotels.total_count} hotels [{source}]")

    return {"hotels": hotels}


async def aggregate_planner_node(state: TripState) -> dict[str, Any]:
    """
    聚合规划节点 — 扇入（fan-in）核心。

    幂等：被 3 条边触发 3 次，仅第 1 次生成 itinerary。
    """
    if state.get("itinerary") is not None:
        return {}

    attractions = state.get("attractions")
    weather = state.get("weather")
    hotels = state.get("hotels")

    missing = []
    if attractions is None:
        missing.append("attractions")
    if weather is None:
        missing.append("weather")
    if hotels is None:
        missing.append("hotels")
    if missing:
        print(f"  [aggregate]    WAIT other agents... missing: {missing}")
        return {}

    request: TravelRequest = state["request"]
    node_start = time.perf_counter()
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [aggregate]    START @ {now_str} | "
          f"spots={attractions.total_count} weather={len(weather.daily)}d hotels={hotels.total_count}")

    itinerary: Itinerary | None = None
    planner_used = "fallback"

    # ---- LLM 优先：DeepSeek 行程规划 ----
    try:
        print(f"  [aggregate]    using DeepSeek LLM planner")
        itinerary = await _llm_plan_itinerary(request, attractions, weather, hotels)
        if itinerary is not None:
            planner_used = "DeepSeek"
    except Exception as e:
        print(f"  [aggregate]    LLM failed: {e}  --> fallback to hardcoded planner")

    # ---- 硬编码兜底 ----
    if itinerary is None:
        itinerary = _build_itinerary(request, attractions, weather, hotels)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [aggregate]    DONE @ {now_str} | "
          f"elapsed {elapsed:.3f}s | {len(itinerary.daily_plans)} days | "
          f"planner={planner_used} | cost {itinerary.total_estimated_cost:.0f} yuan")

    return {"itinerary": itinerary, "current_step": "done", "planner_used": planner_used}
