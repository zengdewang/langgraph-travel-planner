"""
graph/nodes.py —— 4 个 LangGraph 节点函数

节点设计（面试讲解用）：
1. spot_agent_node   — 景点搜索 Agent → AttractionList（模拟高德 POI 搜索）
2. weather_agent_node — 天气查询 Agent → WeatherForecast（模拟天气 API）
3. hotel_agent_node   — 酒店推荐 Agent → HotelList（模拟高德 POI 搜索）
4. aggregate_planner_node — 扇入聚合节点，等待 3 个 Agent 全部完成 → LLM 生成 Itinerary

【并行关键】
3 个 Agent 节点在 StateGraph 中处于同一层级，由 START 扇出并行触发。
每个节点内部用 asyncio.sleep 模拟网络 IO，通过时间戳日志验证并行加速比。

【当前阶段】
暂不接入真实 MCP 高德地图 API，所有数据为模拟数据。
保证图工作流独立跑通，MCP 接入后在 amap_server.py 中实现真实查询替换。
"""

from __future__ import annotations

import asyncio
import time
from datetime import date, datetime, timedelta
from typing import Any

from .state import (
    # TripState 类型
    TripState,
    # 17 个 Pydantic 模型
    AgentResult,
    Attraction,
    AttractionList,
    BudgetItem,
    City,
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


# ============================================================
# 内部工具：模拟数据生成
# ============================================================

# ---------- 景点模拟数据 ----------
_MOCK_SPOTS: dict[str, list[dict[str, Any]]] = {
    "杭州": [
        {"name": "西湖", "category": "风景名胜", "rating": 4.8, "price": 0,
         "address": "杭州市西湖区龙井路1号", "lng": 120.147, "lat": 30.243,
         "intro": "中国十大风景名胜之一，被誉为'人间天堂'，西湖十景闻名天下。",
         "open_time": "全天开放"},
        {"name": "灵隐寺", "category": "寺庙教堂", "rating": 4.6, "price": 75,
         "address": "杭州市西湖区法云弄1号", "lng": 120.101, "lat": 30.243,
         "intro": "中国佛教禅宗十大古刹之一，始建于东晋咸和元年。",
         "open_time": "07:00-18:00"},
        {"name": "雷峰塔", "category": "风景名胜", "rating": 4.5, "price": 40,
         "address": "杭州市西湖区南山路15号", "lng": 120.151, "lat": 30.231,
         "intro": "西湖标志性建筑，白蛇传传说发源地，可俯瞰西湖全景。",
         "open_time": "08:00-20:30"},
        {"name": "西溪国家湿地公园", "category": "公园广场", "rating": 4.4, "price": 80,
         "address": "杭州市西湖区天目山路518号", "lng": 120.073, "lat": 30.270,
         "intro": "中国首个国家湿地公园，集城市湿地、农耕湿地、文化湿地于一体。",
         "open_time": "08:00-17:30"},
        {"name": "宋城", "category": "主题公园", "rating": 4.3, "price": 320,
         "address": "杭州市西湖区之江路148号", "lng": 120.098, "lat": 30.195,
         "intro": "大型宋代文化主题公园，《宋城千古情》演出震撼人心。",
         "open_time": "09:00-21:00"},
        {"name": "龙井村茶园", "category": "风景名胜", "rating": 4.2, "price": 0,
         "address": "杭州市西湖区龙井路88号", "lng": 120.119, "lat": 30.222,
         "intro": "中国十大名茶龙井茶原产地，可体验采茶、炒茶、品茶。",
         "open_time": "08:00-17:00"},
        {"name": "河坊街", "category": "特色商业街", "rating": 4.1, "price": 0,
         "address": "杭州市上城区河坊街", "lng": 120.172, "lat": 30.242,
         "intro": "杭州历史文化街区，汇集老字号、特色小吃、手工艺品。",
         "open_time": "全天开放"},
        {"name": "千岛湖景区", "category": "风景名胜", "rating": 4.7, "price": 150,
         "address": "杭州市淳安县千岛湖镇", "lng": 119.044, "lat": 29.609,
         "intro": "1078个岛屿星罗棋布，水质清冽，是首批国家5A级旅游景区。",
         "open_time": "08:00-17:00"},
    ],
    "北京": [
        {"name": "故宫博物院", "category": "风景名胜", "rating": 4.9, "price": 60,
         "address": "北京市东城区景山前街4号", "lng": 116.397, "lat": 39.917,
         "intro": "明清两代皇家宫殿，世界现存规模最大、保存最完整的木质结构古建筑群。",
         "open_time": "08:30-17:00"},
        {"name": "八达岭长城", "category": "风景名胜", "rating": 4.7, "price": 40,
         "address": "北京市延庆区G6高速出口", "lng": 116.020, "lat": 40.358,
         "intro": "万里长城精华段，'不到长城非好汉'的出处。",
         "open_time": "06:30-19:00"},
        {"name": "天坛公园", "category": "公园广场", "rating": 4.6, "price": 15,
         "address": "北京市东城区天坛内东里7号", "lng": 116.411, "lat": 39.888,
         "intro": "明清皇帝祭天场所，祈年殿是中国古建筑瑰宝。",
         "open_time": "06:00-21:00"},
        {"name": "颐和园", "category": "公园广场", "rating": 4.7, "price": 30,
         "address": "北京市海淀区新建宫门路19号", "lng": 116.275, "lat": 39.992,
         "intro": "中国现存最大的皇家园林，万寿山与昆明湖交相辉映。",
         "open_time": "07:00-17:00"},
        {"name": "南锣鼓巷", "category": "特色商业街", "rating": 4.3, "price": 0,
         "address": "北京市东城区南锣鼓巷", "lng": 116.407, "lat": 39.941,
         "intro": "北京最古老的胡同街区之一，文艺小店与老北京风情并存。",
         "open_time": "全天开放"},
    ],
}

_DEFAULT_SPOTS = _MOCK_SPOTS.get("杭州", _MOCK_SPOTS["杭州"])


def _mock_attractions(city: str) -> AttractionList:
    """生成模拟景点列表"""
    raw_list = _MOCK_SPOTS.get(city, _DEFAULT_SPOTS)
    items: list[Attraction] = []
    for i, raw in enumerate(raw_list):
        items.append(Attraction(
            name=raw["name"],
            category=raw["category"],
            rating=raw["rating"],
            price=raw["price"],
            address=raw["address"],
            location=GeoCoord(lng=raw["lng"], lat=raw["lat"]),
            intro=raw["intro"],
            open_time=raw["open_time"],
            poi_id=f"B0{i:04d}",
        ))
    return AttractionList(city=city, items=items, total_count=len(items))


# ---------- 天气模拟数据 ----------
def _mock_weather(city: str, start: date, days: int) -> WeatherForecast:
    """生成模拟天气预报"""
    weather_types = [
        ("晴", "晴", 28.0, 18.0),
        ("多云", "阴", 26.0, 17.0),
        ("小雨", "多云", 24.0, 16.0),
        ("晴", "晴", 29.0, 19.0),
        ("多云", "小雨", 25.0, 15.0),
    ]
    daily: list[DailyWeather] = []
    for i in range(days):
        wt = weather_types[i % len(weather_types)]
        daily.append(DailyWeather(
            forecast_date=start + timedelta(days=i),
            day_weather=wt[0],
            night_weather=wt[1],
            day_temp=wt[2],
            night_temp=wt[3],
            wind_direction="东南风" if i % 2 == 0 else "西北风",
            wind_power=f"{2 + i % 3}级",
            humidity=60.0 + i * 5,
            report_time=datetime.now(),
        ))
    return WeatherForecast(city=city, adcode="330100", daily=daily, update_time=datetime.now())


# ---------- 酒店模拟数据 ----------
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
        {"name": "如家商旅(杭州西湖武林广场店)", "star": 2, "rating": 4.0, "price": 220,
         "address": "杭州市下城区武林路300号", "lng": 120.166, "lat": 30.267,
         "tel": "0571-85161188", "facilities": ["WiFi", "行李寄存"]},
    ],
}

_DEFAULT_HOTELS = _MOCK_HOTELS.get("杭州", _MOCK_HOTELS["杭州"])


def _mock_hotels(city: str) -> HotelList:
    """生成模拟酒店列表"""
    raw_list = _MOCK_HOTELS.get(city, _DEFAULT_HOTELS)
    items: list[Hotel] = []
    for raw in raw_list:
        items.append(Hotel(
            name=raw["name"],
            star_level=raw["star"],
            rating=raw["rating"],
            avg_price=raw["price"],
            price_range=f"{raw['price']}-{raw['price'] + 200}元",
            address=raw["address"],
            location=GeoCoord(lng=raw["lng"], lat=raw["lat"]),
            tel=raw["tel"],
            facilities=raw["facilities"],
            poi_id=f"",
        ))
    return HotelList(city=city, items=items, total_count=len(items))


# ---------- 模拟 LLM 规划 ----------
def _build_itinerary(
    req: TravelRequest,
    attractions: AttractionList,
    weather: WeatherForecast,
    hotels: HotelList,
) -> Itinerary:
    """
    基于 3 个 Agent 结果生成完整行程。

    模拟 LLM 规划逻辑（后续替换为真实 LLM 调用）：
    - 每天安排 2-3 个景点（上午/下午/晚上）
    - 根据天气推荐室内/外活动
    - 预算分项计算
    - 生成旅行贴士
    """
    # 选取评分最高的景点（最多每天3个 = days * 3）
    sorted_spots = sorted(attractions.items, key=lambda x: x.rating or 0, reverse=True)
    max_spots = min(len(sorted_spots), req.days * 3)
    selected = sorted_spots[:max_spots]

    daily_plans: list[DayPlan] = []
    spot_idx = 0
    for d in range(req.days):
        plan_date = req.start_date + timedelta(days=d)

        # 取当天的2-3个景点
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
            # 最后一天晚上可以多安排一个
            evening = [selected[spot_idx]]
            spot_idx += 1

        # 匹配当天天气
        day_weather: DailyWeather | None = None
        for dw in weather.daily:
            if dw.forecast_date == plan_date:
                day_weather = dw
                break

        # 随机选一家酒店（按天轮换）
        hotel = hotels.items[d % len(hotels.items)] if hotels.items else None

        # 当天注意事项
        notes: list[str] = []
        if day_weather:
            if "雨" in day_weather.day_weather:
                notes.append("今日有雨，建议携带雨具，优先安排室内景点")
            if day_weather.day_temp > 30:
                notes.append("气温较高，注意防暑补水")
        if morning:
            notes.append(f"上午 {morning[0].open_time} 前可到达 {morning[0].name}")

        daily_plans.append(DayPlan(
            day=d + 1,
            plan_date=plan_date,
            morning_sights=morning,
            afternoon_sights=afternoon,
            evening_sights=evening,
            restaurants=[],  # 暂不模拟餐厅
            routes=[],
            hotel=hotel,
            weather=day_weather,
            notes=notes,
        ))

    # 预算分项
    total_tickets = sum(s.price for s in selected) * req.num_travelers
    total_hotel = sum(h.avg_price for h in hotels.items[:req.days]) * req.num_travelers
    budget_items: list[BudgetItem] = [
        BudgetItem(category="门票", description=f"{len(selected)}个景点门票", amount=total_tickets),
        BudgetItem(category="住宿", description=f"{req.days}晚酒店", amount=total_hotel),
        BudgetItem(category="餐饮", description=f"每日三餐 × {req.days}天", amount=150 * req.days * req.num_travelers),
        BudgetItem(category="交通", description="市内交通", amount=50 * req.days * req.num_travelers),
    ]

    # 旅行贴士
    tips: list[TravelTip] = [
        TravelTip(category="天气", content="出行前再次确认天气预报，五月杭州早晚温差较大，建议带薄外套。", priority=1),
        TravelTip(category="交通", content="西湖景区周末限行，建议乘坐地铁+共享单车游览。", priority=1),
        TravelTip(category="美食", content="必尝：西湖醋鱼、龙井虾仁、东坡肉、叫化鸡。", priority=2),
        TravelTip(category="文化", content="参观寺庙请保持安静，进入殿堂需脱鞋。", priority=2),
        TravelTip(category="购物", content="龙井茶建议在龙井村茶园购买，比景区商铺便宜30%以上。", priority=3),
    ]
    if req.budget > 0:
        tips.append(TravelTip(
            category="通用",
            content=f"您的预算为 {req.budget:.0f} 元，预估总花费 {total_tickets + total_hotel + 150 * req.days * req.num_travelers:.0f} 元。",
            priority=1,
        ))

    return Itinerary(
        city=req.city,
        start_date=req.start_date,
        end_date=req.end_date,
        daily_plans=daily_plans,
        weather_summary=f"{req.city}未来{req.days}天以{weather.daily[0].day_weather if weather.daily else '晴'}为主，"
                         f"气温{weather.daily[0].night_temp if weather.daily else 15}°C ~ "
                         f"{weather.daily[0].day_temp if weather.daily else 28}°C，适宜出游。",
        total_estimated_cost=total_tickets + total_hotel + 150 * req.days * req.num_travelers,
        budget_items=budget_items,
        tips=tips,
        generated_at=datetime.now(),
    )


# ============================================================
# 4 个节点函数
# ============================================================

async def spot_agent_node(state: TripState) -> dict[str, Any]:
    """
    景点搜索 Agent 节点。

    职责：查询目标城市热门景点（当前用模拟数据）
    输入：state["request"].city
    输出：{"attractions": AttractionList}
    """
    node_start = time.perf_counter()
    request: TravelRequest = state["request"]
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [spot_agent]   START @ {now_str} | city={request.city}")

    # ---- 模拟异步 IO（替代：高德 POI 搜索 API 调用）----
    await asyncio.sleep(1.2)
    # ---------------------------------------------------

    attractions = _mock_attractions(request.city)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [spot_agent]   DONE @ {now_str} | "
          f"耗时 {elapsed:.3f}s | 返回 {attractions.total_count} 个景点")

    return {"attractions": attractions}


async def weather_agent_node(state: TripState) -> dict[str, Any]:
    """
    天气查询 Agent 节点。

    职责：查询目标城市出行期间天气预报（当前用模拟数据）
    输入：state["request"].city / start_date / end_date
    输出：{"weather": WeatherForecast}
    """
    node_start = time.perf_counter()
    request: TravelRequest = state["request"]
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [weather_agent] START @ {now_str} | city={request.city} | days={request.days}")

    # ---- 模拟异步 IO（替代：高德天气 API 调用）----
    await asyncio.sleep(0.8)
    # ---------------------------------------------------

    weather = _mock_weather(request.city, request.start_date, request.days)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [weather_agent] DONE @ {now_str} | "
          f"耗时 {elapsed:.3f}s | 返回 {len(weather.daily)} 天预报")

    return {"weather": weather}


async def hotel_agent_node(state: TripState) -> dict[str, Any]:
    """
    酒店推荐 Agent 节点。

    职责：查询目标城市酒店（当前用模拟数据）
    输入：state["request"].city
    输出：{"hotels": HotelList}
    """
    node_start = time.perf_counter()
    request: TravelRequest = state["request"]
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [hotel_agent]   START @ {now_str} | city={request.city}")

    # ---- 模拟异步 IO（替代：高德 POI 搜索 API 调用）----
    await asyncio.sleep(1.5)
    # ---------------------------------------------------

    hotels = _mock_hotels(request.city)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [hotel_agent]   DONE @ {now_str} | "
          f"耗时 {elapsed:.3f}s | 返回 {hotels.total_count} 家酒店")

    return {"hotels": hotels}


async def aggregate_planner_node(state: TripState) -> dict[str, Any]:
    """
    聚合规划节点 — 扇入（fan-in）核心。

    职责：
    1. 等待 3 个 Agent（景点/天气/酒店）全部返回结果
    2. 调用 LLM 整合生成完整行程 Itinerary
    3. 写入 state["itinerary"]，标记 current_step = "done"

    扇入说明：
    由于 3 个 Agent 并行完成后各自有一条边指向本节点，
    LangGraph 会触发本节点 3 次。第 1 次生成 itinerary 后，
    后续调用检测到 itinerary 已存在，直接跳过（幂等）。
    """
    request: TravelRequest = state["request"]

    # ---- 幂等检查：如果已生成 itinerary，跳过 ----
    if state.get("itinerary") is not None:
        return {}

    # ---- 检查 3 个 Agent 结果是否全部就绪 ----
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

    # ---- 所有数据就绪，开始聚合 ----
    node_start = time.perf_counter()
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [aggregate]    START @ {now_str} | "
          f"景点={attractions.total_count} 天气={len(weather.daily)}天 酒店={hotels.total_count}家")

    # ---- 模拟 LLM 规划（后续替换为真实 ChatOpenAI 调用）----
    await asyncio.sleep(0.5)
    # ----------------------------------------------------------

    itinerary = _build_itinerary(request, attractions, weather, hotels)

    elapsed = time.perf_counter() - node_start
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"  [aggregate]    DONE @ {now_str} | "
          f"elapsed {elapsed:.3f}s | {len(itinerary.daily_plans)} days | "
          f"cost {itinerary.total_estimated_cost:.0f} yuan")

    return {
        "itinerary": itinerary,
        "current_step": "done",
    }
