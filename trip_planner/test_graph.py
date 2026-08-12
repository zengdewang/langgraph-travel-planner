"""
test_graph.py —— 本地调试脚本，直接运行验证并行效果

用法：
    cd trip_planner && python test_graph.py

验证目标（简历硬指标）：
    串行耗时 ≈ 1.2 + 0.8 + 1.5 + 0.5 = 4.0s（模拟值）
    并行耗时 ≈ max(1.2, 0.8, 1.5) + 0.5 = 2.0s（理论最优）
    加速比 ≈ 2x

    真实 MCP 场景目标：串行 6s → 并行 2.5s（加速比 2.4x）

输出：
    - 每个节点的启动/完成时间戳和耗时
    - 并行 vs 串行对比统计
    - 生成的行程摘要（JSON）
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date

from graph.graph_builder import trip_graph
from graph.state import City, GeoCoord, TravelRequest


def print_separator(title: str = "") -> None:
    """打印分隔线"""
    if title:
        print(f"\n{'=' * 56}")
        print(f"  {title}")
        print(f"{'=' * 56}")
    else:
        print(f"{'-' * 56}")


async def main() -> None:
    print_separator("LangGraph 多智能体旅行规划 — 并行效果验证")
    print(f"  图节点: {list(trip_graph.nodes.keys())}")
    print(f"  编译后的图: {trip_graph}")

    # ---- 1. 构造请求 ----
    request = TravelRequest(
        city="杭州",
        start_date=date(2026, 5, 1),
        end_date=date(2026, 5, 3),
        budget=5000,
        preferences=["自然风光", "历史文化", "美食"],
        num_travelers=2,
    )

    # ---- 2. 构造初始状态（Pydantic 模型 + TypedDict 双重约束）----
    city = City(
        name=request.city,
        adcode="330100",
        center=GeoCoord(lng=120.155, lat=30.274),
        province="浙江省",
    )

    initial_state = {
        "messages": [],
        "request": request,
        "city": city,
        "attractions": None,
        "weather": None,
        "hotels": None,
        "itinerary": None,
        "current_step": "init",
        "error": None,
    }

    print_separator("输入参数")
    print(f"  城市: {request.city} ({city.province})")
    print(f"  日期: {request.start_date} → {request.end_date} ({request.days} 天)")
    print(f"  预算: {request.budget:.0f}元 | 人数: {request.num_travelers}人")
    print(f"  偏好: {', '.join(request.preferences)}")

    # ---- 3. 运行图 ----
    print_separator("图执行日志（观察时间戳重叠 = 并行执行证据）")

    total_start = time.perf_counter()
    final_state = await trip_graph.ainvoke(initial_state)
    total_elapsed = time.perf_counter() - total_start

    # ---- 4. 输出结果 ----
    print_separator("并行耗时分析")

    # 模拟耗时参考（来自 nodes.py 中的 asyncio.sleep）
    spot_sim = 1.2
    weather_sim = 0.8
    hotel_sim = 1.5
    aggregate_sim = 0.5

    serial_theoretical = spot_sim + weather_sim + hotel_sim + aggregate_sim
    parallel_theoretical = max(spot_sim, weather_sim, hotel_sim) + aggregate_sim
    speedup = serial_theoretical / parallel_theoretical

    print(f"  串行理论耗时:  {serial_theoretical:.2f}s  (= {spot_sim} + {weather_sim} + {hotel_sim} + {aggregate_sim})")
    print(f"  并行理论耗时:  {parallel_theoretical:.2f}s  (= max({spot_sim}, {weather_sim}, {hotel_sim}) + {aggregate_sim})")
    print(f"  实际wall耗时:  {total_elapsed:.3f}s")
    print(f"  理论加速比:    {speedup:.1f}x")
    print(f"  实际加速比:    {serial_theoretical / total_elapsed:.1f}x")

    if total_elapsed < serial_theoretical * 0.7:
        print(f"\n  [OK] parallel confirmed! wall {total_elapsed:.3f}s << serial {serial_theoretical:.2f}s")
    else:
        print(f"\n  [WARN] wall time close to serial, parallel may not be working")

    # ---- 5. 输出行程摘要 ----
    print_separator("生成结果")

    itinerary = final_state.get("itinerary")
    error = final_state.get("error")

    if error:
        print(f"  [FAIL] error: {error}")
        return

    if itinerary is None:
        print("  [FAIL] no itinerary generated")
        return

    print(f"  当前步骤: {final_state.get('current_step', '?')}")
    print(f"  目的地:   {itinerary.city}")
    print(f"  日期:     {itinerary.start_date} → {itinerary.end_date}")
    print(f"  行程天数: {len(itinerary.daily_plans)} 天")
    print(f"  预估花费: {itinerary.total_estimated_cost:.0f} yuan")
    print(f"  生成时间: {itinerary.generated_at}")

    print(f"\n  【每日概览】")
    for dp in itinerary.daily_plans:
        w = dp.weather
        weather_str = f"{w.day_weather} {w.day_temp:.0f}°C/{w.night_temp:.0f}°C" if w else "无天气数据"
        hotel_str = f"{dp.hotel.name} ({dp.hotel.avg_price:.0f} yuan/night)" if dp.hotel else "none"
        morning_names = [s.name for s in dp.morning_sights]
        afternoon_names = [s.name for s in dp.afternoon_sights]
        evening_names = [s.name for s in dp.evening_sights]
        print(f"    Day {dp.day} ({dp.plan_date}) | {weather_str}")
        print(f"        上午: {morning_names or '—'}")
        print(f"        下午: {afternoon_names or '—'}")
        print(f"        晚上: {evening_names or '—'}")
        print(f"        入住: {hotel_str}")
        if dp.notes:
            for note in dp.notes:
                print(f"        [!] {note}")

    print(f"\n  【预算明细】")
    for bi in itinerary.budget_items:
        print(f"    {bi.category:<6s} {bi.description:<30s} {bi.amount:>8.0f} yuan")

    print(f"\n  【旅行贴士】")
    for tip in itinerary.tips:
        stars = "*" * tip.priority + "." * (3 - tip.priority)
        print(f"    [{tip.category}] {stars} {tip.content}")

    # ---- 6. JSON 完整输出（方便调试）----
    print_separator("完整 Itinerary JSON")
    # 使用 Pydantic model_dump 序列化（mode='json' 处理 date/datetime）
    print(json.dumps(itinerary.model_dump(mode="json"), ensure_ascii=False, indent=2))

    print_separator("[OK] test complete")


if __name__ == "__main__":
    asyncio.run(main())
