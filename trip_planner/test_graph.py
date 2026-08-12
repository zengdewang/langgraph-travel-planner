"""
test_graph.py —— 本地调试脚本，支持 Mock 模式 / MCP 真实模式切换

用法：
    # Mock 模式（默认，离线可用，1.9x 并行加速比演示）
    python test_graph.py

    # MCP 真实模式（需 .env 中配置 AMAP_API_KEY）
    python test_graph.py --mcp

验证目标（简历硬指标）：
    串行耗时 ≈ 4.0s（mock）/ 6.0s（MCP 真实网络）
    并行耗时 ≈ 2.0s（mock）/ 2.5s（MCP 真实网络）
    加速比 ≈ 2x ~ 2.4x
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

# 从项目根目录加载 .env
load_dotenv(_PROJECT_ROOT / ".env")

from graph.graph_builder import trip_graph
from graph.nodes import set_use_mcp
from graph.state import City, GeoCoord, TravelRequest


def print_separator(title: str = "") -> None:
    if title:
        print(f"\n{'=' * 56}")
        print(f"  {title}")
        print(f"{'=' * 56}")
    else:
        print(f"{'-' * 56}")


async def main(use_mcp: bool = False) -> None:
    # ---- 设置模式 ----
    set_use_mcp(use_mcp)
    mode_label = "MCP (Amap API)" if use_mcp else "Mock (simulated data)"

    print_separator(f"LangGraph Travel Planner — mode: {mode_label}")
    print(f"  nodes: {list(trip_graph.nodes.keys())}")

    # ---- 构造请求 ----
    request = TravelRequest(
        city="杭州",
        start_date=date(2026, 5, 1),
        end_date=date(2026, 5, 3),
        budget=5000,
        preferences=["自然风光", "历史文化", "美食"],
        num_travelers=2,
    )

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

    print_separator("input")
    print(f"  city: {request.city} ({city.province})")
    print(f"  dates: {request.start_date} -> {request.end_date} ({request.days} days)")
    print(f"  budget: {request.budget:.0f} yuan | travelers: {request.num_travelers}")
    print(f"  preferences: {', '.join(request.preferences)}")

    # ---- Run graph ----
    print_separator("graph execution log (overlapping timestamps = parallel evidence)")

    total_start = time.perf_counter()
    final_state = await trip_graph.ainvoke(initial_state)
    total_elapsed = time.perf_counter() - total_start

    # ---- Timing analysis ----
    print_separator("parallel timing analysis")

    if use_mcp:
        # MCP 模式：延迟由真实网络 IO 决定，无法预知
        print(f"  actual wall time: {total_elapsed:.3f}s (real MCP network latency)")
        print(f"  expected: 3 agents run in parallel, total ~ max(agent_latency) + aggregate")
    else:
        spot_sim, weather_sim, hotel_sim, aggregate_sim = 1.2, 0.8, 1.5, 0.5
        serial_theoretical = spot_sim + weather_sim + hotel_sim + aggregate_sim
        parallel_theoretical = max(spot_sim, weather_sim, hotel_sim) + aggregate_sim
        speedup = serial_theoretical / parallel_theoretical

        print(f"  serial theoretical:  {serial_theoretical:.2f}s")
        print(f"  parallel theoretical: {parallel_theoretical:.2f}s")
        print(f"  actual wall time:     {total_elapsed:.3f}s")
        print(f"  theoretical speedup:   {speedup:.1f}x")
        print(f"  actual speedup:        {serial_theoretical / total_elapsed:.1f}x")

        if total_elapsed < serial_theoretical * 0.7:
            print(f"\n  [OK] parallel confirmed! wall {total_elapsed:.3f}s << serial {serial_theoretical:.2f}s")
        else:
            print(f"\n  [WARN] wall time close to serial, parallel may not be working")

    # ---- Results ----
    print_separator("results")

    itinerary = final_state.get("itinerary")
    error = final_state.get("error")

    if error:
        print(f"  [FAIL] error: {error}")
        return
    if itinerary is None:
        print("  [FAIL] no itinerary generated")
        return

    print(f"  step: {final_state.get('current_step', '?')}")
    print(f"  destination: {itinerary.city}")
    print(f"  dates: {itinerary.start_date} -> {itinerary.end_date}")
    print(f"  days: {len(itinerary.daily_plans)}")
    print(f"  estimated cost: {itinerary.total_estimated_cost:.0f} yuan")
    print(f"  generated at: {itinerary.generated_at}")

    print(f"\n  [daily overview]")
    for dp in itinerary.daily_plans:
        w = dp.weather
        weather_str = f"{w.day_weather} {w.day_temp:.0f}C/{w.night_temp:.0f}C" if w else "no weather"
        hotel_str = f"{dp.hotel.name} ({dp.hotel.avg_price:.0f} yuan/night)" if dp.hotel else "none"
        morning_names = [s.name for s in dp.morning_sights]
        afternoon_names = [s.name for s in dp.afternoon_sights]
        evening_names = [s.name for s in dp.evening_sights]
        print(f"    Day {dp.day} ({dp.plan_date}) | {weather_str}")
        print(f"        morning:   {morning_names or '-'}")
        print(f"        afternoon: {afternoon_names or '-'}")
        print(f"        evening:   {evening_names or '-'}")
        print(f"        hotel:     {hotel_str}")
        for note in dp.notes:
            print(f"        [!] {note}")

    print(f"\n  [budget]")
    for bi in itinerary.budget_items:
        print(f"    {bi.category:<6s} {bi.description:<30s} {bi.amount:>8.0f} yuan")

    print(f"\n  [tips]")
    for tip in itinerary.tips:
        stars = "*" * tip.priority + "." * (3 - tip.priority)
        print(f"    [{tip.category}] {stars} {tip.content}")

    print_separator("[OK] test complete")


if __name__ == "__main__":
    # 解析 --mcp 标志
    use_mcp = "--mcp" in sys.argv
    asyncio.run(main(use_mcp=use_mcp))
