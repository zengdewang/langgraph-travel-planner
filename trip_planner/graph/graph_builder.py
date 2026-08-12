"""
graph/graph_builder.py —— LangGraph StateGraph 构建（核心！）

构建说明（面试讲解用）：
┌─────────────────────────────────────────────────────┐
│                   StateGraph 拓扑                     │
│                                                      │
│                        START                         │
│                       ╱  ｜  ╲                       │
│                     ╱    ｜    ╲                     │
│              spot     weather    hotel               │
│             agent      agent     agent               │
│               ╲         ｜        ╱                  │
│                ╲        ｜       ╱                   │
│               aggregate_planner                      │
│                      ｜                              │
│                      END                             │
│                                                      │
│  【扇出 fan-out】START → 3 Agent 节点并行            │
│  【扇入 fan-in】 3 Agent → aggregate 聚合            │
└─────────────────────────────────────────────────────┘

关键设计决策：
- 使用 TypedDict (TripState) 作为 StateGraph 类型参数，确保编译时+运行时类型安全
- aggregate_planner_node 内建幂等检查：被3条边触发3次，第1次生成itinerary后跳过后续调用
- 所有字段值均为 Pydantic 模型实例，禁止裸 dict
- 后续接入真实 MCP 工具时，只需修改 nodes.py 中的 Agent 实现，图结构不变
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    aggregate_planner_node,
    hotel_agent_node,
    spot_agent_node,
    weather_agent_node,
)
from .state import TripState


def build_trip_graph() -> StateGraph:
    """
    构建并返回编译后的旅行规划 StateGraph。

    Returns:
        编译后的 CompiledStateGraph 实例，可通过 .ainvoke(state) 异步调用
    """
    # ---- 1. 创建 StateGraph，绑定 TripState 类型 ----
    builder = StateGraph(TripState)

    # ---- 2. 注册 4 个节点 ----
    builder.add_node("spot_agent", spot_agent_node)
    builder.add_node("weather_agent", weather_agent_node)
    builder.add_node("hotel_agent", hotel_agent_node)
    builder.add_node("aggregate_planner", aggregate_planner_node)

    # ---- 3. 扇出（fan-out）：START → 3 个 Agent 并行 ----
    # LangGraph 中，同一节点出发的多条边会在同一超步（superstep）中并行执行
    builder.add_edge(START, "spot_agent")
    builder.add_edge(START, "weather_agent")
    builder.add_edge(START, "hotel_agent")

    # ---- 4. 扇入（fan-in）：3 个 Agent → 聚合节点 ----
    # 每个 Agent 完成后都指向 aggregate_planner。
    # aggregate_planner 会被触发 3 次，内部做幂等处理（只生成一次 itinerary）
    builder.add_edge("spot_agent", "aggregate_planner")
    builder.add_edge("weather_agent", "aggregate_planner")
    builder.add_edge("hotel_agent", "aggregate_planner")

    # ---- 5. 结束 ----
    builder.add_edge("aggregate_planner", END)

    # ---- 6. 编译 ----
    return builder.compile()


# 模块级单例：导入即构建，避免重复编译
trip_graph = build_trip_graph()
