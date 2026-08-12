"""
mcp/amap_server.py —— 高德地图 MCP 服务封装

设计要点（面试讲解用）：
1. 使用 langchain-mcp-adapters MultiServerMCPClient 对接高德官方 MCP 地址
2. 高德 Streamable HTTP MCP 端点: https://mcp.amap.com/mcp?key={API_KEY}
3. 封装为 3 个独立函数：search_attractions / search_hotels / get_weather
4. 返回原生 list[dict]，由 nodes.py 中的 _parse_* 函数转为 Pydantic 模型
5. 单例模式管理 MCP 连接生命周期，避免重复建连
6. 使用 python-dotenv 读取 API Key，严禁硬编码
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

# 从项目根目录加载 .env（适配从 trip_planner/ 子目录运行）
load_dotenv()

# ---- 配置 ----
AMAP_API_KEY: str = os.getenv("AMAP_API_KEY", "")
MCP_ENDPOINT: str = f"https://mcp.amap.com/mcp?key={AMAP_API_KEY}"

# ---- 全局单例 ----
_manager: Optional["AmapMCPManager"] = None
_lock = asyncio.Lock()


class AmapMCPManager:
    """
    高德 MCP 连接管理器（单例）。

    职责：
    - 管理与高德 MCP 服务器的 Streamable HTTP 长连接
    - 自动发现并缓存 MCP 工具列表
    - 提供 search_attractions / search_hotels / get_weather 三个业务接口
    """

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("AMAP_API_KEY 未设置，请在 .env 中配置")
        self.api_key: str = api_key
        self.endpoint: str = f"https://mcp.amap.com/mcp?key={api_key}"
        self._client: Optional[MultiServerMCPClient] = None
        self._tools: dict[str, Any] = {}  # tool_name → BaseTool
        self._connected: bool = False

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """建立 MCP 连接并自动发现工具"""
        if self._connected:
            return

        self._client = MultiServerMCPClient({
            "amap": {
                "url": self.endpoint,
                "transport": "streamable_http",
            }
        })

        # langchain-mcp-adapters >= 0.1.0: get_tools() 是 async，不支持 context manager
        raw_tools = await self._client.get_tools()
        for tool in raw_tools:
            self._tools[tool.name] = tool

        self._connected = True
        tool_names = list(self._tools.keys())
        print(f"  [amap_mcp] connected, {len(tool_names)} tools discovered: {tool_names}")

    async def close(self) -> None:
        """关闭 MCP 连接"""
        if self._client and self._connected:
            self._connected = False
            self._tools.clear()
            self._client = None
            print(f"  [amap_mcp] connection closed")

    # ------------------------------------------------------------------
    # 工具查找（按名称模式自动匹配，适配不同版本的工具命名）
    # ------------------------------------------------------------------

    def _find_tool(self, *patterns: str) -> Optional[Any]:
        """按名称关键词查找 MCP 工具"""
        for name, tool in self._tools.items():
            name_lower = name.lower()
            for p in patterns:
                if p.lower() in name_lower:
                    return tool
        return None

    # ------------------------------------------------------------------
    # 业务接口
    # ------------------------------------------------------------------

    async def search_attractions(
        self, city: str, keywords: str = "景点"
    ) -> list[dict[str, Any]]:
        """
        搜索城市景点 POI。

        使用 maps_text_search 工具，关键词 + 城市限定。
        """
        tool = self._find_tool("maps_text_search")
        if tool is None:
            raise RuntimeError("未找到 maps_text_search 工具")

        result = await tool.ainvoke({
            "keywords": f"{keywords}|风景名胜|公园|文化|博物馆|寺庙",
            "city": city,
            "citylimit": True,
        })
        return self._normalize_result(result)

    async def search_hotels(self, city: str) -> list[dict[str, Any]]:
        """
        搜索城市酒店 POI。

        使用 maps_text_search 工具。
        """
        tool = self._find_tool("maps_text_search")
        if tool is None:
            raise RuntimeError("未找到 maps_text_search 工具")

        result = await tool.ainvoke({
            "keywords": "酒店|宾馆|住宿|旅馆",
            "city": city,
            "citylimit": True,
        })
        return self._normalize_result(result)

    async def get_weather(self, city: str) -> list[dict[str, Any]]:
        """
        查询城市天气预报。

        高德天气 MCP 返回多日预报数据。
        """
        tool = self._find_tool("maps_weather")
        if tool is None:
            raise RuntimeError("未找到天气查询工具，可用工具: " + str(list(self._tools.keys())))

        result = await tool.ainvoke({"city": city})
        return self._normalize_result(result)

    async def get_poi_detail(self, poi_id: str) -> dict[str, Any] | None:
        """
        获取 POI 详细信息（坐标、价格、评分等）。

        text_search 结果缺少 location / price / rating，
        需通过 maps_search_detail 逐条补全。
        """
        tool = self._find_tool("maps_search_detail")
        if tool is None:
            raise RuntimeError("未找到 maps_search_detail 工具")

        result = await tool.ainvoke({"id": poi_id})
        items = self._normalize_result(result)
        return items[0] if items else None

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_result(raw: Any) -> list[dict[str, Any]]:
        """
        统一 MCP 返回结果为 list[dict]。

        高德 MCP 返回格式: [{"type": "text", "text": "<JSON字符串>", "id": "..."}]
        从 text 字段中提取真正的 JSON 数据并展平 pois/forecasts。
        """
        import json as _json

        items: list[Any] = raw if isinstance(raw, list) else [raw]
        result: list[dict[str, Any]] = []

        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and "text" in item:
                try:
                    parsed = _json.loads(item["text"])
                except (_json.JSONDecodeError, TypeError):
                    continue
                if "pois" in parsed:
                    result.extend(parsed["pois"])
                elif "forecasts" in parsed:
                    result.extend(parsed["forecasts"])
                elif "lives" in parsed:
                    result.extend(parsed["lives"])
                elif isinstance(parsed, dict):
                    result.append(parsed)
                elif isinstance(parsed, list):
                    result.extend(parsed)
            else:
                result.append(item)

        return result


# ============================================================
# 模块级便捷函数（供 nodes.py 调用）
# ============================================================

async def get_amap_manager() -> AmapMCPManager:
    """获取 MCP 管理器单例（首次调用自动连接）"""
    global _manager, _lock

    if _manager is not None and _manager._connected:
        return _manager

    async with _lock:
        if _manager is not None and _manager._connected:
            return _manager

        if not AMAP_API_KEY:
            raise ValueError(
                "AMAP_API_KEY 未设置！请在 .env 中添加:\n"
                "AMAP_API_KEY=your_key_here"
            )

        _manager = AmapMCPManager(AMAP_API_KEY)
        await _manager.connect()
        return _manager


async def close_amap_manager() -> None:
    """关闭 MCP 连接"""
    global _manager
    if _manager is not None:
        await _manager.close()
        _manager = None


def is_mcp_available() -> bool:
    """检查 MCP 是否可用（API Key 已配置）"""
    return bool(AMAP_API_KEY)


__all__ = [
    "AmapMCPManager",
    "get_amap_manager",
    "close_amap_manager",
    "is_mcp_available",
]
