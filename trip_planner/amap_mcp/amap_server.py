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
    # 地理编码（辅助城市定位）
    # ------------------------------------------------------------------

    _geo_cache: dict[str, dict[str, str]] = {}  # city_name → {province, city, adcode}

    async def _geocode_city(self, city: str) -> dict[str, str]:
        """将城市名解析为省份+城市+adcode，缓存结果"""
        if city in self._geo_cache:
            return self._geo_cache[city]

        tool = self._find_tool("maps_geo")
        if tool is None:
            return {}

        try:
            result = await tool.ainvoke({"address": city})
            items = self._normalize_result(result)
            if items and isinstance(items[0], dict):
                geo = items[0]
                info = {
                    "province": str(geo.get("province", "")),
                    "city": str(geo.get("city", "")),
                    "district": str(geo.get("district", "")),
                    "adcode": str(geo.get("adcode", "")),
                    "location": str(geo.get("location", "")),
                }
                self._geo_cache[city] = info
                return info
        except Exception:
            pass

        self._geo_cache[city] = {}
        return {}

    # ------------------------------------------------------------------
    # 业务接口
    # ------------------------------------------------------------------

    async def search_attractions(
        self, city: str, keywords: str = "景点"
    ) -> list[dict[str, Any]]:
        """
        搜索城市景点 POI。

        先地理编码获取行政区域，再用「省份+城市+关键词」精准搜索。
        """
        tool = self._find_tool("maps_text_search")
        if tool is None:
            raise RuntimeError("未找到 maps_text_search 工具")

        # 地理编码获取省份上下文，避免 POI 歧义漂移
        geo = await self._geocode_city(city)
        province = geo.get("province", "")
        geo_city = geo.get("city", city) if geo else city

        # 构造搜索：省份限定 + 城市限定 + 关键词
        search_city = f"{province}{geo_city}" if province else city
        search_kw = f"{city}|{keywords}|风景名胜|公园|文化|博物馆|寺庙"

        result = await tool.ainvoke({
            "keywords": search_kw,
            "city": search_city,
            "citylimit": False if province else True,
        })
        return self._normalize_result(result)

    async def search_hotels(self, city: str) -> list[dict[str, Any]]:
        """
        搜索城市酒店 POI。

        策略：
        1. 地理编码获取中心点坐标 + 行政区（district）
        2. 用 maps_around_search 以中心点周边检索酒店
        3. 校验结果属于目标行政区，过滤跨城市异地酒店
        """
        geo = await self._geocode_city(city)
        location = geo.get("location", "")
        district = geo.get("district", "")

        # 优先周边检索（有坐标时）
        if location:
            around_tool = self._find_tool("maps_around_search")
            if around_tool is not None:
                try:
                    result = await around_tool.ainvoke({
                        "keywords": "酒店|宾馆|客栈|民宿|住宿",
                        "location": location,
                        "radius": "10000",  # 10km 半径
                    })
                    items = self._normalize_result(result)
                    # 过滤：只保留目标行政区内的酒店
                    filtered = self._filter_by_region(items, district)
                    if filtered:
                        return filtered
                except Exception:
                    pass

        # 兜底：text_search（无坐标或周边检索失败）
        text_tool = self._find_tool("maps_text_search")
        if text_tool is None:
            raise RuntimeError("未找到 maps_text_search 工具")

        province = geo.get("province", "")
        geo_city = geo.get("city", city) if geo else city
        search_city = f"{province}{geo_city}" if province else city

        result = await text_tool.ainvoke({
            "keywords": f"{city}|酒店|宾馆|客栈|民宿",
            "city": search_city,
            "citylimit": False if province else True,
        })
        items = self._normalize_result(result)
        return self._filter_by_region(items, district)

    @staticmethod
    def _filter_by_region(items: list[dict[str, Any]], district: str) -> list[dict[str, Any]]:
        """
        按行政区过滤 POI，丢弃跨城市/跨区县结果。

        POI 的 pname/cityname/adname 字段用于判断所属行政区域。
        """
        if not district:
            return items

        filtered: list[dict[str, Any]] = []
        for item in items:
            pname = str(item.get("pname", ""))
            cityname = str(item.get("cityname", ""))
            adname = str(item.get("adname", ""))
            address = str(item.get("address", ""))
            name = str(item.get("name", ""))

            # 组合文本用于匹配
            haystack = f"{pname}{cityname}{adname}{address}{name}"

            # 区县名（去掉"县/区/市"后缀做宽松匹配）
            district_core = district.replace("县", "").replace("区", "").replace("市", "")
            if district_core and district_core in haystack:
                filtered.append(item)
                continue

            # 若 POI 明确属于其他区县（有 adname 但不同），丢弃
            if adname and district_core and district_core not in adname:
                continue

            # 无法判断时保留（保守策略，交给下游 LLM 判断）
            filtered.append(item)

        return filtered

    async def get_weather(self, city: str) -> list[dict[str, Any]]:
        """
        查询城市天气预报。

        优先用地理编码得到的 adcode，其次用城市名。
        """
        tool = self._find_tool("maps_weather")
        if tool is None:
            raise RuntimeError("未找到天气查询工具")

        # 尝试获取 adcode 做精准查询
        geo = await self._geocode_city(city)
        query = geo.get("adcode", city) if geo else city

        result = await tool.ainvoke({"city": query})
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
                elif "results" in parsed:
                    result.extend(parsed["results"])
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
