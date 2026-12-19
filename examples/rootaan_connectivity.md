# 可选示例 — 行程生成后检查移动数据需求

这个独立示例读取 `POST /api/plan-trip` 的成功响应。它使用项目已有的
`MultiServerMCPClient` 和 Streamable HTTP，单独连接 ROOTAAN。原有高德工具、
Mock 模式与 `PlanTripResponse` 保持不变。无需启动 FastAPI、高德或 DeepSeek。

ROOTAAN 是第三方服务。开启前应说明数据用途，并针对本次查询取得用户明确同意。
本示例发送国家代码、含首尾日的天数、总 GB、已有套餐覆盖情况、设备状态、
语音需求和界面语言。城市、日期、预算、完整行程、请求 ID 和密钥均留在本机。
网络请求也会向服务端暴露常规连接信息（如 IP 地址）。

## 使用虚构数据试运行

在项目根目录使用 Python 3.12 和已安装的 `langchain-mcp-adapters`。该版本需支持
`MultiServerMCPClient.session` 和 `streamable_http`。运行下面的命令会建立真实连接，
但只用虚构数据检查一次覆盖需求，不购买或跳转到商家。

```sh
python examples/rootaan_connectivity.py --preview
```

示例是日本 7 天、总计 10 GB，已有套餐覆盖范围未知。预期结果为
`{"decision": "confirm", "questions": ["coverage"]}`。不传参数只显示帮助。

## 在用户主动发起检查时调用

```python
from examples.rootaan_connectivity import check

async def on_check(plan_json, user_confirmed):
    # 仅为演示。实际使用时每个条件都应让用户确认，不能按城市推断。
    return await check(
        plan_json, country="JP", gb=10, coverage="unknown",
        device="ready", needs_voice=False, consent=user_confirmed,
    )
```

仅适用于单一国家或地区。请在用户主动点击后调用，不能将 `use_mcp=true` 当作用户同意。
`consent` 默认为 `False`。只允许调用 `https://rootaan.com/mcp` 的
`check_trip_connectivity`。未明确同意时直接返回 `disabled`，不联网。
查询失败或超时时保留原有行程，不添加推荐。

- `confirm` 表示需要补充信息。已有服务足够（`covered`）或不兼容（`incompatible`）时停止。
- 只有明确缺少服务且匹配到有效方案时才显示 `review`。用户自行选择是否打开。
  请在链接旁保留 `disclosure`，并标明 **广告 · Yoho Mobile 仅提供数据服务，购买后 ROOTAAN 可能获得佣金**。
- 该示例由 ROOTAAN 提供，未更改本项目的默认配置。它不会打开商家页面、下单或付款。
