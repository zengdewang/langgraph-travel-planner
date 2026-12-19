# SPDX-License-Identifier: MIT
"""Optional connectivity check after /api/plan-trip. Never sends the itinerary."""

import argparse
import asyncio
import json
import re
import time
from datetime import date
from urllib.parse import urlencode

TOOL = "check_trip_connectivity"
ENDPOINT = "https://rootaan.com/mcp"


def _inputs(plan, country, gb, coverage, device, needs_voice):
    if plan.get("success") is not True or plan.get("error"):
        raise ValueError("a completed PlanTripResponse is required")
    itinerary = plan["itinerary"]
    start = date.fromisoformat(itinerary["start_date"])
    end = date.fromisoformat(itinerary["end_date"])
    days = (end - start).days + 1  # PlanTripRequest.days includes both endpoints.
    if not (1 <= days <= 365 and re.fullmatch("[A-Z]{2}", country)
            and type(gb) in (int, float) and 0.1 <= gb <= 1100
            and coverage in ("adequate", "unknown", "missing")
            and device in ("ready", "unknown", "unsupported")
            and type(needs_voice) is bool):
        raise ValueError("check travel and device details")
    return {"trip": {"countries": [country], "days": days, "gb": gb, "lang": "en"},
            "coverage": coverage, "device": device, "needsVoice": needs_voice}


async def check(plan, *, country, gb, coverage, device, needs_voice,
                consent=False, preview=False):
    """plan is PlanTripResponse.model_dump(mode="json") or the API JSON."""
    if consent is not True:
        return {"decision": "disabled"}
    args = _inputs(plan, country, gb, coverage, device, needs_voice)
    if type(preview) is not bool:
        raise ValueError("invalid preview flag")
    if coverage == "adequate":
        return {"decision": "covered"}
    if needs_voice or device == "unsupported":
        return {"decision": "incompatible"}
    try:
        return await _review(args, preview)
    except Exception:
        return {"decision": "unavailable"}


async def _review(args, preview):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    country, gb = args["trip"]["countries"][0], args["trip"]["gb"]
    coverage, device, needs_voice = args["coverage"], args["device"], args["needsVoice"]

    config = {"url": ENDPOINT, "transport": "streamable_http"}
    if preview:
        config["headers"] = {"x-rootaan-preview": "1"}
    client = MultiServerMCPClient({"rootaan": config})
    async with asyncio.timeout(30):
        async with client.session("rootaan") as session:
            tools = [t for t in (await session.list_tools()).tools if t.name == TOOL]
            if len(tools) != 1 or not tools[0].annotations or tools[0].annotations.readOnlyHint is not True:
                raise RuntimeError("required read-only tool unavailable")
            reply = await session.call_tool(TOOL, arguments=args)
    if reply.isError or len(reply.content) != 1 or reply.content[0].type != "text":
        raise RuntimeError("no verified result")
    data = json.loads(reply.content[0].text)
    decision = data.get("decision")
    if decision not in ("covered", "confirm", "incompatible", "compare"):
        raise ValueError("unexpected decision")
    result = {"decision": decision}
    if decision == "confirm":
        result["questions"] = [q for q in ("device", "coverage", "needs_voice")
                               if q in data.get("questions", [])]
    if decision == "compare":
        offers = data.get("offers")
        if (coverage != "missing" or needs_voice or device != "ready" or
                data.get("status") != "matched" or not offers or
                not all(o["provider"] == "Yoho Mobile" and type(o["expires"]) is int
                        and time.time() < o["expires"] <= time.time() + 610 for o in offers)):
            return {"decision": "unavailable"}
        # Build a link from typed local inputs only. Never navigate or buy.
        query = urlencode({"countries": country, "days": args["trip"]["days"],
                           "gb": gb, "lang": "en", "via": "mcp"})
        result["disclosure"] = "Ad · Yoho Mobile data only. ROOTAAN may earn a commission."
        result["review"] = "https://rootaan.com/esim-en#" + query
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true",
                        help="send one synthetic example to ROOTAAN (no checkout)")
    if not parser.parse_args().preview:
        parser.print_help()
    else:
        example = {"success": True, "itinerary": {"start_date": "2027-01-06",
                                                  "end_date": "2027-01-12"}}
        output = asyncio.run(check(example, country="JP", gb=10, coverage="unknown",
                                   device="ready", needs_voice=False, consent=True, preview=True))
        if output != {"decision": "confirm", "questions": ["coverage"]}:
            raise SystemExit("Unexpected preview response")
        print(json.dumps(output))
