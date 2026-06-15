"""Official Naver Shopping API collection and snapshot analysis."""

from __future__ import annotations

import html
import json
import os
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_KST = ZoneInfo("Asia/Seoul")
_SEARCH_URL = "https://openapi.naver.com/v1/search/shop.json"
_CATEGORY_TREND_URL = "https://openapi.naver.com/v1/datalab/shopping/categories"
_KEYWORD_TREND_URL = "https://openapi.naver.com/v1/datalab/shopping/category/keywords"
_VALID_TIME_UNITS = {"date", "week", "month"}
_VALID_WINDOWS = (1, 7, 30)


def _clean_text(value: Any) -> str:
    text = html.unescape(str(value or ""))
    return re.sub(r"<[^>]+>", "", text).strip()


def _credentials() -> tuple[str, str]:
    client_id = os.environ.get("NAVER_CLIENT_ID", "").strip()
    client_secret = os.environ.get("NAVER_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError(
            "NAVER_CLIENT_ID and NAVER_CLIENT_SECRET are required. "
            "Create an application in Naver Developers and enable Search and "
            "DataLab (Shopping Insight)."
        )
    return client_id, client_secret


def _headers() -> dict[str, str]:
    client_id, client_secret = _credentials()
    return {
        "X-Naver-Client-Id": client_id,
        "X-Naver-Client-Secret": client_secret,
        "User-Agent": "OpenJarvis/1.0",
    }


def _default_data_dir() -> Path:
    configured = os.environ.get("OPENJARVIS_SHOPPING_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".openjarvis" / "shopping" / "naver"


def _snapshot_path(data_dir: Path, category_slug: str, collected_at: datetime) -> Path:
    timestamp = collected_at.strftime("%Y-%m-%dT%H%M%S%z")
    return data_dir / category_slug / "snapshots" / f"{timestamp}.json"


def _trend_path(data_dir: Path, category_slug: str, collected_at: datetime) -> Path:
    timestamp = collected_at.strftime("%Y-%m-%dT%H%M%S%z")
    return data_dir / category_slug / "trends" / f"{timestamp}.json"


def normalize_search_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize Naver Shopping search results without inventing sales data."""
    products = []
    for rank, item in enumerate(items, start=1):
        products.append(
            {
                "search_exposure_rank": rank,
                "product_id": str(item.get("productId") or ""),
                "product_name": _clean_text(item.get("title")),
                "price_krw": int(item.get("lprice") or 0) or None,
                "mall_name": _clean_text(item.get("mallName")) or None,
                "brand": _clean_text(item.get("brand")) or None,
                "maker": _clean_text(item.get("maker")) or None,
                "category_path": [
                    _clean_text(item.get(f"category{level}"))
                    for level in range(1, 5)
                    if _clean_text(item.get(f"category{level}"))
                ],
                "url": item.get("link") or None,
                "image_url": item.get("image") or None,
            }
        )
    return products


def collect_snapshot(
    *,
    query: str,
    category_slug: str,
    display: int = 100,
    data_dir: Path | None = None,
    now: datetime | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Collect and persist one official Naver Shopping search snapshot."""
    display = max(1, min(int(display), 100))
    collected_at = now or datetime.now(_KST)
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        response = client.get(
            _SEARCH_URL,
            params={"query": query, "display": display, "start": 1, "sort": "sim"},
            headers=_headers(),
        )
        response.raise_for_status()
        raw = response.json()
    finally:
        if owns_client:
            client.close()

    payload = {
        "schema_version": 1,
        "source": "naver_shopping_search_api",
        "scope": "naver_shopping_search_results",
        "metric": "search_exposure_rank",
        "limitation": (
            "This is search exposure, not marketplace-wide Smart Store sales "
            "volume. Naver's public Search API does not expose sales counts."
        ),
        "query": query,
        "category_slug": category_slug,
        "collected_at": collected_at.isoformat(),
        "total_results": int(raw.get("total") or 0),
        "products": normalize_search_items(raw.get("items") or []),
    }
    path = _snapshot_path(data_dir or _default_data_dir(), category_slug, collected_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload["snapshot_path"] = str(path)
    return payload


def fetch_trend(
    *,
    category_id: str,
    category_name: str,
    start_date: str,
    end_date: str,
    time_unit: str,
    keywords: list[str] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch official relative click trends for a category or keywords."""
    if time_unit not in _VALID_TIME_UNITS:
        raise ValueError("time_unit must be one of: date, week, month")
    date.fromisoformat(start_date)
    date.fromisoformat(end_date)

    if keywords:
        url = _KEYWORD_TREND_URL
        body = {
            "startDate": start_date,
            "endDate": end_date,
            "timeUnit": time_unit,
            "category": category_id,
            "keyword": [
                {"name": keyword, "param": [keyword]} for keyword in keywords[:5]
            ],
        }
        metric = "relative_keyword_click_ratio"
    else:
        url = _CATEGORY_TREND_URL
        body = {
            "startDate": start_date,
            "endDate": end_date,
            "timeUnit": time_unit,
            "category": [{"name": category_name, "param": [category_id]}],
        }
        metric = "relative_category_click_ratio"

    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        response = client.post(url, headers=_headers(), json=body)
        response.raise_for_status()
        data = response.json()
    finally:
        if owns_client:
            client.close()

    return {
        "source": "naver_datalab_shopping_insight_api",
        "metric": metric,
        "limitation": "Ratios are relative click indices, not sales counts.",
        "request": body,
        "results": data.get("results") or [],
    }


def _load_daily_snapshots(
    data_dir: Path, category_slug: str, since: date
) -> list[dict[str, Any]]:
    snapshot_dir = data_dir / category_slug / "snapshots"
    latest_by_day: dict[date, tuple[datetime, dict[str, Any]]] = {}
    if not snapshot_dir.is_dir():
        return []
    for path in snapshot_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            collected_at = datetime.fromisoformat(payload["collected_at"])
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
        local_day = collected_at.astimezone(_KST).date()
        if local_day < since:
            continue
        current = latest_by_day.get(local_day)
        if current is None or collected_at > current[0]:
            latest_by_day[local_day] = (collected_at, payload)
    return [
        payload
        for _, payload in sorted(latest_by_day.values(), key=lambda item: item[0])
    ]


def analyze_snapshots(
    *,
    category_slug: str,
    data_dir: Path | None = None,
    windows: tuple[int, ...] = _VALID_WINDOWS,
    today: date | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Aggregate daily snapshots into 1, 7, and 30 day exposure insights."""
    today = today or datetime.now(_KST).date()
    data_dir = data_dir or _default_data_dir()
    result: dict[str, Any] = {
        "source": "local_naver_shopping_snapshots",
        "category_slug": category_slug,
        "generated_at": datetime.now(_KST).isoformat(),
        "metric": "search_exposure_rank",
        "limitation": (
            "Scores summarize observed Naver Shopping search exposure. "
            "They are not sales-volume estimates."
        ),
        "windows": {},
    }

    for days in windows:
        if days not in _VALID_WINDOWS:
            raise ValueError("windows may only contain 1, 7, and 30")
        snapshots = _load_daily_snapshots(
            data_dir, category_slug, today - timedelta(days=days - 1)
        )
        stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "ranks": [],
                "prices": [],
                "days_seen": set(),
                "product_name": None,
                "mall_name": None,
                "url": None,
            }
        )
        for snapshot in snapshots:
            snapshot_day = datetime.fromisoformat(snapshot["collected_at"]).date()
            for product in snapshot.get("products", []):
                product_id = product.get("product_id") or product.get("url")
                if not product_id:
                    continue
                row = stats[str(product_id)]
                row["ranks"].append(int(product["search_exposure_rank"]))
                if product.get("price_krw") is not None:
                    row["prices"].append(int(product["price_krw"]))
                row["days_seen"].add(snapshot_day.isoformat())
                row["product_name"] = product.get("product_name")
                row["mall_name"] = product.get("mall_name")
                row["url"] = product.get("url")

        products = []
        observed_days = len(snapshots)
        for product_id, row in stats.items():
            ranks = row["ranks"]
            days_seen = len(row["days_seen"])
            coverage = days_seen / observed_days if observed_days else 0.0
            average_rank = sum(ranks) / len(ranks)
            score = coverage * (1 / average_rank)
            products.append(
                {
                    "product_id": product_id,
                    "product_name": row["product_name"],
                    "mall_name": row["mall_name"],
                    "url": row["url"],
                    "days_seen": days_seen,
                    "coverage_ratio": round(coverage, 4),
                    "best_rank": min(ranks),
                    "average_rank": round(average_rank, 2),
                    "rank_change": ranks[-1] - ranks[0],
                    "latest_price_krw": row["prices"][-1] if row["prices"] else None,
                    "exposure_score": round(score, 6),
                }
            )
        products.sort(
            key=lambda item: (
                -item["exposure_score"],
                item["average_rank"],
                item["product_name"] or "",
            )
        )
        result["windows"][f"{days}d"] = {
            "requested_days": days,
            "observed_days": observed_days,
            "snapshot_count": len(snapshots),
            "products": products[: max(1, min(limit, 100))],
        }
    return result


@ToolRegistry.register("naver_shopping")
class NaverShoppingTool(BaseTool):
    """Collect official Naver Shopping data and analyze local snapshots."""

    tool_id = "naver_shopping"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="naver_shopping",
            description=(
                "Use official Naver APIs to collect Shopping search snapshots, "
                "fetch Shopping Insight click trends, or analyze 1/7/30-day "
                "snapshot exposure. This tool does not claim public sales volume."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["collect", "trend", "analyze"],
                    },
                    "query": {"type": "string"},
                    "category_slug": {"type": "string"},
                    "category_id": {"type": "string"},
                    "category_name": {"type": "string"},
                    "display": {"type": "integer"},
                    "start_date": {"type": "string"},
                    "end_date": {"type": "string"},
                    "time_unit": {
                        "type": "string",
                        "enum": ["date", "week", "month"],
                    },
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 5,
                    },
                    "data_dir": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["action"],
            },
            category="network",
            required_capabilities=["network:fetch"],
            metadata={
                "requires_api_key": "NAVER_CLIENT_ID,NAVER_CLIENT_SECRET",
                "official_api": True,
            },
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action") or "").strip().lower()
        data_dir_value = str(params.get("data_dir") or "").strip()
        data_dir = Path(data_dir_value).expanduser() if data_dir_value else None
        try:
            if action == "collect":
                query = str(params.get("query") or "").strip()
                category_slug = str(params.get("category_slug") or "").strip()
                if not query or not category_slug:
                    raise ValueError("collect requires query and category_slug")
                payload = collect_snapshot(
                    query=query,
                    category_slug=category_slug,
                    display=int(params.get("display") or 100),
                    data_dir=data_dir,
                )
            elif action == "trend":
                category_id = str(params.get("category_id") or "").strip()
                category_name = str(params.get("category_name") or "").strip()
                category_slug = str(params.get("category_slug") or "").strip()
                if not category_id or not category_name:
                    raise ValueError("trend requires category_id and category_name")
                today = datetime.now(_KST).date()
                payload = fetch_trend(
                    category_id=category_id,
                    category_name=category_name,
                    start_date=str(
                        params.get("start_date") or today - timedelta(days=30)
                    ),
                    end_date=str(params.get("end_date") or today),
                    time_unit=str(params.get("time_unit") or "date"),
                    keywords=params.get("keywords"),
                )
                if category_slug:
                    collected_at = datetime.now(_KST)
                    path = _trend_path(
                        data_dir or _default_data_dir(),
                        category_slug,
                        collected_at,
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    payload["trend_path"] = str(path)
            elif action == "analyze":
                category_slug = str(params.get("category_slug") or "").strip()
                if not category_slug:
                    raise ValueError("analyze requires category_slug")
                payload = analyze_snapshots(
                    category_slug=category_slug,
                    data_dir=data_dir,
                    limit=int(params.get("limit") or 20),
                )
            else:
                raise ValueError("action must be collect, trend, or analyze")
        except (ValueError, OSError, httpx.HTTPError, json.JSONDecodeError) as exc:
            return ToolResult(
                tool_name=self.tool_id,
                content=f"Naver Shopping operation failed: {exc}",
                success=False,
            )

        return ToolResult(
            tool_name=self.tool_id,
            content=json.dumps(payload, ensure_ascii=False, indent=2),
            success=True,
            metadata={"action": action},
        )


__all__ = [
    "NaverShoppingTool",
    "analyze_snapshots",
    "collect_snapshot",
    "fetch_trend",
    "normalize_search_items",
]
