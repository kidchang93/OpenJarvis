"""Tests for the official Naver Shopping collection and analysis tool."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx

from openjarvis.core.credentials import TOOL_CREDENTIALS
from openjarvis.tools.naver_shopping import (
    NaverShoppingTool,
    analyze_snapshots,
    collect_snapshot,
    normalize_search_items,
)

KST = ZoneInfo("Asia/Seoul")


def test_naver_shopping_credentials_are_configurable():
    assert TOOL_CREDENTIALS["naver_shopping"] == [
        "NAVER_CLIENT_ID",
        "NAVER_CLIENT_SECRET",
    ]


def test_openai_credentials_are_configurable():
    assert TOOL_CREDENTIALS["openai"] == ["OPENAI_API_KEY"]


def test_normalize_search_items_cleans_html():
    products = normalize_search_items(
        [
            {
                "productId": "123",
                "title": "<b>텀블러</b> &amp; 빨대",
                "lprice": "12900",
                "mallName": "테스트몰",
                "category1": "생활/건강",
            }
        ]
    )
    assert products[0]["search_exposure_rank"] == 1
    assert products[0]["product_name"] == "텀블러 & 빨대"
    assert products[0]["price_krw"] == 12900
    assert "sales" not in json.dumps(products[0]).lower()


def test_collect_snapshot_uses_official_api_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVER_CLIENT_ID", "client")
    monkeypatch.setenv("NAVER_CLIENT_SECRET", "secret")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "openapi.naver.com"
        assert request.headers["X-Naver-Client-Id"] == "client"
        return httpx.Response(
            200,
            json={
                "total": 1,
                "items": [
                    {
                        "productId": "p1",
                        "title": "상품",
                        "lprice": "1000",
                        "mallName": "몰",
                    }
                ],
            },
        )

    now = datetime(2026, 6, 15, 8, 0, tzinfo=KST)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        payload = collect_snapshot(
            query="텀블러",
            category_slug="living",
            data_dir=tmp_path,
            now=now,
            client=client,
        )

    path = Path(payload["snapshot_path"])
    assert path.is_file()
    assert payload["metric"] == "search_exposure_rank"
    assert payload["products"][0]["product_id"] == "p1"


def _write_snapshot(
    root: Path, slug: str, when: datetime, products: list[tuple[str, int]]
) -> None:
    path = root / slug / "snapshots" / f"{when:%Y-%m-%dT%H%M%S%z}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "collected_at": when.isoformat(),
        "products": [
            {
                "product_id": product_id,
                "product_name": product_id,
                "search_exposure_rank": rank,
                "price_krw": 1000,
                "mall_name": "mall",
                "url": f"https://example.com/{product_id}",
            }
            for product_id, rank in products
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_analyze_snapshots_aggregates_windows(tmp_path):
    today = date(2026, 6, 15)
    _write_snapshot(
        tmp_path,
        "living",
        datetime(2026, 6, 14, 8, tzinfo=KST),
        [("steady", 2), ("rising", 10)],
    )
    _write_snapshot(
        tmp_path,
        "living",
        datetime(2026, 6, 15, 8, tzinfo=KST),
        [("steady", 1), ("rising", 3)],
    )
    result = analyze_snapshots(
        category_slug="living",
        data_dir=tmp_path,
        today=today,
    )
    seven_day = result["windows"]["7d"]
    assert seven_day["observed_days"] == 2
    rows = {row["product_id"]: row for row in seven_day["products"]}
    assert rows["steady"]["days_seen"] == 2
    assert rows["rising"]["rank_change"] == -7


def test_analyze_keeps_only_latest_snapshot_per_day(tmp_path):
    day = datetime(2026, 6, 15, tzinfo=KST)
    _write_snapshot(tmp_path, "food", day, [("old", 1)])
    _write_snapshot(tmp_path, "food", day + timedelta(hours=2), [("new", 1)])
    result = analyze_snapshots(
        category_slug="food",
        data_dir=tmp_path,
        today=day.date(),
    )
    products = result["windows"]["1d"]["products"]
    assert [row["product_id"] for row in products] == ["new"]


def test_tool_reports_missing_credentials(monkeypatch):
    monkeypatch.delenv("NAVER_CLIENT_ID", raising=False)
    monkeypatch.delenv("NAVER_CLIENT_SECRET", raising=False)
    result = NaverShoppingTool().execute(
        action="collect",
        query="텀블러",
        category_slug="living",
    )
    assert result.success is False
    assert "NAVER_CLIENT_ID" in result.content


def test_tool_analyze_does_not_require_api_credentials(tmp_path):
    with patch.dict("os.environ", {}, clear=True):
        result = NaverShoppingTool().execute(
            action="analyze",
            category_slug="living",
            data_dir=str(tmp_path),
        )
    assert result.success is True
    assert '"1d"' in result.content


def test_trend_action_persists_raw_response(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVER_CLIENT_ID", "client")
    monkeypatch.setenv("NAVER_CLIENT_SECRET", "secret")
    payload = {
        "source": "naver_datalab_shopping_insight_api",
        "metric": "relative_keyword_click_ratio",
        "results": [],
    }
    with patch(
        "openjarvis.tools.naver_shopping.fetch_trend",
        return_value=payload,
    ):
        result = NaverShoppingTool().execute(
            action="trend",
            category_id="50000008",
            category_name="생활/건강",
            category_slug="living_health",
            keywords=["텀블러"],
            data_dir=str(tmp_path),
        )

    assert result.success is True
    content = json.loads(result.content)
    assert Path(content["trend_path"]).is_file()
