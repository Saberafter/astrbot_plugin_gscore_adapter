"""AstrBot LLM Tool 用的轻量 Steam 游戏搜索与极简摘要抓取模块.

仅返回极短单行结构化摘要供大模型自然接话，高颜值详情卡片由 gsuid_core 侧
ParserUID 统一渲染发送，避免重复维护渲染逻辑与膨胀对话上下文 Token。
"""

from __future__ import annotations

import asyncio
import json
import re
import time

import httpx

STEAM_STORE_BASE = "https://store.steampowered.com"
STEAM_API_BASE = "https://api.steampowered.com"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

_REVIEW_CN: dict[str, str] = {
    "Overwhelmingly Positive": "好评如潮",
    "Very Positive": "特别好评",
    "Positive": "好评",
    "Mostly Positive": "多半好评",
    "Mixed": "褒贬不一",
    "Mostly Negative": "多半差评",
    "Negative": "差评",
    "Very Negative": "特别差评",
    "Overwhelmingly Negative": "差评如潮",
}

_FX_FALLBACK = {"CNY": 1.0, "UAH": 5.75, "USD": 0.138, "JPY": 21.2, "HKD": 1.07}
_FX_CACHE: tuple[float, dict[str, float]] | None = None
_FX_TTL = 12 * 3600


def _norm(text: str) -> str:
    return re.sub(r"[\s:：·\-—_'\"™®©()（）\[\]【】!！?？.,，。]+", "", text).lower()


def _fmt_count(value: int | None) -> str:
    if value is None:
        return ""
    if value >= 10000:
        return f"{value / 10000:.1f}万"
    return f"{value:,}"


def _fmt_cny(val: float | None) -> str:
    if val is None:
        return ""
    if abs(val - round(val)) < 0.005:
        return f"¥{int(round(val))}"
    return f"¥{val:.2f}".rstrip("0").rstrip(".")


async def _get_cny_rates(client: httpx.AsyncClient) -> dict[str, float]:
    global _FX_CACHE
    now = time.monotonic()
    if _FX_CACHE is not None and now - _FX_CACHE[0] < _FX_TTL:
        return _FX_CACHE[1]
    rates = dict(_FX_FALLBACK)
    ok = False
    try:
        r = await client.get("https://open.er-api.com/v6/latest/CNY", timeout=6.0)
        if r.status_code == 200:
            raw = r.json().get("rates")
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, (int, float)) and v > 0:
                        rates[str(k).upper()] = float(v)
                ok = True
    except Exception:
        pass
    ts = now if ok else (now - _FX_TTL + 900)
    _FX_CACHE = (ts, rates)
    return rates


async def _search_appid(client: httpx.AsyncClient, query: str) -> str | None:
    term = query.strip()
    if not term:
        return None
    if term.isascii() and term.isdigit():
        return term

    norm_term = _norm(term)
    skip_suffixes = ("soundtrack", "original soundtrack", "ost", "artbook", "原声带", "demo")
    wants_extra = any(k in term.lower() for k in ("ost", "soundtrack", "原声", "demo", "试玩"))

    for cc, lang in (("cn", "schinese"), ("us", "english")):
        try:
            r = await client.get(
                f"{STEAM_STORE_BASE}/api/storesearch/",
                params={"term": term, "l": lang, "cc": cc},
                headers=_HEADERS,
                timeout=8.0,
            )
            r.raise_for_status()
            items = r.json().get("items")
            if not isinstance(items, list) or not items:
                continue
            valid = [it for it in items if isinstance(it, dict) and str(it.get("id") or "").isdigit()]
            if not valid:
                continue
            for it in valid:
                if _norm(str(it.get("name") or "")) == norm_term:
                    return str(it["id"])
            if not wants_extra:
                for it in valid:
                    low = str(it.get("name") or "").lower()
                    if not any(s in low for s in skip_suffixes):
                        return str(it["id"])
            return str(valid[0]["id"])
        except Exception:
            continue
    return None


async def _fetch_app(client: httpx.AsyncClient, appid: str, cc: str, filters: str = "") -> dict | None:
    params: dict[str, str] = {"appids": appid, "cc": cc, "l": "schinese"}
    if filters:
        params["filters"] = filters
    try:
        r = await client.get(f"{STEAM_STORE_BASE}/api/appdetails", params=params, headers=_HEADERS, timeout=10.0)
        r.raise_for_status()
        entry = r.json().get(str(appid))
        if isinstance(entry, dict) and entry.get("success") and isinstance(entry.get("data"), dict):
            return entry["data"]
    except Exception:
        pass
    return None


async def _fetch_reviews(client: httpx.AsyncClient, appid: str) -> str:
    try:
        r = await client.get(
            f"{STEAM_API_BASE}/IUserReviewsService/GetAppReviews/v1/",
            params={"input_json": json.dumps({"appid": int(appid), "languages": [], "review_type": 0, "num_per_page": 1})},
            headers=_HEADERS,
            timeout=8.0,
        )
        r.raise_for_status()
        summary = r.json().get("response", {}).get("query_summary")
        if isinstance(summary, dict):
            total = int(summary.get("total_reviews") or 0)
            pos = int(summary.get("total_positive") or 0)
            if total > 0:
                pct = round(pos * 100 / total)
                desc = _REVIEW_CN.get(str(summary.get("review_score_desc") or ""), f"{pct}%好评")
                return f"{desc}({pct}%/{total:,}篇)"
    except Exception:
        pass
    return ""


async def _fetch_online(client: httpx.AsyncClient, appid: str) -> str:
    try:
        r = await client.get(
            f"{STEAM_API_BASE}/ISteamUserStats/GetNumberOfCurrentPlayers/v1/",
            params={"appid": appid},
            headers=_HEADERS,
            timeout=6.0,
        )
        r.raise_for_status()
        inner = r.json().get("response")
        if isinstance(inner, dict) and inner.get("result") == 1:
            cnt = int(inner.get("player_count") or 0)
            return _fmt_count(cnt)
    except Exception:
        pass
    return ""


async def lookup_steam_game(query: str) -> tuple[str | None, str]:
    """按游戏名或 AppID 查询并返回 (appid, 极简摘要文本)."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=12.0) as client:
        appid = await _search_appid(client, query)
        if not appid:
            return None, f"未在 Steam 商店找到「{query.strip()}」，可尝试换官方英文名重查。"

        cn_data, ua_data, review_str, online_str, rates = await asyncio.gather(
            _fetch_app(client, appid, "cn"),
            _fetch_app(client, appid, "ua", filters="price_overview"),
            _fetch_reviews(client, appid),
            _fetch_online(client, appid),
            _get_cny_rates(client),
        )

        region_label = "国区"
        detail = cn_data
        if detail is None:
            detail = await _fetch_app(client, appid, "us")
            region_label = "美区(国区不可用)"
        if detail is None:
            return appid, f"Steam AppID {appid}（详情拉取超时，已尝试推送卡片）"

        name = str(detail.get("name") or f"App {appid}").strip()
        parts: list[str] = [f"《{name}》(AppID {appid})"]

        if detail.get("is_free"):
            parts.append("免费开玩")
        else:
            po = detail.get("price_overview") if isinstance(detail.get("price_overview"), dict) else None
            if po:
                cur = str(po.get("currency") or "").upper()
                final_val = int(po.get("final") or 0) / 100.0
                init_val = int(po.get("initial") or 0) / 100.0
                disc = int(po.get("discount_percent") or 0)
                price_txt = f"¥{final_val:.2f}".rstrip("0").rstrip(".") if cur == "CNY" else f"{final_val:.2f} {cur}"
                if disc > 0:
                    init_txt = f"¥{init_val:.2f}".rstrip("0").rstrip(".") if cur == "CNY" else f"{init_val:.2f} {cur}"
                    parts.append(f"{region_label} {price_txt}(-{disc}%, 原价{init_txt})")
                else:
                    parts.append(f"{region_label} {price_txt}")
            else:
                rel = detail.get("release_date") if isinstance(detail.get("release_date"), dict) else {}
                parts.append("即将推出" if rel.get("coming_soon") else "暂未定价")

            # 乌区参考价
            ua_po = ua_data.get("price_overview") if isinstance(ua_data, dict) and isinstance(ua_data.get("price_overview"), dict) else None
            if ua_po:
                ua_cur = str(ua_po.get("currency") or "UAH").upper()
                ua_final = int(ua_po.get("final") or 0) / 100.0
                rate = rates.get(ua_cur)
                if rate and rate > 0:
                    cny = round(ua_final / rate, 2)
                    parts.append(f"乌区约{_fmt_cny(cny)}")

        if review_str:
            parts.append(f"评测:{review_str}")

        langs = str(detail.get("supported_languages") or "")
        if "简体中文" in langs or "Simplified Chinese" in langs:
            parts.append("支持简中")
        elif "繁体中文" in langs or "Traditional Chinese" in langs:
            parts.append("仅繁中")
        elif langs:
            parts.append("无中文")

        if online_str:
            parts.append(f"在线{online_str}")

        return appid, "，".join(parts) + "。"
