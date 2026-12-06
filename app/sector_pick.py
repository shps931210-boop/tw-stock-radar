"""照 0050 產業比重挑股（2026-12-05 使用者選「兩個都改」；研究：docs/result_sector_1205.md，版本 SB）。

穩健型、均衡型的正式精選改成：
1. 市值前 50 大普通股代表 0050，算各產業的市值比重 w。
2. 每個產業挑 round(w × 10) 檔（比重太小算出 0 檔的產業不持有，其餘比重按比例放大）。
3. 在該產業裡，從市值前 150 大、股價 ≥ 10 元、20 日平均成交金額 ≥ 5,000 萬、該模式有排名、
   推薦資格不是 excluded、流動性不是 D／E／F 的股票中，挑該模式分數最高的，產業內等權。
這些股票的推薦名次排在最前面（依權重、再依分數），其餘股票照原本順序往後排；原始分數與原始名次不動。
研究沒有套用 12/3 的高波動規則，所以這兩個模式的對齊名單也不套用（積極型不受影響）。

2026-12-06 使用者選「改」（研究：docs/result_buffer_1206.md）：穩健型加換股緩衝——上一份正式精選（history/picks）
已有、這次在同產業候選排名還在前 2k 名的股票先續抱，剩下名額才照分數補，減少無謂換股。均衡型不套用。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config

MODES = ("stable", "balanced")
BUFFER_MODES, BUF = ("stable",), 2
PICKS = config.ROOT / "history" / "picks"
N, BIG, LARGE = 10, 50, 150
NOTE = "照 0050 產業比重挑選（電子類比重和 0050 相同，每個產業挑分數最高的）"


def _num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def previous(mode: str, before: str, picks: Path = PICKS) -> set[str]:
    """資料日之前最新一份正式精選的前 N 名（同一天多版取最後一版）。"""
    fs = sorted((f for f in picks.glob("*.json") if f.name[:10] < before), key=lambda f: (f.name[:10], f.stat().st_mtime))
    for f in reversed(fs):
        try:
            got = json.loads(f.read_text("utf-8")).get("rec_picks", {}).get(mode) or []
        except (OSError, ValueError):
            continue
        if got:
            return {x["stock_id"] for x in got[:N]}
    return set()


def weights(rows: list[dict], mode: str, prev: set[str] | frozenset = frozenset()) -> dict[str, float]:
    com = [r for r in rows if r.get("is_common") and _num(r.get("market_cap"))]
    cap = pd.Series({r["stock_id"]: _num(r["market_cap"]) for r in com}).sort_values(ascending=False)
    if len(cap) < BIG:
        return {}
    by = {r["stock_id"]: r for r in com}
    big = cap.index[:BIG]
    wi = cap[big].groupby([by[s].get("industry") or "" for s in big]).sum()
    wi = wi / wi.sum()
    k = (wi * N).round().astype(int)
    k = k[k > 0]
    wi = wi[k.index] / wi[k.index].sum()
    large = set(cap.index[:LARGE])

    def ok(r):
        rec = ((r.get("ai") or {}).get("rec") or {}).get(mode) or {}
        return (r["stock_id"] in large and (r["ai"]["modes"][mode].get("rank")) and (_num(r.get("close")) or 0) >= 10
                and (_num(r.get("avg_value_20")) or 0) >= 5e7 and rec.get("recommendation_eligibility") != "excluded"
                and r.get("liquidity_grade") not in ("D", "E", "F", "?") and not r.get("disposition"))

    out = {}
    for ind, n in k.items():
        cand = [r["stock_id"] for r in sorted((r for r in com if (r.get("industry") or "") == ind and ok(r)), key=lambda r: r["ai"]["modes"][mode]["rank"])]
        keep = [x for x in cand[: BUF * n] if x in prev][:n]
        c = keep + [x for x in cand if x not in keep][: n - len(keep)]
        for x in c:
            out[x] = float(wi[ind]) / len(c)
    t = sum(out.values())
    return {s: x / t for s, x in out.items()} if t else {}


def apply(rows: list[dict], picks: Path = PICKS) -> dict:
    """改寫穩健、均衡型的推薦名次（ai.rec[mode].rank），並記錄每檔建議比重。回傳摘要給 snapshot。"""
    by = {r["stock_id"]: r for r in rows}
    asof = max((str(r.get("date") or "")[:10] for r in rows), default="") or config.today().isoformat()
    info = {}
    for mode in MODES:
        prev = previous(mode, asof, picks) if mode in BUFFER_MODES else set()
        w = weights(rows, mode, prev)
        if not w:
            continue
        head = sorted(w, key=lambda s: (-w[s], by[s]["ai"]["modes"][mode]["rank"]))
        rest = sorted((r["stock_id"] for r in rows if (((r.get("ai") or {}).get("rec") or {}).get(mode) or {}).get("rank") and r["stock_id"] not in w),
                      key=lambda s: by[s]["ai"]["rec"][mode]["rank"])
        for i, s in enumerate(head, 1):
            rec = by[s]["ai"]["rec"].setdefault(mode, {})
            rec.update(rank=i, recommendation_eligibility="normal", recommendation_cap_reason=None, weight=round(w[s] * 100, 1), sector_match=True)
        for i, s in enumerate(rest, len(head) + 1):
            by[s]["ai"]["rec"][mode]["rank"] = i
        info[mode] = {"n": len(head), "weights": {s: round(w[s] * 100, 1) for s in head},
                      **({"buffer": {"kept": sorted(set(head) & prev), "previous": sorted(prev)}} if mode in BUFFER_MODES else {})}
    return {"rule": NOTE, "doc": "docs/result_sector_1205.md", "buffer_rule": "穩健型：上一份精選已有、同產業排名還在前 2 倍名額內就續抱（docs/result_buffer_1206.md）",
            "modes": info}
