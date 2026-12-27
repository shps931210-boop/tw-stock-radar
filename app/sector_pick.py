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

2026-12-09 使用者選「改」（研究：docs/result_issue_1209.md，候選 NI）：穩健型不選近一年股本增加超過 10% 的股票
（現金增資、可轉債轉換、配股），用當天已可使用的最新一季股本和四季前比。均衡型不套用。

2026-12-12 使用者選「改」（研究：docs/result_cop_1212.md，候選 CP）：穩健型在同產業候選裡，改用
「分數排名百分位」與「現金獲利能力百分位（近四季營業現金流 ÷ 總資產）」的平均排序；資料不足當 0.5。均衡型不套用。

2026-12-13 使用者選「改」（研究：docs/result_balmix_1213.md，候選 BM50）：均衡型的建議比重改成
0.5 × 穩健名單比重 + 0.5 × 均衡自己的產業名單比重（同一檔兩邊都有就相加），推薦名次依合併後比重排序。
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
ISSUE_MODES, ISSUE_MAX = ("stable",), 0.10
LEV_MODES = ("balanced",)   # 2026-12-28 研究 ballev BLV：均衡型（自己那一半）只剔除負債比大增，不剔除增資
LEV_UP = 0.10   # 2026-12-27 研究 stlev LV10：負債比一年上升 ≥ 10 個百分點，穩健型同樣剔除
CP_MODES = ("stable",)
MIX = {"balanced": ("stable", 0.5)}   # 均衡＝一半穩健名單＋一半均衡名單
ISSUE_REASON = "近一年股本增加超過 10%（增資或轉換），穩健型不選"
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


def issuers(dbname: str = "stocks.db", today: str | None = None) -> set[str]:
    """最新可用一季股本比四季前多 ISSUE_MAX 以上的股票（季報可用日照 pit_backtest.fin_available）。"""
    from . import db
    from . import pit_backtest as pb
    today = today or config.today().isoformat()
    with db.connect(dbname) as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
    if fin.empty:
        return set()
    fin = fin[fin["period"].map(pb.fin_available) <= today]
    sc = {(str(a), b): float(c) for a, b, c in zip(fin["stock_id"], fin["period"], fin["share_capital"])}
    out = set()
    for sid, per in fin.groupby("stock_id")["period"].max().items():
        y, q = per.split("-Q")
        old = sc.get((str(sid), f"{int(y) - 1}-Q{q}"))
        if old and sc[(str(sid), per)] / old - 1 > ISSUE_MAX:
            out.add(str(sid))
    return out



def leverage_up(dbname: str = "stocks.db", today: str | None = None) -> set[str]:
    """最新可用一季負債比（總負債 ÷ 總資產）比四季前上升 LEV_UP 以上的股票（研究：docs/result_stlev_1227.md）。"""
    from . import db
    from . import pit_backtest as pb
    today = today or config.today().isoformat()
    with db.connect(dbname) as con:
        fin = db.read(con, "SELECT stock_id, period, total_liabilities, total_assets FROM financials WHERE total_assets > 0")
    if fin.empty:
        return set()
    fin = fin[fin["period"].map(pb.fin_available) <= today]
    lr = {(str(a), b): float(c) / float(d) for a, b, c, d in zip(fin["stock_id"], fin["period"], fin["total_liabilities"], fin["total_assets"])
          if c is not None and c == c}
    out = set()
    for sid, per in fin.groupby("stock_id")["period"].max().items():
        y, q = per.split("-Q")
        old, now = lr.get((str(sid), f"{int(y) - 1}-Q{q}")), lr.get((str(sid), per))
        if old is not None and now is not None and now - old >= LEV_UP:
            out.add(str(sid))
    return out

def cash_profit(dbname: str = "stocks.db", today: str | None = None) -> dict[str, float]:
    """近四季（當天已可使用）營業現金流加總 ÷ 最新一季總資產；四季不齊的不列。"""
    from . import db
    from . import pit_backtest as pb
    today = today or config.today().isoformat()
    with db.connect(dbname) as con:
        f = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
    if f.empty:
        return {}
    f = f[f["period"].map(pb.fin_available) <= today]
    g = f.sort_values("period").groupby("stock_id").tail(4)
    n = g.groupby("stock_id")["ocf"].count()
    ta = g.groupby("stock_id")["total_assets"].last()
    cp = (g.groupby("stock_id")["ocf"].sum() / ta)[(n == 4) & (ta > 0)]
    return {str(k): float(v) for k, v in cp.items()}


def sue_latest(dbname: str = "stocks.db", today: str | None = None) -> dict[str, float]:
    """季報獲利驚喜（announce_study.sue_table），用當天已可使用的最新一季。"""
    from . import announce_study as A
    from . import db
    from . import pit_backtest as pb
    today = today or config.today().isoformat()
    with db.connect(dbname) as con:
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
    if fe.empty:
        return {}
    S = A.sue_table(fe)
    ok = [q for q in S.index if pb.fin_available(str(q)) <= today]
    return {str(k): float(v) for k, v in S.loc[ok[-1]].dropna().items()} if ok else {}


def _order(cand: list[str], cp: dict | None, sue: dict | None = None) -> list[str]:
    """cand 依原始名次排好；有 cp（和 sue）時改用 名次百分位＋現金獲利百分位（＋獲利驚喜百分位）平均排序。"""
    if not cp or not cand:
        return cand
    parts = [pd.Series(range(len(cand), 0, -1), index=cand, dtype=float).rank(pct=True),
             pd.Series({s: cp.get(s) for s in cand}, dtype=float).rank(pct=True).fillna(0.5)]
    if sue:
        parts.append(pd.Series({s: sue.get(s) for s in cand}, dtype=float).rank(pct=True).fillna(0.5))
    return list((sum(parts) / len(parts)).sort_values(ascending=False, kind="stable").index)


def weights(rows: list[dict], mode: str, prev: set[str] | frozenset = frozenset(),
            drop: set[str] | frozenset = frozenset(), cp: dict | None = None, sue: dict | None = None) -> dict[str, float]:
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
                and r.get("liquidity_grade") not in ("D", "E", "F", "?") and not r.get("disposition") and r["stock_id"] not in drop)

    out = {}
    for ind, n in k.items():
        cand = [r["stock_id"] for r in sorted((r for r in com if (r.get("industry") or "") == ind and ok(r)), key=lambda r: r["ai"]["modes"][mode]["rank"])]
        cand = _order(cand, cp, sue)
        keep = [x for x in cand[: BUF * n] if x in prev][:n]
        c = keep + [x for x in cand if x not in keep][: n - len(keep)]
        for x in c:
            out[x] = float(wi[ind]) / len(c)
    t = sum(out.values())
    return {s: x / t for s, x in out.items()} if t else {}


def apply(rows: list[dict], picks: Path = PICKS, issued: set[str] | None = None, cp: dict | None = None,
          sue: dict | None = None, lev: set[str] | None = None) -> dict:
    """改寫穩健、均衡型的推薦名次（ai.rec[mode].rank），並記錄每檔建議比重。回傳摘要給 snapshot。"""
    by = {r["stock_id"]: r for r in rows}
    asof = max((str(r.get("date") or "")[:10] for r in rows), default="") or config.today().isoformat()
    info, got = {}, {}
    for mode in MODES:
        prev = previous(mode, asof, picks) if mode in BUFFER_MODES else set()
        drop = (issued or set()) if mode in ISSUE_MODES else (lev or set()) if mode in LEV_MODES else set()
        w = weights(rows, mode, prev, drop, cp if mode in CP_MODES else None, sue if mode in CP_MODES else None)
        if not w:
            continue
        got[mode] = w
        src = {}
        if mode in MIX and MIX[mode][0] in got:
            other, k = MIX[mode]
            ow = got[other]
            src = {s: ("both" if s in w and s in ow else other if s in ow else mode) for s in set(w) | set(ow)}
            w = {s: (1 - k) * w.get(s, 0) + k * ow.get(s, 0) for s in src}
        rk = lambda s: (by[s]["ai"]["modes"].get(mode) or {}).get("rank") or 10 ** 9
        head = sorted(w, key=lambda s: (-w[s], rk(s)))
        rest = sorted((r["stock_id"] for r in rows if (((r.get("ai") or {}).get("rec") or {}).get(mode) or {}).get("rank") and r["stock_id"] not in w),
                      key=lambda s: by[s]["ai"]["rec"][mode]["rank"])
        for i, s in enumerate(head, 1):
            rec = by[s]["ai"]["rec"].setdefault(mode, {})
            rec.update(rank=i, recommendation_eligibility="normal", recommendation_cap_reason=None, weight=round(w[s] * 100, 1), sector_match=True)
            if src:
                rec["mix_from"] = src[s]
        for i, s in enumerate(rest, len(head) + 1):
            by[s]["ai"]["rec"][mode]["rank"] = i
        info[mode] = {"n": len(head), "weights": {s: round(w[s] * 100, 1) for s in head},
                      **({"buffer": {"kept": sorted(set(head) & prev), "previous": sorted(prev)}} if mode in BUFFER_MODES else {}),
                      **({"issue_excluded": sorted(drop & set(by))} if mode in ISSUE_MODES else {})}
        for s in drop & set(by):
            rec = (by[s].get("ai") or {}).get("rec", {}).get(mode)
            if rec is not None:
                rec["issue_excluded"] = ISSUE_REASON
    return {"rule": NOTE, "doc": "docs/result_sector_1205.md", "buffer_rule": "穩健型：上一份精選已有、同產業排名還在前 2 倍名額內就續抱（docs/result_buffer_1206.md）",
            "mix_rule": "均衡型：一半穩健名單、一半均衡名單（docs/result_balmix_1213.md）",
            "sue_rule": "穩健型：同產業內再加入季報獲利驚喜一起排序（docs/result_stsue_1215.md）",
            "cash_rule": "穩健型：同產業內用分數與現金獲利能力（近四季營業現金流 ÷ 總資產）一起排序（docs/result_cop_1212.md）",
            "issue_rule": "穩健型：近一年股本增加超過 10% 不選（docs/result_issue_1209.md）",
            "modes": info}
