"""景氣高峰陷阱（事前登記：docs/prereg_peak_1201.md）→ history/backtest/peak.json。

10/30 的 20 日批次和 11/17、11/18 的 5 日批次，穩健、均衡型前 10 名都有一半是航運、鋼鐵這類景氣循環股：
獲利剛好在高峰，所以本益比看起來很低、品質分數很高，接著獲利往下時股價大跌。
這裡測：把「近四季 EPS 是自己過去五年中位數兩倍以上」的股票排除，往下遞補，看穩健、均衡型會不會變好。
期數、名單、持有報酬沿用 app/regime_study.py 的快取（20 日不重疊、隔天開盤買、扣成本、0050）。

用法：python -m app.peak_study [資料庫檔名]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, db, valuation
from . import pit_backtest as pb
from . import regime_study as rs
from . import selection_study as ss

STUDY_VERSION = "2026-12-01"
OUT = Path(__file__).resolve().parent.parent / "history" / "backtest" / "peak.json"
N = 10
RATIO = 2.0
YEARS_Q = 20          # 過去 5 年（20 季）
MIN_Q = 12            # 至少 12 季近四季 EPS 才判斷
T_NEED = 2.3          # 2 個候選的 Bonferroni（單尾 5%）
NAMES = {"XS": "穩健型前 10 名，排除獲利在景氣高峰的股票（往下遞補）", "XB": "均衡型前 10 名，排除獲利在景氣高峰的股票（往下遞補）",
         "BS": "穩健型前 10 名（對照）", "BB": "均衡型前 10 名（對照）"}
SPEC = {"XS": ("stable", True), "XB": ("balanced", True), "BS": ("stable", False), "BB": ("balanced", False)}


class Peak:
    def __init__(self, fin: pd.DataFrame):
        self.s = {}
        for sid, g in fin.groupby("stock_id"):
            x = valuation.eps_ttm_series(g, True)      # 用金融業較晚的期限，避免偷看
            if x:
                self.s[sid] = ([a for a, _ in x], np.array([b for _, b in x], float))

    def at(self, sid: str, day: str) -> bool | None:
        """True＝近四季 EPS 在高峰（≥ 過去 5 年中位數 2 倍，或過去中位數 ≤ 0 但現在 > 0）；資料不足回傳 None。"""
        x = self.s.get(sid)
        if not x:
            return None
        when, v = x
        i = int(np.searchsorted(when, day, side="right")) - 1
        if i < MIN_Q:
            return None
        cur, past = v[i], v[max(0, i - YEARS_Q):i]
        if len(past) < MIN_Q or cur <= 0:
            return False if cur <= 0 else None
        med = float(np.median(past))
        return bool(cur >= RATIO * med) if med > 0 else True


def pick(p: dict, key: str, pk: Peak) -> tuple[list[str], int]:
    mode, excl = SPEC[key]
    df = p["df"]
    if not len(df):
        return [], 0
    c = f"rk_{mode}"
    ranked = list(df[df[c].notna()].sort_values(c).index)
    if not excl:
        return ranked[:N], 0
    out = [s for s in ranked if not pk.at(s, p["signal"])]
    dropped = sum(1 for s in ranked[:N] if pk.at(s, p["signal"]))
    return out[:N], dropped


def net(P: list[dict], picks: list[list[str]]) -> list[float]:
    out, prev = [], set()
    for p, ids in zip(P, picks):
        if not ids:
            out.append(0.0)
            prev = set()
            continue
        r = p["df"]["ret"].reindex(ids)
        new = [s for s in ids if s not in prev and pd.notna(r.get(s))]
        out.append(float(r.fillna(0).sum() / len(ids) - pb.COST * len(new) / len(ids)))
        prev = set(ids)
    return out


def judge(P: list[dict], R: dict, key: str) -> dict:
    v = rs.judge(P, R[key], "STABLE")
    v.pop("reference_only", None)
    v["name"] = NAMES[key]
    if key in ("BS", "BB"):
        v["reference_only"] = True
        return v
    b = np.array([p["bench"] for p in P], float)
    r, base = np.array(R[key], float), np.array(R["BS" if key == "XS" else "BB"], float)
    ex, d = r - b, r - base
    dev = np.array([p["signal"] < rs.HOLDOUT_FROM for p in P])
    idx = np.flatnonzero(dev)
    h1, h2 = idx[: len(idx) // 2], idx[len(idx) // 2:]
    t, td = ss._t(ex[dev]), ss._t(d[dev])
    v["vs_base"] = {"dev": round(float(d[dev].mean()) * 100, 2), "t": None if td is None else round(td, 2),
                    "halves": [round(float(d[h1].mean()) * 100, 2), round(float(d[h2].mean()) * 100, 2)],
                    "holdout": round(float(d[~dev].mean()) * 100, 2)}
    v["improves"] = bool(td is not None and td >= T_NEED and d[h1].mean() > 0 and d[h2].mean() > 0 and d[~dev].mean() > 0)
    v["checks"] = {f"開發段平均贏 0050 且 t ≥ {T_NEED}": bool(ex[dev].mean() > 0 and t is not None and t >= T_NEED),
                   "開發段前後兩半都贏 0050": bool(ex[h1].mean() > 0 and ex[h2].mean() > 0),
                   "保留段平均贏 0050": bool(ex[~dev].mean() > 0)}
    v["passed"] = all(v["checks"].values())
    return v


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    os.environ.setdefault("REGIME_CACHE", "1")
    P = [p for p in rs.collect(dbname, log) if p["bench"] is not None and np.isfinite(p["bench"])]
    with db.connect(dbname) as con:
        pk = Peak(db.read(con, "SELECT stock_id, period, eps FROM financials"))
    R, drops = {}, {}
    for k in NAMES:
        got = [pick(p, k, pk) for p in P]
        R[k] = net(P, [g[0] for g in got])
        drops[k] = round(float(np.mean([g[1] for g in got])), 2)
    res = {k: judge(P, R, k) for k in NAMES}
    for k in ("XS", "XB"):
        res[k]["avg_dropped_from_top10"] = drops[k]
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_peak_1201.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "holdout_from": rs.HOLDOUT_FROM, "periods": len(P),
            "cost_pct": round(pb.COST * 100, 3), "t_need": T_NEED, "results": res,
            "passed": [k for k in res if res[k].get("passed")], "improves": [k for k in res if res[k].get("improves")],
            "rows": [{"signal": p["signal"], "bench": round(p["bench"] * 100, 2), **{k: round(R[k][i] * 100, 2) for k in NAMES}}
                     for i, p in enumerate(P)], "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, v in r["results"].items():
        print(k, json.dumps({x: v[x] for x in v if x != "name"}, ensure_ascii=False))
