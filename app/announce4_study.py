"""公告後反應第四輪（事前登記：docs/prereg_announce4_1129.md）→ history/backtest/announce4.json。

再換兩種還沒測過的「好消息」，時點、成交、成本、判定都沿用 app/announce_study.py：
P1 月營收：年增率連續 6 個月以上為正（持續成長），且公告期強過 0050；
E1 季報：單季 EPS 由虧轉盈（去年同季 ≤ 0、這一季 > 0），且公告期強過 0050。

用法：python -m app.announce4_study [資料庫檔名]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import pit_backtest as pb

STUDY_VERSION = "2026-11-29"
OUT = Path(__file__).resolve().parent.parent / "history" / "backtest" / "announce4.json"
STREAK = 6
NAMES = {"P1": f"月營收：年增率連續 {STREAK} 個月以上為正且公告期強過 0050，連續月數與強度綜合最高 10 檔",
         "E1": "季報：單季 EPS 由虧轉盈且公告期強過 0050，EPS 改善幅度與強度綜合最高 10 檔"}


def streak_table(rev: pd.DataFrame) -> pd.DataFrame:
    """每檔每月「年增率連續為正」的月數；未滿 STREAK 個月記為 NaN（不入選）。"""
    R = rev.pivot_table(index="ym", columns="stock_id", values="revenue", aggfunc="last")
    R.index = pd.PeriodIndex(R.index, freq="M")
    R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M")).astype(float)
    up = (R > R.shift(12)) & R.notna() & R.shift(12).notna()
    out = np.zeros(up.shape)
    u = up.to_numpy()
    for k in range(len(u)):
        out[k] = np.where(u[k], (out[k - 1] if k else 0) + 1, 0)
    s = pd.DataFrame(out, index=R.index, columns=R.columns)
    return s.where(s >= STREAK)


def turn_table(fin: pd.DataFrame) -> pd.DataFrame:
    F = fin.pivot_table(index="period", columns="stock_id", values="eps", aggfunc="last").astype(float).sort_index()
    prev = F.shift(4)
    return (F - prev).where((F > 0) & (prev <= 0))


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    S, Q = streak_table(D["rev"]), turn_table(D["fin"])
    dates = D["dates"]
    M = []
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        P = A.monthly_picks(D, S, ym, i)["R2"]          # 同一個綜合排序：驚喜換成連續成長月數
        M.append({"ym": str(ym), "signal": dates[i], "P1": A.hold(D, P, i + 1, nxt + 1) | {"picks": P}})
    E = []
    for per in Q.index:
        av = pb.fin_available(per)
        if av < A.START:
            continue
        i = A._first_on_or_after(dates, av)
        if i is None or i + 1 + A.HOLD >= len(dates):
            continue
        P = A.quarterly_picks(D, Q, per, i)["Q1"]
        E.append({"period": per, "signal": dates[i], "E1": A.hold(D, P, i + 1, i + 1 + A.HOLD) | {"picks": P}})
    A.NAMES.update(NAMES)
    res = {"P1": A.judge(M, "P1"), "E1": A.judge(E, "E1")}
    strip = lambda X: [{k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "picks"}) for k, v in e.items()} for e in X]
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_announce4_1129.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "data_end": dates[-1], "holdout_from": A.HOLDOUT_FROM,
            "cost_pct": round(A.COST * 100, 3), "t_need": A.T_NEED, "results": res, "passed": [k for k, v in res.items() if v["passed"]],
            "monthly": strip(M), "quarterly": strip(E), "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(r["results"], ensure_ascii=False, indent=1))
