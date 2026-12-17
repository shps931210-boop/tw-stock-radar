"""漲停後的延續（2026-12-04 事前登記：docs/prereg_limitup_1204.md）。執行：python -m app.limitup_study。"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import exdiv_study as X
from . import pit_backtest as pb
from . import selection_study as ss

X.T_NEED = 2.4
OUT = config.ROOT / "history" / "backtest" / "limitup.json"
MIN_N, MAX_N, LOOK, LIM = 5, 30, 5, 0.095


def rev_yoy_latest(rev: pd.DataFrame, sig: str) -> pd.Series:
    """訊號日已公告（次月 10 日後）的最新一期月營收年增率。"""
    R = rev.pivot_table(index="ym", columns="stock_id", values="revenue", aggfunc="last")
    R.index = pd.PeriodIndex(R.index, freq="M")
    ok = [p for p in R.index if pb.rev_available(str(p)) <= sig]
    if not ok:
        return pd.Series(dtype=float)
    p = max(ok)
    prev = p - 12
    if prev not in R.index:
        return pd.Series(dtype=float)
    return (R.loc[p] / R.loc[prev] - 1).replace([np.inf, -np.inf], np.nan)


def periods(D: dict) -> list[dict]:
    dates, CR, C = D["dates"], D["CR"], D["C"]
    pos = {d: k for k, d in enumerate(dates)}
    day_ret = CR / CR.shift(1) - 1
    hi120 = C.rolling(120, min_periods=100).max()
    val = D["V20"]
    out = []
    for sig, _, _ in ss.signal_dates(dates):
        i = pos[sig]
        if i + 1 + A.HOLD >= len(dates):
            break
        uni = A.universe(D, i)
        w = day_ret.iloc[i - LOOK + 1: i + 1][uni]
        lu = w.columns[(w >= LIM).any()]
        base = val.iloc[i][lu].sort_values(ascending=False)
        yoy = rev_yoy_latest(D["rev"], sig)
        c = {"LU1": list(base.index[:MAX_N]),
             "LU2": [s for s in base.index if (yoy.get(s) or -1) > 0][:MAX_N],
             "LU3": [s for s in base.index if C[s].iloc[i] >= hi120[s].iloc[i] * 0.9999][:MAX_N]}
        b = D["bo"].iloc[i + 1 + A.HOLD] / D["bo"].iloc[i + 1] - 1
        if not np.isfinite(b):
            continue
        row = {"signal": sig, "bench": float(b), "cands": len(lu)}
        for k, ids in c.items():
            h = A.hold(D, ids, i + 1, i + 1 + A.HOLD) if len(ids) >= MIN_N else {}
            row[k] = {"excess": h.get("excess", 0.0), "in": bool(h), "n": h.get("n", 0), "big_loss": h.get("big_loss"), "yield": None}
        out.append(row)
    return out


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    P = periods(D)
    log(f"{len(P)} 期，{time.time() - t0:.0f} 秒")
    res = {"schema_version": 1, "prereg": "docs/prereg_limitup_1204.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": D["dates"][-1], "t_need": X.T_NEED, "cost_pct": round(A.COST * 100, 3),
           "results": {k: X.judge(P, k) for k in ("LU1", "LU2", "LU3")}, "periods": P}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    return res


if __name__ == "__main__":
    for k, v in run()["results"].items():
        print(k, {x: v[x] for x in ("dev", "t", "halves", "holdout", "periods_in_dev", "periods_in_holdout", "beat_share_in", "big_loss", "by_year", "passed")})
