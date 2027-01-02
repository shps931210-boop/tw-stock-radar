"""產業動能調整 0050 產業比重（2026-12-06 事前登記：docs/prereg_indmom_1206.md）。

在 SB（照 0050 產業比重、候選限市值前 150 大）上，依產業過去 5 期（跳過最近一期）相對 0050 的強弱，比重 ×1.5／×0.5。
執行：SECTOR_CACHE=1 python -m app.indmom_study（用 data/sector_periods.pkl）。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import config
from . import norm_study as NS
from . import sector_study as S

T_NEED = 2.3
MODES = {"stable": "穩健型", "balanced": "均衡型"}
OUT = config.ROOT / "history" / "backtest" / "indmom.json"
LOOK, SKIP, UP, DOWN = 5, 1, 1.5, 0.5


def ind_returns(p) -> pd.Series:
    f = p["f"]
    cap = pd.to_numeric(f["cap"], errors="coerce")
    top = cap.dropna().sort_values(ascending=False).index[:S.LARGE]
    g = f.loc[top].assign(cap=cap[top]).dropna(subset=["ret"])
    return g.groupby("industry").apply(lambda x: float(np.average(x["ret"], weights=x["cap"])), include_groups=False)


def tilt(P, i) -> dict[str, float]:
    """回傳 {產業: 倍數}；歷史不足就空的（不調整）。"""
    lo, hi = i - SKIP - LOOK, i - SKIP   # 第 i−6 … i−2 期
    if lo < 0:
        return {}
    R = [ind_returns(P[j]) for j in range(lo, hi)]
    b = float(np.prod([1 + P[j]["bench"] for j in range(lo, hi)]) - 1)
    out = {}
    for ind in set().union(*[r.index for r in R]):
        if all(ind in r.index for r in R):
            m = float(np.prod([1 + r[ind] for r in R]) - 1)
            out[ind] = UP if m > b else DOWN
    return out


def portfolio(f, mode, mult) -> dict:
    w = S.portfolio(f, mode, "SB")
    if not w:
        return w
    w = {s: x * mult.get(f.loc[s, "industry"], 1.0) for s, x in w.items()}
    t = sum(w.values())
    return {s: x / t for s, x in w.items()}


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    M = [tilt(P, i) for i in range(len(P))]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    elec = lambda W: round(float(np.mean([sum(x for s, x in w.items() if any(k in p["f"].loc[s, "industry"] for k in ("電子", "半導體", "電腦", "通信")))
                                          for w, p in zip(W, P)])) * 100, 1)
    res = {}
    for m, name in MODES.items():
        WB = [S.portfolio(p["f"], m, "SB") for p in P]
        WI = [portfolio(p["f"], m, mu) for p, mu in zip(P, M)]
        rb, ri = S.net(P, WB), S.net(P, WI)
        res[m] = {"name": name}
        for k, r, W, base in (("SB", rb, WB, None), ("IM", ri, WI, rb)):
            res[m][k] = {**NS.stats(Q, r, base), "mdd": S.mdd(r), "elec_weight": elec(W),
                         "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                         "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    up_share = round(float(np.mean([np.mean([v == UP for v in mu.values()]) for mu in M if mu])) * 100, 1)
    return {"schema_version": 1, "prereg": "docs/prereg_indmom_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "industries_up_share": up_share,
            "results": res, "passed": [f"IM_{m}" for m in MODES if res[m]["IM"]["passed"]],
            "improves": [f"IM_{m}" for m in MODES if res[m]["IM"]["improves"]],
            "last": {"signal": P[-1]["signal"], "tilt": M[-1]}}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k in ("SB", "IM"):
            x = v[k]
            print(m, k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"],
                  "vs", x.get("vs_base"), "mdd", x["mdd"], "elec", x["elec_weight"], "ho_tot", x["holdout_total"], "tot", x["full_total"],
                  x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], "up share", r["industries_up_share"], "passed", r["passed"], "improves", r["improves"])
    print("last", r["last"])
