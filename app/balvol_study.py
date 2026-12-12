"""均衡型產業名單剔除高波動股（2026-12-13 事前登記：docs/prereg_balvol_1213.md）。執行：SECTOR_CACHE=1 python -m app.balvol_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import buffer_study as B
from . import config, db
from . import norm_study as NS
from . import sector_study as S
from .issue_study import mask
from .secsurp_study import portfolio

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "balvol.json"
CUTS = {"VB80": 80, "VB90": 90}


def vol_table() -> pd.DataFrame:
    with db.connect("stocks.db") as con:
        px = db.read(con, "SELECT stock_id, date, close FROM prices WHERE close > 0")
    c = px.pivot(index="date", columns="stock_id", values="close").sort_index()
    return c.pct_change(fill_method=None).rolling(60, min_periods=40).std()


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    V = vol_table()
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    out = {"current": [portfolio(p["f"], "balanced", set(), None, False) for p in P]}
    for k, cut in CUTS.items():
        W = []
        for p in P:
            f = p["f"]
            d = V.index[V.index <= p["signal"]]
            rk = pd.to_numeric(f["rk_balanced"], errors="coerce").dropna().index
            v = V.loc[d[-1]].reindex(rk) if len(d) else pd.Series(dtype=float)
            pct = v.rank(pct=True) * 100
            W.append(portfolio(mask(f, "balanced", set(pct[pct >= cut].index)), "balanced", set(), None, False))
        out[k] = W
    R = {k: S.net(P, W) for k, W in out.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "current" else R["current"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(out[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1),
                  "changed": round(float(np.mean([len(set(a) - set(b)) for a, b in zip(out[k], out["current"])])), 2)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_balvol_1213.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in CUTS if res[k]["passed"]], "improves": [k for k in CUTS if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "ho_tot", x["holdout_total"], "tot", x["full_total"], "chg", x["changed"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
