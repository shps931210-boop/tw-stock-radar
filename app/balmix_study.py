"""均衡型改成一半穩健名單＋一半均衡名單（2026-12-13 事前登記：docs/prereg_balmix_1213.md）。執行：SECTOR_CACHE=1 python -m app.balmix_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import buffer_study as B
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .cop_study import cp_at
from .issue_study import growth_at, mask
from .secsurp_study import portfolio

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "balmix.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
    fin["avail"] = fin["period"].map(pb.fin_available)
    cf["avail"] = cf["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    WS, prev = [], set()
    for p in P:
        f = mask(p["f"], "stable", growth_at(fin, sdiv, p["signal"])[0])
        w = portfolio(f, "stable", prev, cp_at(cf, p["f"], p["signal"]), True)
        WS.append(w)
        prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
    WB = [portfolio(p["f"], "balanced", set(), None, False) for p in P]
    WM = []
    for a, b in zip(WS, WB):
        m = {s: 0.5 * a.get(s, 0) + 0.5 * b.get(s, 0) for s in set(a) | set(b)}
        WM.append(m)
    out = {"stable_now": WS, "current": WB, "BM50": WM}
    R = {k: S.net(P, W) for k, W in out.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k != "BM50" else R["current"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(out[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_balmix_1213.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": ["BM50"] if res["BM50"]["passed"] else [], "improves": ["BM50"] if res["BM50"]["improves"] else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
