"""產業名單內依市值分配比重（2026-12-11 事前登記：docs/prereg_inw_1211.md）。執行：SECTOR_CACHE=1 python -m app.inw_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import buffer_study as B
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .issue_study import growth_at, mask
from .secsurp_study import portfolio

T_NEED = 2.5
OUT = config.ROOT / "history" / "backtest" / "inw.json"
BUF = {"stable": True, "balanced": False}
POW = {"CW": 1.0, "SW": 0.5}


def reweight(f, w, pw):
    cap = pd.to_numeric(f["cap"], errors="coerce")
    ind = f["industry"]
    out = {}
    for k, g in pd.Series(w).groupby(ind.reindex(list(w)).values):
        c = cap.reindex(g.index).fillna(cap.reindex(g.index).median()).clip(lower=1) ** pw
        out.update((c / c.sum() * g.sum()).to_dict())
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
    fin["avail"] = fin["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    NI = [growth_at(fin, sdiv, p["signal"])[0] for p in P]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    res = {}
    for m, buf in BUF.items():
        W, prev = [], set()
        for p, ni in zip(P, NI):
            f = mask(p["f"], m, ni) if m == "stable" else p["f"]
            w = portfolio(f, m, prev if buf else set(), None, False)
            W.append(w)
            prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
        out = {"current": (W, S.net(P, W))}
        for k, pw in POW.items():
            V = [reweight(p["f"], w, pw) if w else w for p, w in zip(P, W)]
            out[k] = (V, S.net(P, V))
        rb = out["current"][1]
        res[m] = {}
        for key, (V, r) in out.items():
            res[m][key] = {**NS.stats(Q, r, None if key == "current" else rb), "mdd": S.mdd(r), "turnover": B.turnover(V),
                           "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                           "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1),
                           "max_weight": round(float(np.mean([max(v.values()) for v in V if v])) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    keys = [(k, m) for m in BUF for k in POW]
    return {"schema_version": 1, "prereg": "docs/prereg_inw_1211.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [f"{k}_{m}" for k, m in keys if res[m][k]["passed"]], "improves": [f"{k}_{m}" for k, m in keys if res[m][k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k, x in v.items():
            print(m, k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
                  "mdd", x["mdd"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], "maxw", x["max_weight"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
