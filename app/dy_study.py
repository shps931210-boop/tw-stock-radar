"""產業名單內優先挑高殖利率股（2026-12-10 事前登記：docs/prereg_dy_1210.md）。執行：SECTOR_CACHE=1 python -m app.dy_study"""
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

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "dy.json"
BUF = {"stable": True, "balanced": False}


def yield_at(ex: pd.DataFrame, f: pd.DataFrame, sig: str) -> pd.Series:
    lo = (pd.Timestamp(sig) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    e = ex[(ex["date"] > lo) & (ex["date"] <= sig)]
    y = e.groupby("stock_id")["y"].sum()
    return y.reindex(f.index).fillna(0.0)


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        ex = db.read(con, "SELECT stock_id, date, prev_close, ref_price FROM exrights WHERE prev_close > 0")
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
    ex["y"] = ((ex["prev_close"] - ex["ref_price"]) / ex["prev_close"]).clip(lower=0)
    fin["avail"] = fin["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    NI = [growth_at(fin, sdiv, p["signal"])[0] for p in P]
    Y = [yield_at(ex, p["f"], p["signal"]) for p in P]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    res = {}
    for m, buf in BUF.items():
        out = {}
        for key, use in (("current", False), ("DY", True)):
            W, prev = [], set()
            for p, y, ni in zip(P, Y, NI):
                f = mask(p["f"], m, ni) if m == "stable" else p["f"]
                w = portfolio(f, m, prev if buf else set(), y, use)
                W.append(w)
                prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
            out[key] = (W, S.net(P, W))
        rb = out["current"][1]
        res[m] = {}
        for key, (W, r) in out.items():
            res[m][key] = {**NS.stats(Q, r, None if key == "current" else rb), "mdd": S.mdd(r), "turnover": B.turnover(W),
                           "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                           "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1),
                           "avg_yield": round(float(np.mean([sum(w.get(s, 0) * y.get(s, 0) for s in w) for w, y in zip(W, Y)])) * 100, 2)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_dy_1210.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "results": res,
            "passed": [f"DY_{m}" for m in BUF if res[m]["DY"]["passed"]], "improves": [f"DY_{m}" for m in BUF if res[m]["DY"]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k, x in v.items():
            print(m, k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
                  "mdd", x["mdd"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], "yld", x["avg_yield"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["passed"], r["improves"])
