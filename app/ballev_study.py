"""均衡型舊名單那一半也剔除負債比大增（2026-12-28 事前登記：docs/prereg_ballev_1228.md）。執行：SECTOR_CACHE=1 python -m app.ballev_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import buffer_study as B
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .cop_study import cp_at
from .issue_study import growth_at, mask
from .stsue_study import portfolio3

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "ballev.json"


def run(log=print) -> dict:
    from .secsurp_study import portfolio
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
        lv = db.read(con, "SELECT stock_id, period, total_liabilities, total_assets FROM financials WHERE total_assets > 0")
    fin["avail"] = fin["period"].map(pb.fin_available)
    cf["avail"] = cf["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    SUE = A.sue_table(fe)
    lv["avail"] = lv["period"].map(pb.fin_available)
    lv["r"] = lv["total_liabilities"] / lv["total_assets"]
    LR = {(str(a), b): r for a, b, r in zip(lv["stock_id"], lv["period"], lv["r"])}

    def lev_up(sig):
        g = lv[lv["avail"] <= sig]
        out = set()
        for sid, per in g.groupby("stock_id")["period"].max().items():
            y, q = per.split("-Q")
            old, now = LR.get((str(sid), f"{int(y) - 1}-Q{q}")), LR.get((str(sid), per))
            if old is not None and now is not None and pd.notna(old) and pd.notna(now) and now - old >= 0.10:
                out.add(str(sid))
        return out
    LU = [lev_up(p["signal"]) for p in P]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    WS, prev = [], set()
    for p, lu in zip(P, LU):
        ok = [q for q in SUE.index if pb.fin_available(str(q)) <= p["signal"]]
        sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
        f = mask(p["f"], "stable", growth_at(fin, sdiv, p["signal"])[0] | lu)
        w = portfolio3(f, prev, cp_at(cf, p["f"], p["signal"]), sue, True)
        WS.append(w)
        prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
    mix = lambda a, b: {s: 0.5 * a.get(s, 0) + 0.5 * b.get(s, 0) for s in set(a) | set(b)}
    WB, WQ = [], []
    for p, lu in zip(P, LU):
        WB.append(portfolio(p["f"], "balanced", set(), None, False))
        WQ.append(portfolio(mask(p["f"], "balanced", lu), "balanced", set(), None, False))
    log(f"舊均衡名單平均有 {np.mean([len(set(b) & lu) for b, lu in zip(WB, LU)]):.2f} 檔負債比大增")
    W = {"base": [mix(a, b) for a, b in zip(WS, WB)], "BLV": [mix(a, b) for a, b in zip(WS, WQ)]}
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_ballev_1228.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": ["BLV"] if res["BLV"]["passed"] else [], "improves": ["BLV"] if res["BLV"]["improves"] else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
