"""剔除近一年大幅增資的股票（2026-12-09 事前登記：docs/prereg_issue_1209.md）。執行：SECTOR_CACHE=1 python -m app.issue_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import buffer_study as B
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .aggind_study import pick
from .secsurp_study import portfolio

T_NEED = 2.6
G_MAX = 0.10
OUT = config.ROOT / "history" / "backtest" / "issue.json"
BUF = {"stable": True, "balanced": False}


def growth_at(fin: pd.DataFrame, sdiv: set, sig: str) -> tuple[set, set]:
    """回傳 (NI 剔除名單, NC 剔除名單)。"""
    f = fin[fin["avail"] <= sig]
    ni, nc = set(), set()
    for sid, g in f.groupby("stock_id"):
        g = g.sort_values("period")
        last = g.iloc[-1]
        y, q = last["period"].split("-Q")
        prev = g[g["period"] == f"{int(y) - 1}-Q{q}"]
        if prev.empty or not prev.iloc[0]["share_capital"] or not last["share_capital"]:
            continue
        if last["share_capital"] / prev.iloc[0]["share_capital"] - 1 > G_MAX:
            ni.add(sid)
            if (sid, int(y)) not in sdiv and (sid, int(y) - 1) not in sdiv:
                nc.add(sid)
    return ni, nc


def mask(f, mode, drop):
    g = f.copy()
    g.loc[g.index.isin(drop), f"rk_{mode}"] = np.nan
    return g


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
    fin["avail"] = fin["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    X = [growth_at(fin, sdiv, p["signal"]) for p in P]
    log(f"平均每期 NI 剔除 {np.mean([len(a) for a, _ in X]):.0f} 檔、NC {np.mean([len(b) for _, b in X]):.0f} 檔")
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    res = {}
    for m in ("stable", "balanced", "aggressive"):
        out = {}
        for key, j in (("current", None), ("NI", 0), ("NC", 1)):
            if m == "aggressive":
                L = [pick(mask(p["f"], m, x[j]) if j is not None else p["f"], 2) for p, x in zip(P, X)]
                out[key] = (L, NS.net(Q, L))
                continue
            W, prev = [], set()
            for p, x in zip(P, X):
                f = mask(p["f"], m, x[j]) if j is not None else p["f"]
                w = portfolio(f, m, prev if BUF[m] else set(), None, False)
                W.append(w)
                prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
            out[key] = (W, S.net(P, W))
        rb = out["current"][1]
        res[m] = {}
        for key, (W, r) in out.items():
            base = [set(w) for w in out["current"][0]]
            res[m][key] = {**NS.stats(Q, r, None if key == "current" else rb), "mdd": S.mdd(r),
                           "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                           "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1),
                           "changed": round(float(np.mean([len(set(w) - b) for w, b in zip(W, base)])), 2)}
    b = np.array([p["bench"] for p in P])
    keys = [f"{k}_{m}" for m in res for k in ("NI", "NC")]
    return {"schema_version": 1, "prereg": "docs/prereg_issue_1209.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "results": res,
            "passed": [k for k in keys if res[k.split("_")[1]][k.split("_")[0]]["passed"]],
            "improves": [k for k in keys if res[k.split("_")[1]][k.split("_")[0]]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k, x in v.items():
            print(m, k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
                  "mdd", x["mdd"], "ho_tot", x["holdout_total"], "tot", x["full_total"], "chg", x["changed"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["passed"], r["improves"])
