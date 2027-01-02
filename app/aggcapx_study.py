"""排除擴產股／低擴產名單（2026-12-25 事前登記：docs/prereg_aggcapx_1225.md）。執行：SECTOR_CACHE=1 python -m app.aggcapx_study"""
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
from .aggs13_study import lists
from .aggsurp_study import blend
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .turn_study import comb, eq

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggcapx.json"


def cx_table(fin: pd.DataFrame, sig: str) -> pd.DataFrame:
    g = fin[fin["avail"] <= sig].sort_values("period").groupby("stock_id").tail(8)
    rows = {}
    for sid, x in g.groupby("stock_id"):
        if len(x) < 8 or x["capex"].isna().any() or x["revenue"].isna().any():
            continue
        cx0, cx1 = x["capex"].iloc[:4].sum(), x["capex"].iloc[4:].sum()
        rv0, rv1 = x["revenue"].iloc[:4].sum(), x["revenue"].iloc[4:].sum()
        ta = x["total_assets"].iloc[-1]
        if cx0 > 0 and pd.notna(ta) and ta > 0 and cx0 / ta >= 0.01:
            rows[sid] = (cx1 / cx0, (rv1 / rv0 - 1) if rv0 > 0 else np.nan)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["cxr", "rg"])


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, revenue, capex, total_assets FROM financials")
    fin["avail"] = fin["period"].map(pb.fin_available)
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    base, xc, alc, nx = [], [], [], []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13 = eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {}
        ai = eq(blend(p["f"], surprise_at(S1, p["signal"]), 30))
        w = comb([(0.5, ai), (0.5, s13)])
        base.append(w)
        U = list(A.universe(D, i))
        T = cx_table(fin, p["signal"]).reindex(U).dropna(subset=["cxr"])
        pr = T["cxr"].rank(pct=True)
        hot = set(pr.index[pr >= 0.9])
        kept = {s: v for s, v in w.items() if s not in hot}
        nx.append(len(w) - len(kept))
        tot = sum(kept.values())
        xc.append({s: v / tot for s, v in kept.items()} if tot > 0 else w)
        L = T[(T["cxr"] <= 1.0) & (T["rg"] > 0)].sort_values("rg", ascending=False, kind="stable")
        alc.append(comb([(0.5, ai), (0.25, s13), (0.25, eq(list(L.index[:A.N])))]))
    log(f"XC 平均拿掉 {np.mean(nx):.1f} 檔")
    W = {"base": base, "XC": xc, "ALC": alc}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggcapx_1225.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "avg_dropped_xc": round(float(np.mean(nx)), 1), "t_need": T_NEED,
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("XC", "ALC") if res[k].get("passed")], "improves": [k for k in ("XC", "ALC") if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
