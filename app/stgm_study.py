"""穩健型剔除毛利率大幅下滑（2026-12-29 事前登記：docs/prereg_stgm_1229.md）。執行：SECTOR_CACHE=1 python -m app.stgm_study"""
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
from .cop_study import cp_at
from .issue_study import growth_at, mask
from .r2s3_study import surge3
from .stsue_study import portfolio3
from .turn_study import comb, eq

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "stgm.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
        lv = db.read(con, "SELECT stock_id, period, total_liabilities, total_assets FROM financials WHERE total_assets > 0")
        gm = db.read(con, "SELECT stock_id, period, revenue, gross_profit FROM financials")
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
            old = LR.get((str(sid), f"{int(y) - 1}-Q{q}"))
            now = LR.get((str(sid), per))
            if old is not None and now is not None and pd.notna(old) and pd.notna(now) and now - old >= 0.10:
                out.add(str(sid))
        return out
    gm["avail"] = gm["period"].map(pb.fin_available)

    def gm_down(sig):
        g = gm[gm["avail"] <= sig].sort_values("period").groupby("stock_id").tail(8)
        out = set()
        for sid, x in g.groupby("stock_id"):
            if len(x) < 8 or x[["revenue", "gross_profit"]].isna().any().any():
                continue
            r0, r1 = x["revenue"].iloc[:4].sum(), x["revenue"].iloc[4:].sum()
            if r0 <= 0 or r1 <= 0:
                continue
            if x["gross_profit"].iloc[4:].sum() / r1 - x["gross_profit"].iloc[:4].sum() / r0 <= -0.05:
                out.add(str(sid))
        return out
    WS, prev = [], set()
    WL, prevl, nlev = [], set(), []
    for p in P:
        ok = [q for q in SUE.index if pb.fin_available(str(q)) <= p["signal"]]
        sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
        ni = growth_at(fin, sdiv, p["signal"])[0]
        cp = cp_at(cf, p["f"], p["signal"])
        lu = lev_up(p["signal"])
        w = portfolio3(mask(p["f"], "stable", ni | lu), prev, cp, sue, True)
        WS.append(w)
        prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
        gd = gm_down(p["signal"])
        nlev.append(len(gd & set(w)))
        wl = portfolio3(mask(p["f"], "stable", ni | lu | gd), prevl, cp, sue, True)
        WL.append(wl)
        prevl = {s for s in wl if pd.notna(p["f"]["ret"].get(s))}
    log(f"現行穩健名單中平均有 {np.mean(nlev):.2f} 檔毛利率大降")
    W = {"base": WS, "GM5": WL}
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
    return {"schema_version": 1, "prereg": "docs/prereg_stgm_1229.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": ["GM5"] if res["GM5"].get("passed") else [], "improves": ["GM5"] if res["GM5"].get("improves") else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
