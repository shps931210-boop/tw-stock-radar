"""穩健型剔除獲利最不穩定的股票（事前登記：docs/prereg_steps_0101.md）。執行：SECTOR_CACHE=1 python -m app.steps_study"""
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
from .turn_study import comb

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "steps.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
        lv = db.read(con, "SELECT stock_id, period, total_liabilities, total_assets FROM financials WHERE total_assets > 0")
    for x in (fin, cf, lv):
        x["avail"] = x["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    SUE = A.sue_table(fe)
    lv["r"] = lv["total_liabilities"] / lv["total_assets"]
    LR = {(str(a), b): r for a, b, r in zip(lv["stock_id"], lv["period"], lv["r"])}
    EP = fe.assign(stock_id=fe["stock_id"].astype(str)).pivot_table(index="stock_id", columns="period", values="eps", aggfunc="last")
    EP = EP[sorted(EP.columns)]
    avail = {c: pb.fin_available(c) for c in EP.columns}

    def lev_up(sig):
        g = lv[lv["avail"] <= sig]
        out = set()
        for sid, per in g.groupby("stock_id")["period"].max().items():
            y, q = per.split("-Q")
            o, n = LR.get((str(sid), f"{int(y) - 1}-Q{q}")), LR.get((str(sid), per))
            if o is not None and n is not None and pd.notna(o) and pd.notna(n) and n - o >= 0.10:
                out.add(str(sid))
        return out

    def unstable(sig):
        cols = [c for c in EP.columns if avail[c] <= sig][-8:]
        if len(cols) < 6:
            return set()
        X = EP[cols]
        X = X[X.notna().sum(axis=1) >= 6]
        m, sd = X.mean(axis=1), X.std(axis=1)
        cv = (sd / m.abs()).where(m > 0, np.inf)
        r = cv.rank(pct=True, method="max")  # 修正：含 inf 時 quantile 會變 NaN（2027-01-01 首跑全空）
        return set(r[r > 0.8].index) if len(cv) else set()

    WS, WE, prev, preve, nex = [], [], set(), set(), []
    for p in P:
        f, sig = p["f"], p["signal"]
        ok = [q for q in SUE.index if pb.fin_available(str(q)) <= sig]
        sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
        ex = growth_at(fin, sdiv, sig)[0] | lev_up(sig)
        cp = cp_at(cf, f, sig)
        w = portfolio3(mask(f, "stable", ex), prev, cp, sue, True)
        WS.append(w)
        prev = {s for s in w if pd.notna(f["ret"].get(s))}
        ev = unstable(sig)
        nex.append(len(ev & set(w)))
        we = portfolio3(mask(f, "stable", ex | ev), preve, cp, sue, True)
        WE.append(we)
        preve = {s for s in we if pd.notna(f["ret"].get(s))}
        B1 = S.portfolio(f, "balanced", "SB")
        p["_b1"] = B1
    log(f"現行穩健名單中平均有 {np.mean(nex):.2f} 檔屬於獲利最不穩定 20%")
    W = {"base": WS, "EV80": WE, "base_balanced": [comb([(0.5, a), (0.5, p['_b1'])]) for a, p in zip(WS, P)],
         "BEV_ref": [comb([(0.5, a), (0.5, p['_b1'])]) for a, p in zip(WE, P)]}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    base = {"EV80": "base", "BEV_ref": "base_balanced"}
    res = {}
    for k, r in R.items():
        a = np.array(r)
        res[k] = {**NS.stats(Q, r, R[base[k]] if k in base else None), "mdd": S.mdd(r), "worst": round(float(a.min()) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "dev_total": round(float(np.prod(1 + a[dev]) - 1) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + a[~dev]) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_steps_0101.md", "data": "db-backup 2026-12-25 (prices to 2026-12-24)",
            "generated_at": config.now().isoformat(timespec="seconds"), "periods": len(P), "t_need": T_NEED,
            "avg_flagged_in_base": round(float(np.mean(nex)), 2),
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1), "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": ["EV80"] if res["EV80"].get("passed") else [], "improves": ["EV80"] if res["EV80"].get("improves") else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], x.get("improves"))
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_mdd"], r["avg_flagged_in_base"], r["passed"], r["improves"])
