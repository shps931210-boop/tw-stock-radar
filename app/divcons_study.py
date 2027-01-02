"""穩健型只挑連年配發現金股利（2026-12-19 事前登記：docs/prereg_divcons_1219.md）。執行：SECTOR_CACHE=1 python -m app.divcons_study"""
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
OUT = config.ROOT / "history" / "backtest" / "divcons.json"


def payers(cash: set, ids, year: int, n: int) -> set:
    return {s for s in ids if all((s, y) in cash for y in range(year - n, year))}


def run(log=print) -> dict:
    from .secsurp_study import portfolio
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        dc = db.read(con, "SELECT stock_id, year FROM dividends WHERE cash > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
    fin["avail"] = fin["period"].map(pb.fin_available)
    cf["avail"] = cf["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    cash = {(str(a), int(b)) for a, b in zip(dc["stock_id"], dc["year"])}
    SUE = A.sue_table(fe)
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    W = {}
    for key, n in (("base", 0), ("DV3", 3), ("DV5", 5)):
        W[key], prev = [], set()
        for p in P:
            ok = [q for q in SUE.index if pb.fin_available(str(q)) <= p["signal"]]
            sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
            f = mask(p["f"], "stable", growth_at(fin, sdiv, p["signal"])[0])
            if n:
                keep = payers(cash, f.index, int(p["signal"][:4]), n)
                f = f.copy()
                f.loc[~f.index.isin(keep), "rk_stable"] = np.nan
            w = portfolio3(f, prev, cp_at(cf, p["f"], p["signal"]), sue, True)
            W[key].append(w)
            prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
    WB = [portfolio(p["f"], "balanced", set(), None, False) for p in P]
    mix = lambda a, b: {s: 0.5 * a.get(s, 0) + 0.5 * b.get(s, 0) for s in set(a) | set(b)}
    for key in ("base", "DV3", "DV5"):
        W["bal_" + key] = [mix(a, b) for a, b in zip(W[key], WB)]
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        base = None if k in ("base", "bal_base") else R["bal_base" if k.startswith("bal_") else "base"]
        res[k] = {**NS.stats(Q, r, base), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1), "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_divcons_1219.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("DV3", "DV5") if res[k].get("passed")], "improves": [k for k in ("DV3", "DV5") if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
