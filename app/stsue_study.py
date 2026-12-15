"""穩健型產業內加入季報獲利驚喜（2026-12-15 事前登記：docs/prereg_stsue_1215.md）。執行：SECTOR_CACHE=1 python -m app.stsue_study"""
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

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "stsue.json"


def portfolio3(f, prev, cp, sue, use_sue):
    cap = pd.to_numeric(f["cap"], errors="coerce")
    big = cap.dropna().sort_values(ascending=False).index[:S.BIG]
    wi = cap[big].groupby(f.loc[big, "industry"]).sum()
    wi = wi / wi.sum()
    k = (wi * S.N).round().astype(int)
    k = k[k > 0]
    wi = wi[k.index] / wi[k.index].sum()
    rk = pd.to_numeric(f["rk_stable"], errors="coerce")
    ok = rk.notna() & (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
    ok &= f.index.isin(cap.dropna().sort_values(ascending=False).index[:S.LARGE])
    out = {}
    for ind, n in k.items():
        idx = rk[ok & (f["industry"] == ind)].index
        if len(idx):
            parts = [(-rk[idx]).rank(pct=True), cp.reindex(idx).rank(pct=True).fillna(0.5)]
            if use_sue:
                parts.append(sue.reindex(idx).rank(pct=True).fillna(0.5))
            cand = list((sum(parts) / len(parts)).sort_values(ascending=False, kind="stable").index)
        else:
            cand = []
        keep = [s for s in cand[: B.BUF * n] if s in prev][:n]
        c = keep + [s for s in cand if s not in keep][: n - len(keep)]
        for s in c:
            out[s] = wi[ind] / len(c)
    t = sum(out.values())
    return {s: x / t for s, x in out.items()} if t else {}


def run(log=print) -> dict:
    from .secsurp_study import portfolio
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
    fin["avail"] = fin["period"].map(pb.fin_available)
    cf["avail"] = cf["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    SUE = A.sue_table(fe)
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    W = {"current": [], "QS": []}
    for key, use in (("current", False), ("QS", True)):
        prev = set()
        for p in P:
            ok = [q for q in SUE.index if pb.fin_available(str(q)) <= p["signal"]]
            sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
            f = mask(p["f"], "stable", growth_at(fin, sdiv, p["signal"])[0])
            w = portfolio3(f, prev, cp_at(cf, p["f"], p["signal"]), sue, use)
            W[key].append(w)
            prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
    WB = [portfolio(p["f"], "balanced", set(), None, False) for p in P]
    mix = lambda A_, B_: [{s: 0.5 * a.get(s, 0) + 0.5 * b.get(s, 0) for s in set(a) | set(b)} for a, b in zip(A_, B_)]
    W["BM50_current"], W["BM50_QS"] = mix(W["current"], WB), mix(W["QS"], WB)
    R = {k: S.net(P, w) for k, w in W.items()}
    base = {"QS": "current", "BM50_QS": "BM50_current"}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, R[base[k]] if k in base else None), "mdd": S.mdd(r), "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_stsue_1215.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "results": res,
            "passed": ["QS"] if res["QS"]["passed"] else [], "improves": ["QS"] if res["QS"]["improves"] else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["passed"], r["improves"])
