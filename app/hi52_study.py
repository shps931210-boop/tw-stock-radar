"""產業名單內優先挑接近 52 週高點的股票（2026-12-08 事前登記：docs/prereg_hi52_1208.md）。執行：SECTOR_CACHE=1 python -m app.hi52_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import buffer_study as B
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "hi52.json"
CUR = {"stable": True, "balanced": False}   # 是否套用換股緩衝


def hi_table(log=print) -> pd.DataFrame:
    with db.connect("stocks.db") as con:
        px = db.read(con, "SELECT stock_id, date, close FROM prices WHERE close > 0")
    c = px.pivot(index="date", columns="stock_id", values="close").sort_index()
    mx = c.rolling(250, min_periods=200).max()
    log(f"prices {c.shape}")
    return c / mx


def surprise_at(H: pd.DataFrame, sig: str) -> pd.Series:
    d = H.index[H.index <= sig]
    return H.loc[d[-1]].dropna() if len(d) else pd.Series(dtype=float)


def portfolio(f, mode, prev, surp, use_surp):
    cap = pd.to_numeric(f["cap"], errors="coerce")
    big = cap.dropna().sort_values(ascending=False).index[:S.BIG]
    wi = cap[big].groupby(f.loc[big, "industry"]).sum()
    wi = wi / wi.sum()
    k = (wi * S.N).round().astype(int)
    k = k[k > 0]
    wi = wi[k.index] / wi[k.index].sum()
    rk = pd.to_numeric(f[f"rk_{mode}"], errors="coerce")
    ok = rk.notna() & (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
    ok &= f.index.isin(cap.dropna().sort_values(ascending=False).index[:S.LARGE])
    out = {}
    for ind, n in k.items():
        idx = rk[ok & (f["industry"] == ind)].index
        if use_surp and len(idx):
            a = (-rk[idx]).rank(pct=True)
            b = surp.reindex(idx).rank(pct=True).fillna(0.5)
            cand = list(((a + b) / 2).sort_values(ascending=False, kind="stable").index)
        else:
            cand = list(rk[idx].sort_values().index)
        keep = [s for s in cand[: B.BUF * n] if s in prev][:n]
        c = keep + [s for s in cand if s not in keep][: n - len(keep)]
        for s in c:
            out[s] = wi[ind] / len(c)
    t = sum(out.values())
    return {s: x / t for s, x in out.items()} if t else {}


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    H = hi_table(log)
    SU = [surprise_at(H, p["signal"]) for p in P]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    res = {}
    for m, buf in CUR.items():
        out = {}
        for key, use in (("current", False), ("HH", True)):
            W, prev = [], set()
            for p, su in zip(P, SU):
                w = portfolio(p["f"], m, prev if buf else set(), su, use)
                W.append(w)
                prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
            out[key] = (W, S.net(P, W))
        rb = out["current"][1]
        res[m] = {}
        for key, (W, r) in out.items():
            res[m][key] = {**NS.stats(Q, r, None if key == "current" else rb), "mdd": S.mdd(r), "turnover": B.turnover(W),
                           "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                           "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_hi52_1208.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "results": res,
            "passed": [f"HH_{m}" for m in CUR if res[m]["HH"]["passed"]], "improves": [f"HH_{m}" for m in CUR if res[m]["HH"]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k, x in v.items():
            print(m, k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
                  "mdd", x["mdd"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["passed"], r["improves"])
