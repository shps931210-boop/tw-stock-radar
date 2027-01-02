"""獲利公司現金減資後（事前登記：docs/prereg_capred_0102.md）。執行：SECTOR_CACHE=1 python -m app.capred_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "capred.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital, eps FROM financials")
    fin["stock_id"] = fin["stock_id"].astype(str)
    fin["avail"] = fin["period"].map(pb.fin_available)
    SC = {(a, b): c for a, b, c in zip(fin["stock_id"], fin["period"], fin["share_capital"])}
    W, cnt = [], []
    for p in P:
        f, sig = p["f"], p["signal"]
        g = fin[fin["avail"] <= sig].sort_values("period")
        ok = (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
        cand = {}
        for sid, h in g.groupby("stock_id"):
            if not bool(ok.get(sid, False)):
                continue
            last = h.iloc[-1]
            y, q = last["period"].split("-Q")
            old = SC.get((sid, f"{int(y) - 1}-Q{q}"))
            if not old or pd.isna(old) or not last["share_capital"] or pd.isna(last["share_capital"]):
                continue
            ch = last["share_capital"] / old - 1
            e4 = h["eps"].tail(4)
            if ch <= -0.10 and e4.notna().sum() == 4 and e4.sum() > 0:
                cand[sid] = ch
        names = sorted(cand, key=cand.get)[:10]
        W.append({s: 1 / len(names) for s in names} if names else {})
        cnt.append(len(names))
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    r = S.net(P, W)
    a, b = np.array(r), np.array([p["bench"] for p in P])
    held = [(x - y) * 100 for x, y, c in zip(a, b, cnt) if c]
    res = {**NS.stats(Q, r, None), "mdd": S.mdd(r), "worst": round(float(a.min()) * 100, 1), "avg_names": round(float(np.mean(cnt)), 2),
           "empty_periods": int(sum(c == 0 for c in cnt)),
           "dev_total": round(float(np.prod(1 + a[dev]) - 1) * 100, 1), "holdout_total": round(float(np.prod(1 + a[~dev]) - 1) * 100, 1),
           "avg_excess_when_held": round(float(np.mean(held)), 2) if held else None}
    return {"schema_version": 1, "prereg": "docs/prereg_capred_0102.md", "data": "db-backup 2026-12-25 (prices to 2026-12-24)",
            "generated_at": config.now().isoformat(timespec="seconds"), "periods": len(P), "t_need": T_NEED,
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1), "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_mdd": S.mdd(list(b)), "results": {"CR": res}, "passed": ["CR"] if res.get("passed") else [],
            "recent": [{"signal": p["signal"], "names": list(w)} for p, w in zip(P[-4:], W[-4:])]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    x = r["results"]["CR"]
    print({k: x.get(k) for k in ("dev", "holdout", "halves", "passed", "mdd", "worst", "avg_names", "empty_periods", "dev_total", "holdout_total", "avg_excess_when_held")})
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_mdd"], r["recent"])
