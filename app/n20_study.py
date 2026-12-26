"""產業名單持股數 10 → 20（2026-12-06 事前登記：docs/prereg_n20_1206.md）。

執行：SECTOR_CACHE=1 python -m app.n20_study
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import buffer_study as B
from . import config
from . import norm_study as NS
from . import sector_study as S

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "n20.json"
CUR = {"stable": "BUF", "balanced": "SB"}   # 現在的正式做法


def series(P, m, n, buf):
    old = S.N
    S.N = n
    try:
        W, prev = [], set()
        for p in P:
            w = B.portfolio(p["f"], m, prev if buf else set())
            W.append(w)
            prev = {s for s in w if pd.notna(p["f"]["ret"].get(s))}
    finally:
        S.N = old
    return W


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    res = {}
    for m, cur in CUR.items():
        buf = cur == "BUF"
        W0, W1 = series(P, m, 10, buf), series(P, m, 20, buf)
        r0, r1 = S.net(P, W0), S.net(P, W1)
        res[m] = {"current": cur}
        for k, r, W, base in (("current", r0, W0, None), ("N20", r1, W1, r0)):
            res[m][k] = {**NS.stats(Q, r, base), "mdd": S.mdd(r), "turnover": B.turnover(W), "avg_names": round(float(np.mean([len(w) for w in W])), 1),
                         "tsmc_weight": round(float(np.mean([w.get("2330", 0.0) for w in W])) * 100, 1),
                         "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                         "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
        res[m]["last"] = {s: round(x * 100, 1) for s, x in W1[-1].items()}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_n20_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [f"N20_{m}" for m in CUR if res[m]["N20"]["passed"]], "improves": [f"N20_{m}" for m in CUR if res[m]["N20"]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for m, v in r["results"].items():
        for k in ("current", "N20"):
            x = v[k]
            print(m, k, "dev", x["dev"]["avg_excess"], "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
                  "mdd", x["mdd"], "turn", x["turnover"], "n", x["avg_names"], "tsmc", x["tsmc_weight"], "ho_tot", x["holdout_total"], "tot", x["full_total"],
                  x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], "passed", r["passed"], "improves", r["improves"])
