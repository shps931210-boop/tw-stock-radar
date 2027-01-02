"""積極型加入季報獲利驚喜名單 Q1（2026-12-23 事前登記：docs/prereg_aggq1_1223.md）。執行：SECTOR_CACHE=1 python -m app.aggq1_study"""
from __future__ import annotations

import json

import numpy as np

from . import announce_study as A
from . import buffer_study as B
from . import config
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .aggs13_study import lists
from .aggsurp_study import blend
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .turn_study import comb, eq

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggq1.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    SUE = A.sue_table(D["fin"])
    dates = list(D["dates"])
    base, aq, q1s = [], [], []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13 = eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {}
        ai = eq(blend(p["f"], surprise_at(S1, p["signal"]), 30))
        pq = [q for q in SUE.index if pb.fin_available(str(q)) <= p["signal"]]
        q1 = eq(A.quarterly_picks(D, SUE, pq[-1], i)["Q1"]) if pq else {}
        q1s.append(q1)
        base.append(comb([(0.5, ai), (0.5, s13)]))
        aq.append(comb([(1 / 3, ai), (1 / 3, s13), (1 / 3, q1)]))
    log(f"Q1 平均 {np.mean([len(x) for x in q1s]):.1f} 檔")
    W = {"base": base, "AQ3": aq, "Q1_alone": q1s}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, R["base"] if k == "AQ3" else None), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggq1_1223.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": ["AQ3"] if res["AQ3"].get("passed") else [], "improves": ["AQ3"] if res["AQ3"].get("improves") else []}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
