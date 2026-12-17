"""積極型併入月底版 R2（2026-12-15 事前登記：docs/prereg_aggr2_1215.md）。執行：SECTOR_CACHE=1 python -m app.aggr2_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .aggsurp_study import blend
from .secsurp_study import surprise_at

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggr2.json"


def eq(xs):
    return {s: 1 / len(xs) for s in xs} if xs else {}


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    Sg = A.surge_table(D["rev"])
    dates = list(D["dates"])
    SU = [surprise_at(Sg, p["signal"]) for p in P]
    base = [eq(blend(p["f"], su, 30)) for p, su in zip(P, SU)]
    r2 = []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in Sg.index if pb.rev_available(str(m)) <= p["signal"]]
        r2.append(eq(A.monthly_picks(D, Sg, ok[-1], i)["R2"]) if ok else {})
    log(f"R2 名單平均 {np.mean([len(x) for x in r2]):.1f} 檔；和積極型平均重疊 {np.mean([len(set(a) & set(b)) for a, b in zip(base, r2)]):.2f} 檔")
    mix = [{s: 0.5 * a.get(s, 0) + 0.5 * b.get(s, 0) for s in set(a) | set(b)} if b else a for a, b in zip(base, r2)]
    out = {"base": base, "AR50": mix, "AR100": [b or a for a, b in zip(base, r2)]}
    NS.T_NEED = S.NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, W) for k, W in out.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggr2_1215.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("AR50", "AR100") if res[k]["passed"]], "improves": [k for k in ("AR50", "AR100") if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
