"""產業營收驚喜名單（2026-12-25 事前登記：docs/prereg_aggind2_1225.md）。執行：SECTOR_CACHE=1 python -m app.aggind2_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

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
OUT = config.ROOT / "history" / "backtest" / "aggind2.json"


def in_list(s1: pd.Series, ind: pd.Series, U) -> list:
    x = pd.DataFrame({"s": s1.reindex(U), "ind": ind.reindex(U)}).dropna()
    g = x.groupby("ind")["s"]
    med = g.median()[g.count() >= 5].sort_values(ascending=False, kind="stable")
    top = set(med.index[:3])
    c = x[x["ind"].isin(top) & (x["s"] > 0)].sort_values("s", ascending=False, kind="stable")
    out, cnt = [], {}
    for sid, r in c.iterrows():
        if cnt.get(r["ind"], 0) >= 4:
            continue
        out.append(sid)
        cnt[r["ind"]] = cnt.get(r["ind"], 0) + 1
        if len(out) == A.N:
            break
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    ai = [eq(blend(p["f"], surprise_at(S1, p["signal"]), 30)) for p in P]
    s13, ce = [], []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        s13.append(eq(lists(D, S1, S3, ok[-1], i)[1]) if ok else {})
        U = [u for u in A.universe(D, i) if u in p["f"].index]
        ce.append(eq(in_list(S1.loc[ok[-1]], p["f"]["industry"], U)) if ok else {})
    log(f"IN 平均 {np.mean([len(x) for x in ce]):.1f} 檔，空的期數 {sum(1 for x in ce if not x)}；和 S13 平均重疊 {np.mean([len(set(a) & set(b)) for a, b in zip(ce, s13)]):.2f}")
    W = {"base": [comb([(0.5, a), (0.5, b)]) for a, b in zip(ai, s13)],
         "IN": ce,
         "AIN": [comb([(0.5, a), (0.25, b), (0.25, c)]) for a, b, c in zip(ai, s13, ce)]}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, R["base"] if k == "AIN" else None), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggind2_1225.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("IN",) if (res[k]["dev"].get("t_excess") or 0) >= T_NEED and min(res[k]["halves"]) > 0
                       and res[k]["holdout"]["avg_excess"] > 0], "improves": [k for k in ("AIN",) if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
