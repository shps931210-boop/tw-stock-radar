"""積極型營收驚喜那一半改用 S13（2026-12-17 事前登記：docs/prereg_aggs13_1217.md）。執行：SECTOR_CACHE=1 python -m app.aggs13_study"""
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
from .aggsurp_study import blend
from .r2s3_study import surge3
from .secsurp_study import surprise_at

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggs13.json"


def eq(xs):
    return {s: 1 / len(xs) for s in xs} if xs else {}


def lists(D, S1, S3, ym, i):
    dates = D["dates"]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    U = A.universe(D, i)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    s1 = S1.loc[ym].reindex(U).dropna() if ym in S1.index else pd.Series(dtype=float)
    s3 = S3.loc[ym].reindex(U).dropna() if ym in S3.index else pd.Series(dtype=float)
    g1 = pd.DataFrame({"s": s1, "r": react.reindex(s1.index)}).dropna()
    both = pd.DataFrame({"a": s1, "b": s3}).dropna()
    both = both[(both["a"] > 0) & (both["b"] > 0)]
    g13 = pd.DataFrame({"s": (both["a"].rank(pct=True) + both["b"].rank(pct=True)) / 2, "r": react.reindex(both.index)}).dropna()
    return list(A._combo(g1).index[:A.N]), list(A._combo(g13).index[:A.N])


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    ai = [eq(blend(p["f"], surprise_at(S1, p["signal"]), 30)) for p in P]
    r2, s13 = [], []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        a, b = lists(D, S1, S3, ok[-1], i) if ok else ([], [])
        r2.append(eq(a)); s13.append(eq(b))
    log(f"S13 平均 {np.mean([len(x) for x in s13]):.1f} 檔；和 R2 平均重疊 {np.mean([len(set(a) & set(b)) for a, b in zip(r2, s13)]):.2f} 檔")

    def comb(parts):
        out = {}
        live = [(w, x) for w, x in parts if x]
        tw = sum(w for w, _ in live)
        for w, x in live:
            for s, v in x.items():
                out[s] = out.get(s, 0) + w / tw * v
        return out
    W = {"base": [comb([(0.5, a), (0.5, b)]) for a, b in zip(ai, r2)],
         "AS13": [comb([(0.5, a), (0.5, c)]) for a, c in zip(ai, s13)],
         "AR3": [comb([(0.5, a), (0.25, b), (0.25, c)]) for a, b, c in zip(ai, r2, s13)]}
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
    return {"schema_version": 1, "prereg": "docs/prereg_aggs13_1217.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("AS13", "AR3") if res[k]["passed"]], "improves": [k for k in ("AS13", "AR3") if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
