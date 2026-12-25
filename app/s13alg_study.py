"""S13 名單的算法與挑法（2026-12-25 事前登記：docs/prereg_s13alg_1225.md）。執行：SECTOR_CACHE=1 python -m app.s13alg_study"""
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
OUT = config.ROOT / "history" / "backtest" / "s13alg.json"


def _std(R: pd.DataFrame, k: int, need: int) -> pd.DataFrame:
    ur = R - R.shift(12)
    hist = pd.concat([ur.shift(j) for j in range(1, k + 1)], keys=range(k))
    cnt = hist.groupby(level=1).count()
    mu, sd = hist.groupby(level=1).mean(), hist.groupby(level=1).std(ddof=1)
    return ((ur - mu) / sd).where((cnt >= need) & (sd > 0))


def tables24(rev: pd.DataFrame):
    R = rev.pivot_table(index="ym", columns="stock_id", values="revenue", aggfunc="last")
    R.index = pd.PeriodIndex(R.index, freq="M")
    R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M")).astype(float)
    return _std(R, 24, 18), _std(R.rolling(3, min_periods=3).sum(), 24, 18)


def ranked(xs):
    n = len(xs)
    if not n:
        return {}
    w = np.arange(n, 0, -1, dtype=float)
    w /= w.sum()
    return dict(zip(xs, w))


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    T1, T3 = tables24(D["rev"])
    dates = list(D["dates"])
    base, s24, sw, ov = [], [], [], []
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        ai = eq(blend(p["f"], surprise_at(S1, p["signal"]), 30))
        a = lists(D, S1, S3, ok[-1], i)[1] if ok else []
        b = lists(D, T1, T3, ok[-1], i)[1] if ok else []
        ov.append(len(set(a) & set(b)))
        base.append(comb([(0.5, ai), (0.5, eq(a))]))
        s24.append(comb([(0.5, ai), (0.5, eq(b))]))
        sw.append(comb([(0.5, ai), (0.5, ranked(a))]))
    log(f"S13(24) 和 S13 平均重疊 {np.mean(ov):.2f} 檔")
    W = {"base": base, "S24": s24, "SW": sw}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "dev_total": round(float(np.prod(1 + np.array(r)[dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_s13alg_1225.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "avg_overlap_s24": round(float(np.mean(ov)), 2), "t_need": T_NEED,
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("S24", "SW") if res[k].get("passed")], "improves": [k for k in ("S24", "SW") if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("improves"))
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
