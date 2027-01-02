"""S13 半續抱緩衝（2026-12-25 事前登記：docs/prereg_s13buf_1225.md）。執行：SECTOR_CACHE=1 python -m app.s13buf_study"""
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
from .aggbuf_study import buffered
from .r2s3_study import surge3
from .secsurp_study import surprise_at
from .turn_study import comb, eq

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "s13buf.json"


def s13_rank(D, S1, S3, ym, i):
    """回傳 (完整 S13 排序, S1&S3 都 > 0 的股票依百分位平均排序)。與 aggs13_study.lists 的 S13 同一套。"""
    dates = D["dates"]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    U = A.universe(D, i)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    s1 = S1.loc[ym].reindex(U).dropna() if ym in S1.index else pd.Series(dtype=float)
    s3 = S3.loc[ym].reindex(U).dropna() if ym in S3.index else pd.Series(dtype=float)
    both = pd.DataFrame({"a": s1, "b": s3}).dropna()
    both = both[(both["a"] > 0) & (both["b"] > 0)]
    sc = (both["a"].rank(pct=True) + both["b"].rank(pct=True)) / 2
    g13 = pd.DataFrame({"s": sc, "r": react.reindex(both.index)}).dropna()
    return list(A._combo(g13).index), list(sc.sort_values(ascending=False, kind="stable").index)


def keep_fill(order, held, n=10):
    out = [s for s in held][:n]
    for s in order:
        if len(out) >= n:
            break
        if s not in out:
            out.append(s)
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    W = {"base": [], "SK20": [], "SKC": []}
    SL = {k: [] for k in W}
    prev_ai, prev = [], {"SK20": [], "SKC": []}
    for p in P:
        i = max(k for k, d in enumerate(dates) if d <= p["signal"])
        ok = [m for m in S1.index if pb.rev_available(str(m)) <= p["signal"]]
        x = buffered(p["f"], surprise_at(S1, p["signal"]), prev_ai, 90)
        prev_ai = [s for s in x if pd.notna(p["f"]["ret"].get(s))]
        order, cond = s13_rank(D, S1, S3, ok[-1], i) if ok else ([], [])
        lists = {"base": order[:A.N]}
        pos = {s: j for j, s in enumerate(order)}
        lists["SK20"] = keep_fill(order, sorted([s for s in prev["SK20"] if pos.get(s, 10 ** 9) < 20], key=lambda s: pos[s]))
        cp = {s: j for j, s in enumerate(cond)}
        lists["SKC"] = keep_fill(order, sorted([s for s in prev["SKC"] if s in cp], key=lambda s: cp[s]))
        for k, l in lists.items():
            W[k].append(comb([(0.5, eq(x)), (0.5, eq(l))])); SL[k].append(eq(l))
            if k in prev:
                prev[k] = [s for s in l if pd.notna(p["f"]["ret"].get(s))]
    log("S13 半換手：" + "、".join(f"{k} {B.turnover(v)}" for k, v in SL.items()))
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "turnover": B.turnover(W[k]), "s13_turnover": B.turnover(SL[k]),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "dev_total": round(float(np.prod(1 + np.array(r)[dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_s13buf_1225.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED,
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in ("SK20", "SKC") if res[k].get("passed")], "improves": [k for k in ("SK20", "SKC") if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "turn", x["turnover"], x["s13_turnover"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], "tot", x["full_total"], x.get("improves"))
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
