"""穩健型台積電改用 0050 比重（2026-12-30 事前登記：docs/prereg_sttsmc_1230.md）。執行：SECTOR_CACHE=1 python -m app.sttsmc_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from . import norm_study as NS
from . import sector_study as S
from . import buffer_study as B
from .recheck_1229 import run as recheck_run  # noqa: F401  (定義參照)
from .turn_study import comb

OUT = config.ROOT / "history" / "backtest" / "sttsmc.json"
T_NEED = 2.3


def tsmc(w: dict, f: pd.DataFrame) -> dict:
    cap = pd.to_numeric(f["cap"], errors="coerce").dropna()
    if "2330" not in cap.index or pd.isna(f["ret"].get("2330")):
        return w
    top = cap.sort_values(ascending=False).index[:50]
    wt = float(cap["2330"] / cap[top].sum()) if "2330" in top else 0.0
    t = max(wt, w.get("2330", 0.0))
    rest = {s: x for s, x in w.items() if s != "2330"}
    rt = sum(rest.values())
    out = {s: x / rt * (1 - t) for s, x in rest.items()} if rt else {}
    out["2330"] = t
    return out


def run(log=print) -> dict:
    import app.recheck_1229 as RC
    # 重用重驗程式的現行穩健（S6）與舊均衡（B1），確保定義一致
    captured = {}
    orig = RC.S.net

    def grab(P, W):
        return orig(P, W)
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    store = {}

    def net_spy(P_, W_):
        store[id(W_)] = W_
        return orig(P_, W_)
    RC.S.net = net_spy
    try:
        r = RC.run(log)
    finally:
        RC.S.net = orig
    del captured, grab, r
    lists = list(store.values())
    # recheck 的 W 依 names 順序傳入 net：S6 是第 7 個、B1 是第 9 個
    S6, B1 = lists[6], lists[8]
    TS = [tsmc(w, p["f"]) for w, p in zip(S6, P)]
    W = {"base_stable": S6, "TS": TS, "base_balanced": [comb([(0.5, a), (0.5, b)]) for a, b in zip(S6, B1)],
         "BTS": [comb([(0.5, a), (0.5, b)]) for a, b in zip(TS, B1)]}
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    base = {"TS": "base_stable", "BTS": "base_balanced"}
    res = {}
    for k, rr in R.items():
        st = NS.stats(Q, rr, R[base[k]] if k in base else None)
        res[k] = {**st, "mdd": S.mdd(rr), "worst": round(float(min(rr)) * 100, 1), "turnover": B.turnover(W[k]),
                  "tsmc_w_holdout": round(float(np.mean([w.get("2330", 0) for w, d in zip(W[k], dev) if not d])) * 100, 1),
                  "dev_total": round(float(np.prod(1 + np.array(rr)[dev]) - 1) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + np.array(rr)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(rr)) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_sttsmc_1230.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1),
            "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in base if res[k].get("passed")], "improves": [k for k in base if res[k].get("improves")]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "tsmc", x["tsmc_w_holdout"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], x.get("improves"))
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_mdd"], r["passed"], r["improves"])
