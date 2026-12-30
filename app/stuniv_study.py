"""穩健型候選範圍縮小到市值前 50／100 大（事前登記：docs/prereg_stuniv_1231.md）。
執行：SECTOR_CACHE=1 python -m app.stuniv_study 150|100|50（各存權重），再 python -m app.stuniv_study report"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

from . import config
from . import norm_study as NS
from . import sector_study as S
from . import buffer_study as B
from .turn_study import comb

OUT = config.ROOT / "history" / "backtest" / "stuniv.json"
TMP = "/tmp/work/stuniv_{}.pkl"
T_NEED = 2.6


def weights(large: int, log=print):
    import app.recheck_1229 as RC
    S.LARGE = large
    store = []
    orig = RC.S.net

    def spy(P_, W_):
        store.append(W_)
        return orig(P_, W_)
    RC.S.net = spy
    try:
        RC.run(log)
    finally:
        RC.S.net = orig
    # recheck 的 W 依 names 順序：S6 第 7 個、B1 第 9 個
    pickle.dump({"S6": store[6], "B1": store[8]}, open(TMP.format(large), "wb"))


def report(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    L = {k: pickle.load(open(TMP.format(k), "rb")) for k in (150, 100, 50)}
    B1 = L[150]["B1"]
    W = {"base_stable": L[150]["S6"], "U100": L[100]["S6"], "U50": L[50]["S6"],
         "base_balanced": [comb([(0.5, a), (0.5, b)]) for a, b in zip(L[150]["S6"], B1)],
         "BU100": [comb([(0.5, a), (0.5, b)]) for a, b in zip(L[100]["S6"], B1)],
         "BU50": [comb([(0.5, a), (0.5, b)]) for a, b in zip(L[50]["S6"], B1)]}
    assert all(len(w) == len(P) for w in W.values())
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    base = {"U100": "base_stable", "U50": "base_stable", "BU100": "base_balanced", "BU50": "base_balanced"}
    res = {}
    for k, rr in R.items():
        st = NS.stats(Q, rr, R[base[k]] if k in base else None)
        a = np.array(rr)
        res[k] = {**st, "mdd": S.mdd(rr), "worst": round(float(a.min()) * 100, 1), "turnover": B.turnover(W[k]),
                  "tsmc_w_holdout": round(float(np.mean([w.get("2330", 0) for w, d in zip(W[k], dev) if not d])) * 100, 1),
                  "dev_total": round(float(np.prod(1 + a[dev]) - 1) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + a[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + a) - 1) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_stuniv_1231.md", "data": "db-backup 2026-12-25 (prices to 2026-12-24)",
            "generated_at": config.now().isoformat(timespec="seconds"), "periods": len(P), "t_need": T_NEED,
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1), "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in base if res[k].get("passed")], "improves": [k for k in base if res[k].get("improves")],
            "last": {k: {s: round(x * 100, 1) for s, x in W[k][-1].items()} for k in ("base_stable", "U100", "U50")}}


if __name__ == "__main__":
    if sys.argv[1] == "report":
        r = report()
        OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
        for k, x in r["results"].items():
            print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "vs", x.get("vs_base"),
                  "mdd", x["mdd"], "tsmc", x["tsmc_w_holdout"], "dev_tot", x["dev_total"], "ho_tot", x["holdout_total"], "to", x["turnover"], x.get("improves"))
        print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_mdd"], r["passed"], r["improves"])
        print(r["last"])
    else:
        weights(int(sys.argv[1]))
