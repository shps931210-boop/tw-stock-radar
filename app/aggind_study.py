"""積極型同產業檔數上限（2026-12-06 事前登記：docs/prereg_aggind_1206.md）。執行：SECTOR_CACHE=1 python -m app.aggind_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from . import norm_study as NS
from . import sector_study as S

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "aggind.json"
CAPS = {"C3": 3, "C2": 2}


def pick(f, cap=None, n=10):
    rk = pd.to_numeric(f["rk_aggressive"], errors="coerce").dropna().sort_values().index
    out, cnt = [], {}
    for s in rk:
        ind = f.loc[s, "industry"]
        if cap is not None and cnt.get(ind, 0) >= cap:
            continue
        out.append(s)
        cnt[ind] = cnt.get(ind, 0) + 1
        if len(out) == n:
            break
    return out


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    L = {"base": [pick(p["f"]) for p in P], **{k: [pick(p["f"], c) for p in P] for k, c in CAPS.items()}}
    R = {k: NS.net(Q, v) for k, v in L.items()}
    res = {}
    for k, r in R.items():
        res[k] = {**NS.stats(Q, r, None if k == "base" else R["base"]), "mdd": S.mdd(r), "worst": round(float(min(r)) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "full_total": round(float(np.prod(1 + np.array(r)) - 1) * 100, 1),
                  "changed": round(float(np.mean([len(set(a) - set(b)) for a, b in zip(L[k], L["base"])])), 2)}
    b = np.array([p["bench"] for p in P])
    return {"schema_version": 1, "prereg": "docs/prereg_aggind_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
            "periods": len(P), "t_need": T_NEED, "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_full_total": round(float(np.prod(1 + b) - 1) * 100, 1), "bench_mdd": S.mdd(list(b)), "results": res,
            "passed": [k for k in CAPS if res[k]["passed"]], "improves": [k for k in CAPS if res[k]["improves"]]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    for k, x in r["results"].items():
        print(k, "dev", x["dev"]["avg_excess"], "t", x["dev"].get("t_excess"), "ho", x["holdout"]["avg_excess"], "halves", x["halves"], "vs", x.get("vs_base"),
              "mdd", x["mdd"], "worst", x["worst"], "ho_tot", x["holdout_total"], "tot", x["full_total"], "chg", x["changed"], x.get("passed"), x.get("improves"))
    print("bench", r["bench_holdout_total"], r["bench_full_total"], r["bench_mdd"], r["passed"], r["improves"])
