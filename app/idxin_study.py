"""市值快速擠進前 50 大（事前登記：docs/prereg_idxin_0102.md）。執行：SECTOR_CACHE=1 python -m app.idxin_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from . import norm_study as NS
from . import sector_study as S

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "idxin.json"


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    ranks = [pd.to_numeric(p["f"]["cap"], errors="coerce").dropna().rank(ascending=False, method="first") for p in P]
    W, cnt = [], []
    for i, p in enumerate(P):
        if i < 3:
            W.append({}); cnt.append(0); continue
        f, now, old = p["f"], ranks[i], ranks[i - 3]
        ok = (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
        names = [s for s in now[now <= 50].index if s in old.index and old[s] > 60 and bool(ok.get(s, False))]
        W.append({s: 1 / len(names) for s in names} if names else {})
        cnt.append(len(names))
    S.NS.T_NEED = NS.T_NEED = T_NEED
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    r = S.net(P, W)
    a, b = np.array(r), np.array([p["bench"] for p in P])
    st = NS.stats(Q, r, None)
    res = {**st, "mdd": S.mdd(r), "worst": round(float(a.min()) * 100, 1), "avg_names": round(float(np.mean(cnt)), 2),
           "empty_periods": int(sum(c == 0 for c in cnt)),
           "dev_total": round(float(np.prod(1 + a[dev]) - 1) * 100, 1), "holdout_total": round(float(np.prod(1 + a[~dev]) - 1) * 100, 1),
           "avg_excess_when_held": round(float(np.mean([(x - y) * 100 for x, y, c in zip(a, b, cnt) if c])), 2)}
    return {"schema_version": 1, "prereg": "docs/prereg_idxin_0102.md", "data": "db-backup 2026-12-25 (prices to 2026-12-24)",
            "generated_at": config.now().isoformat(timespec="seconds"), "periods": len(P), "t_need": T_NEED,
            "bench_dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1), "bench_holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1),
            "bench_mdd": S.mdd(list(b)), "results": {"IX": res}, "passed": ["IX"] if res.get("passed") else [],
            "recent": [{"signal": p["signal"], "names": list(w)} for p, w in zip(P[-6:], W[-6:])]}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    x = r["results"]["IX"]
    print({k: x.get(k) for k in ("dev", "holdout", "halves", "passed", "mdd", "worst", "avg_names", "empty_periods", "dev_total", "holdout_total", "avg_excess_when_held")})
    print("bench", r["bench_dev_total"], r["bench_holdout_total"], r["bench_mdd"], r["recent"])
