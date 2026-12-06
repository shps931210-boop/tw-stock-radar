"""月營收強勢股的第二個月（2026-12-06 事前登記：docs/prereg_r2hold_1206.md）。執行：python -m app.r2hold_study"""
from __future__ import annotations

import json
import time

import numpy as np

from . import announce_study as A
from . import config

T_NEED = 2.3
OUT = config.ROOT / "history" / "backtest" / "r2hold.json"


def stats(ex, dev):
    d, h = ex[dev], int(dev.sum()) // 2
    t = A._t(d)
    v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
         "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100),
         "holdout_beat": A._r((ex[~dev] > 0).mean() * 100, 1), "worst_month": A._r(ex.min() * 100)}
    v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                       and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
    return v


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    E = A.monthly_events(D)
    pos = {d: k for k, d in enumerate(D["dates"])}
    log(f"{len(E)} 期，{time.time() - t0:.0f} 秒")
    rows = []
    for prev, e in zip(E[:-1], E[1:]):
        r2 = e["R2"]
        l1 = A.hold(D, prev["R2"]["picks"], pos[e["entry"]], pos[e["exit"]]) if prev["R2"].get("picks") else {}
        if r2.get("excess") is None or l1.get("excess") is None:
            continue
        h2 = 0.5 * r2["excess"] + 0.5 * (l1["excess"] + A.COST)
        rows.append({"signal": e["signal"], "R2": r2["excess"], "L1": l1["excess"], "H2": h2, "overlap": len(set(prev["R2"]["picks"]) & set(r2["picks"]))})
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    res = {k: stats(np.array([r[k] for r in rows], float), dev) for k in ("R2", "L1", "H2")}
    df = np.array([r["H2"] - r["R2"] for r in rows])
    h = int(dev.sum()) // 2
    td = A._t(df[dev])
    res["H2"]["vs_r2"] = {"dev": A._r(df[dev].mean() * 100), "t": A._r(td), "halves": [A._r(df[dev][:h].mean() * 100), A._r(df[dev][h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
    res["H2"]["better"] = bool(td is not None and td >= T_NEED and df[dev][:h].mean() > 0 and df[dev][h:].mean() > 0 and df[~dev].mean() > 0)
    out = {"schema_version": 1, "prereg": "docs/prereg_r2hold_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": D["dates"][-1], "t_need": T_NEED, "months_n": len(rows), "avg_overlap": A._r(np.mean([r["overlap"] for r in rows]), 1),
           "results": res, "months": [{k: (round(v * 100, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print("months", r["months_n"], "overlap", r["avg_overlap"])
    print(json.dumps(r["results"], ensure_ascii=False, indent=1))
