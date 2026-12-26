"""R2 名單檔數 5 與 20（2026-12-06 事前登記：docs/prereg_r2n_1206.md）。執行：python -m app.r2n_study"""
from __future__ import annotations

import json

import numpy as np

from . import announce_study as A
from . import config
from . import pit_backtest as pb
from .r2ind_study import ranked

T_NEED = 2.3
SIZES = {"N5": 5, "N20": 20}
OUT = config.ROOT / "history" / "backtest" / "r2n.json"


def run(dbname: str = "stocks.db") -> dict:
    D = A.load(dbname)
    S = A.surge_table(D["rev"])
    dates = D["dates"]
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    rows = []
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        order = ranked(D, S, ym, i)
        H = {"R2": A.hold(D, order[:A.N], i + 1, nxt + 1), **{key: A.hold(D, order[:n], i + 1, nxt + 1) for key, n in SIZES.items()}}
        if any(h.get("excess") is None for h in H.values()):
            continue
        rows.append({"signal": dates[i], **{key: H[key]["excess"] for key in H}, **{f"{key}_big": H[key]["big_loss"] for key in H}})
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    h = int(dev.sum()) // 2
    res = {}
    for key in ("R2",) + tuple(SIZES):
        ex = np.array([r[key] for r in rows], float)
        d, t = ex[dev], A._t(ex[dev])
        v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100), "worst_month": A._r(ex.min() * 100),
             "big_loss_pct": A._r(np.mean([r[f"{key}_big"] for r in rows]) * 100, 1),
             "holdout_total": A._r((np.prod(1 + ex[~dev]) - 1) * 100, 1)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
        if key != "R2":
            df = ex - np.array([r["R2"] for r in rows])
            td = A._t(df[dev])
            v["vs_r2"] = {"dev": A._r(df[dev].mean() * 100), "t": A._r(td), "halves": [A._r(df[dev][:h].mean() * 100), A._r(df[dev][h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
            v["better"] = bool(td is not None and td >= T_NEED and df[dev][:h].mean() > 0 and df[dev][h:].mean() > 0 and df[~dev].mean() > 0)
        res[key] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_r2n_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "months_n": len(rows), "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    for k, v in run()["results"].items():
        print(k, v)
