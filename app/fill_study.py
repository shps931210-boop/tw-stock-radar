"""快速填息當作進場訊號（2026-12-08 事前登記：docs/prereg_fill_1208.md）。執行：python -m app.fill_study"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db

T_NEED = 2.3
HOLD = 20
RULES = {"F1": 1, "F5": 5}
OUT = config.ROOT / "history" / "backtest" / "fill.json"


def run(dbname: str = "stocks.db") -> dict:
    D = A.load(dbname)
    with db.connect(dbname) as con:
        ex = db.read(con, "SELECT stock_id, date, prev_close, ref_price FROM exrights WHERE date >= '2019-01-01'")
    dates = D["dates"]
    pos = {d: k for k, d in enumerate(dates)}
    CR, O, bo = D["CR"], D["O"], D["bo"]
    ev = {k: [] for k in RULES}
    for r in ex.itertuples():
        if r.stock_id not in CR.columns or r.date not in pos or not r.prev_close or not r.ref_price:
            continue
        if r.ref_price / r.prev_close - 1 > -0.01:
            continue
        i0 = pos[r.date]
        c = CR[r.stock_id].iloc[i0:i0 + 5].to_numpy(float)
        hit = np.flatnonzero(np.isfinite(c) & (c >= r.prev_close))
        if not len(hit):
            continue
        j = i0 + int(hit[0])
        i_in, i_out = j + 1, j + 1 + HOLD
        if i_out >= len(dates):
            continue
        if not (CR[r.stock_id].iloc[j] >= A.MIN_PRICE and D["V20"][r.stock_id].iloc[j] >= A.MIN_VALUE):
            continue
        o_in, o_out = O[r.stock_id].iloc[i_in], O[r.stock_id].iloc[i_out]
        b = bo.iloc[i_out] / bo.iloc[i_in] - 1
        if not (np.isfinite(o_in) and o_in > 0 and np.isfinite(o_out) and np.isfinite(b)):
            continue
        ret = o_out / o_in - 1 - A.COST
        for k, n in RULES.items():
            if hit[0] < n:
                ev[k].append({"entry": dates[i_in], "ret": ret, "ex": ret - b, "big": ret <= -0.10})
    res = {}
    for k, E in ev.items():
        df = pd.DataFrame(E)
        df["m"] = df["entry"].str[:7]
        g = df.groupby("m").agg(ex=("ex", "mean"), n=("ex", "size")).reset_index()
        dev = (g["m"] < A.HOLDOUT_FROM[:7]).to_numpy()
        x = g["ex"].to_numpy(float)
        d, h, t = x[dev], int(dev.sum()) // 2, A._t(x[dev])
        v = {"events": len(df), "events_dev": int((df["m"] < A.HOLDOUT_FROM[:7]).sum()), "months": len(g),
             "dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(x[~dev].mean() * 100),
             "per_event_dev": A._r(df[df["m"] < A.HOLDOUT_FROM[:7]]["ex"].mean() * 100),
             "big_loss_pct": A._r(df["big"].mean() * 100, 1), "worst_month": A._r(x.min() * 100)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and x[~dev].mean() > 0)
        res[k] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_fill_1208.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    for k, v in run()["results"].items():
        print(k, v)
