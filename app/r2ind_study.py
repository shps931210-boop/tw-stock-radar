"""R2 同產業檔數上限（2026-12-06 事前登記：docs/prereg_r2ind_1206.md）。執行：python -m app.r2ind_study"""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config
from . import pit_backtest as pb

T_NEED = 2.3
CAPS = {"RC2": 2, "RC3": 3}
OUT = config.ROOT / "history" / "backtest" / "r2ind.json"


def ranked(D, S, ym, i) -> list[str]:
    """和 announce_study.monthly_picks 的 R2 相同排序，但回傳整串。"""
    dates = D["dates"]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    U = A.universe(D, i)
    s = S.loc[ym].reindex(U).dropna() if ym in S.index else pd.Series(dtype=float)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1).reindex(s.index) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    return list(A._combo(pd.DataFrame({"s": s, "r": react}).dropna()).index)


def capped(order, ind, cap, n=A.N):
    out, cnt = [], {}
    for s in order:
        k = ind.get(s) or ""
        if k and cnt.get(k, 0) >= cap:
            continue
        out.append(s)
        cnt[k] = cnt.get(k, 0) + 1
        if len(out) == n:
            break
    return out


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    ind = dict(sqlite3.connect(config.DATA_DIR / dbname).execute("SELECT stock_id, industry FROM stocks").fetchall())
    S = A.surge_table(D["rev"])
    dates = D["dates"]
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    log(f"{len(months)} 個月，{time.time() - t0:.0f} 秒")
    rows = []
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        order = ranked(D, S, ym, i)
        L = {"R2": order[:A.N], **{key: capped(order, ind, c) for key, c in CAPS.items()}}
        H = {key: A.hold(D, v, i + 1, nxt + 1) for key, v in L.items()}
        if any(h.get("excess") is None for h in H.values()):
            continue
        maxind = max(pd.Series([ind.get(s) or "" for s in L["R2"]]).value_counts()) if L["R2"] else 0
        rows.append({"signal": dates[i], **{key: H[key]["excess"] for key in H}, **{f"{key}_big": H[key]["big_loss"] for key in H}, "r2_max_same_industry": int(maxind)})
    dev = np.array([r["signal"] < A.HOLDOUT_FROM for r in rows])
    h = int(dev.sum()) // 2
    res = {}
    for key in ("R2",) + tuple(CAPS):
        ex = np.array([r[key] for r in rows], float)
        d, t = ex[dev], A._t(ex[dev])
        v = {"dev": A._r(d.mean() * 100), "t": A._r(t), "halves": [A._r(d[:h].mean() * 100), A._r(d[h:].mean() * 100)],
             "beat_share": A._r((d > 0).mean() * 100, 1), "holdout": A._r(ex[~dev].mean() * 100), "worst_month": A._r(ex.min() * 100),
             "big_loss_pct": A._r(np.mean([r[f"{key}_big"] for r in rows]) * 100, 1)}
        v["passed"] = bool(t is not None and t >= T_NEED and d.mean() > 0 and d[:h].mean() > 0 and d[h:].mean() > 0
                           and (d > 0).mean() > 0.5 and ex[~dev].mean() > 0)
        if key != "R2":
            df = ex - np.array([r["R2"] for r in rows])
            td = A._t(df[dev])
            v["vs_r2"] = {"dev": A._r(df[dev].mean() * 100), "t": A._r(td), "halves": [A._r(df[dev][:h].mean() * 100), A._r(df[dev][h:].mean() * 100)],
                          "holdout": A._r(df[~dev].mean() * 100)}
            v["better"] = bool(td is not None and td >= T_NEED and df[dev][:h].mean() > 0 and df[dev][h:].mean() > 0 and df[~dev].mean() > 0)
        res[key] = v
    out = {"schema_version": 1, "prereg": "docs/prereg_r2ind_1206.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": dates[-1], "t_need": T_NEED, "months_n": len(rows),
           "r2_share_months_over2": A._r(np.mean([r["r2_max_same_industry"] > 2 for r in rows]) * 100, 1), "results": res}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


if __name__ == "__main__":
    r = run()
    print(r["months_n"], "months; R2 >2 same industry in", r["r2_share_months_over2"], "% of months")
    for k, v in r["results"].items():
        print(k, v)
