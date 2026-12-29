"""12/5 以來上線規則逐條重驗（2026-12-29，用更正後的資料；分析，不改規則）。執行：SECTOR_CACHE=1 python -m app.recheck_1229"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db
from . import norm_study as NS
from . import pit_backtest as pb
from . import sector_study as S
from .aggbuf_study import buffered
from .aggind_study import pick
from .aggs13_study import lists
from .aggsurp_study import blend
from .cop_study import cp_at
from .issue_study import growth_at, mask
from .r2s3_study import surge3
from .secsurp_study import portfolio as secp, surprise_at
from .stsue_study import portfolio3
from .turn_study import comb, eq

OUT = config.ROOT / "history" / "backtest" / "recheck_1229.json"


def top10(f, mode):
    rk = pd.to_numeric(f[f"rk_{mode}"], errors="coerce")
    ok = rk.notna() & (pd.to_numeric(f["close"], errors="coerce") >= 10) & (pd.to_numeric(f["val"], errors="coerce") >= 5e7)
    return eq(list(rk[ok].sort_values().index[:10]))


def run(log=print) -> dict:
    P = [p for p in S.collect("stocks.db", log) if p["bench"] is not None and np.isfinite(p["bench"])]
    Q = [{**p, "ret": p["f"]["ret"].to_dict()} for p in P]
    with db.connect("stocks.db") as con:
        fin = db.read(con, "SELECT stock_id, period, share_capital FROM financials WHERE share_capital > 0")
        dv = db.read(con, "SELECT stock_id, year FROM dividends WHERE stock > 0")
        cf = db.read(con, "SELECT stock_id, period, ocf, total_assets FROM financials")
        fe = db.read(con, "SELECT stock_id, period, eps FROM financials")
        lv = db.read(con, "SELECT stock_id, period, total_liabilities, total_assets FROM financials WHERE total_assets > 0")
    for x in (fin, cf, lv):
        x["avail"] = x["period"].map(pb.fin_available)
    sdiv = {(str(a), int(b)) for a, b in zip(dv["stock_id"], dv["year"])}
    SUE = A.sue_table(fe)
    lv["r"] = lv["total_liabilities"] / lv["total_assets"]
    LR = {(str(a), b): r for a, b, r in zip(lv["stock_id"], lv["period"], lv["r"])}

    def lev_up(sig):
        g = lv[lv["avail"] <= sig]
        out = set()
        for sid, per in g.groupby("stock_id")["period"].max().items():
            y, q = per.split("-Q")
            o, n = LR.get((str(sid), f"{int(y) - 1}-Q{q}")), LR.get((str(sid), per))
            if o is not None and n is not None and pd.notna(o) and pd.notna(n) and n - o >= 0.10:
                out.add(str(sid))
        return out
    D = A.load("stocks.db")
    S1, S3 = A.surge_table(D["rev"]), surge3(D["rev"])
    dates = list(D["dates"])
    names = ["S0 舊前10", "S1 產業權重", "S2 +續抱", "S3 +剔除增資", "S4 +現金獲利", "S5 +EPS驚喜", "S6 +負債比(現行)",
             "B0 舊前10", "B1 產業權重", "B2 一半穩健(現行)",
             "A0 舊前10", "A1 同產業≤2", "A2 +營收驚喜排序", "A3 +一半S13", "A4 +續抱(現行)", "EQ 全市場等權"]
    W = {k: [] for k in names}
    prev = {"S2": set(), "S3": set(), "S4": set(), "S5": set(), "S6": set()}
    pai = []
    for p in P:
        f, sig = p["f"], p["signal"]
        ok = [q for q in SUE.index if pb.fin_available(str(q)) <= sig]
        sue = SUE.loc[ok[-1]].dropna() if ok else pd.Series(dtype=float)
        ni = growth_at(fin, sdiv, sig)[0]
        lu = lev_up(sig)
        cp = cp_at(cf, f, sig)
        ret = f["ret"]
        keep = lambda w: {s for s in w if pd.notna(ret.get(s))}
        W["S0 舊前10"].append(top10(f, "stable"))
        W["S1 產業權重"].append(S.portfolio(f, "stable", "SB"))
        w = secp(f, "stable", prev["S2"], None, False); W["S2 +續抱"].append(w); prev["S2"] = keep(w)
        w = secp(mask(f, "stable", ni), "stable", prev["S3"], None, False); W["S3 +剔除增資"].append(w); prev["S3"] = keep(w)
        w = portfolio3(mask(f, "stable", ni), prev["S4"], cp, sue, False); W["S4 +現金獲利"].append(w); prev["S4"] = keep(w)
        w = portfolio3(mask(f, "stable", ni), prev["S5"], cp, sue, True); W["S5 +EPS驚喜"].append(w); prev["S5"] = keep(w)
        w6 = portfolio3(mask(f, "stable", ni | lu), prev["S6"], cp, sue, True); W["S6 +負債比(現行)"].append(w6); prev["S6"] = keep(w6)
        W["B0 舊前10"].append(top10(f, "balanced"))
        b1 = S.portfolio(f, "balanced", "SB"); W["B1 產業權重"].append(b1)
        W["B2 一半穩健(現行)"].append(comb([(0.5, w6), (0.5, b1)]))
        i = max(k for k, d in enumerate(dates) if d <= sig)
        okm = [m for m in S1.index if pb.rev_available(str(m)) <= sig]
        s13 = eq(lists(D, S1, S3, okm[-1], i)[1]) if okm else {}
        su = surprise_at(S1, sig)
        W["A0 舊前10"].append(eq(pick(f)))
        W["A1 同產業≤2"].append(eq(pick(f, 2)))
        a2 = eq(blend(f, su, 30)); W["A2 +營收驚喜排序"].append(a2)
        W["A3 +一半S13"].append(comb([(0.5, a2), (0.5, s13)]))
        x = buffered(f, su, pai, 90); pai = list(keep(x))
        W["A4 +續抱(現行)"].append(comb([(0.5, eq(x)), (0.5, s13)]))
        u = [s for s in f.index if pd.notna(ret.get(s)) and pd.to_numeric(f.loc[s, "close"], errors="coerce") >= 10
             and pd.to_numeric(f.loc[s, "val"], errors="coerce") >= 5e7]
        W["EQ 全市場等權"].append(eq(u))
    S.NS.T_NEED = NS.T_NEED = 2.3
    dev = np.array([p["signal"] < NS.HOLDOUT_FROM for p in P])
    R = {k: S.net(P, w) for k, w in W.items()}
    prior = {n: names[j - 1] for j, n in enumerate(names) if j and n[0] == names[j - 1][0]}
    prior["B2 一半穩健(現行)"] = "B1 產業權重"
    res = {}
    for k, r in R.items():
        st = NS.stats(Q, r, R[prior[k]] if k in prior else None)
        tw = np.mean([w.get("2330", 0) for w, d in zip(W[k], dev) if not d])
        res[k] = {"dev": st["dev"]["avg_excess"], "t": st["dev"].get("t_excess"), "halves": st["halves"], "holdout": st["holdout"]["avg_excess"],
                  "vs_prior": st.get("vs_base"), "prior": prior.get(k),
                  "dev_total": round(float(np.prod(1 + np.array(r)[dev]) - 1) * 100, 1),
                  "holdout_total": round(float(np.prod(1 + np.array(r)[~dev]) - 1) * 100, 1),
                  "mdd": S.mdd(r), "tsmc_w_holdout": round(float(tw) * 100, 1)}
    b = np.array([p["bench"] for p in P])
    return {"generated_at": config.now().isoformat(timespec="seconds"), "db_prices_to": max(dates), "periods": len(P),
            "bench": {"dev_total": round(float(np.prod(1 + b[dev]) - 1) * 100, 1), "holdout_total": round(float(np.prod(1 + b[~dev]) - 1) * 100, 1)},
            "results": res}


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(r["bench"], r["db_prices_to"])
    for k, x in r["results"].items():
        print(k, x["dev"], x["t"], x["halves"], x["holdout"], x["dev_total"], x["holdout_total"], x["mdd"], x["tsmc_w_holdout"], x["vs_prior"])
