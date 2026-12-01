"""除息前布局（2026-12-02 事前登記：docs/prereg_exdiv_1202.md）。

每 20 個交易日一期：除權息交易日落在訊號日後第 2～10 個交易日的股票，隔天開盤買、20 個交易日後開盤賣（還原權息價）。
X1 殖利率最高 10 檔、X2 全部候選；候選不到 10 檔的期間持有 0050（超額 0）。
執行：python -m app.exdiv_study，輸出 history/backtest/exdiv.json。
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db
from . import selection_study as ss

T_NEED = 2.3
N = 10
WIN = (2, 10)
OUT = config.ROOT / "history" / "backtest" / "exdiv.json"


def exdiv_table(dbname: str) -> pd.DataFrame:
    with db.connect(dbname) as con:
        ex = db.read(con, "SELECT stock_id, date, prev_close, ref_price FROM exrights")
    ex = ex[(ex["prev_close"] > 0) & (ex["ref_price"] > 0)].copy()
    ex["y"] = 1 - ex["ref_price"] / ex["prev_close"]
    return ex[(ex["y"] > 0) & (ex["y"] < 0.5)]


def periods(D: dict, ex: pd.DataFrame) -> list[dict]:
    dates = D["dates"]
    pos = {d: k for k, d in enumerate(dates)}
    ex = ex[ex["date"].isin(pos)].assign(k=lambda x: x["date"].map(pos))
    out = []
    for sig, _, _ in ss.signal_dates(dates):
        i = pos[sig]
        if i + 1 + A.HOLD >= len(dates):
            break
        uni = set(A.universe(D, i))
        c = ex[(ex["k"] >= i + WIN[0]) & (ex["k"] <= i + WIN[1]) & ex["stock_id"].isin(uni)]
        c = c.sort_values("y", ascending=False).drop_duplicates("stock_id")
        b = D["bo"].iloc[i + 1 + A.HOLD] / D["bo"].iloc[i + 1] - 1
        row = {"signal": sig, "bench": float(b), "cands": len(c)}
        for key, ids in (("X1", list(c["stock_id"][:N])), ("X2", list(c["stock_id"]))):
            h = A.hold(D, ids, i + 1, i + 1 + A.HOLD) if len(c) >= N else {}
            row[key] = {"excess": h.get("excess", 0.0), "in": bool(h), "n": h.get("n", 0), "big_loss": h.get("big_loss"),
                        "yield": round(float(c["y"][:N].mean() if key == "X1" else c["y"].mean()) * 100, 2) if len(c) else None}
        out.append(row)
    return out


def judge(P: list[dict], key: str) -> dict:
    ex = np.array([p[key]["excess"] for p in P], float)
    dev = np.array([p["signal"] < A.HOLDOUT_FROM for p in P])
    inn = np.array([p[key]["in"] for p in P])
    idx = np.flatnonzero(dev)
    h1, h2 = idx[: len(idx) // 2], idx[len(idx) // 2:]
    t = ss._t(ex[dev])
    pct = lambda x: round(float(np.mean(x)) * 100, 2) if len(x) else None
    by_year = {}
    for p, e, k in zip(P, ex, inn):
        if k:
            by_year.setdefault(p["signal"][:4], []).append(e)
    bl = [p[key]["big_loss"] for p in P if p[key]["in"] and p[key]["big_loss"] is not None]
    checks = {f"開發段平均贏 0050 且 t ≥ {T_NEED}": bool(ex[dev].mean() > 0 and t is not None and t >= T_NEED),
              "開發段前後兩半都贏 0050": bool(ex[h1].mean() > 0 and ex[h2].mean() > 0),
              "保留段平均贏 0050": bool(ex[~dev].mean() > 0)}
    return {"dev": pct(ex[dev]), "t": None if t is None else round(t, 2), "halves": [pct(ex[h1]), pct(ex[h2])], "holdout": pct(ex[~dev]),
            "periods_in_dev": int((inn & dev).sum()), "periods_in_holdout": int((inn & ~dev).sum()),
            "dev_in_only": pct(ex[dev & inn]), "holdout_in_only": pct(ex[~dev & inn]),
            "beat_share_in": round(float((ex[inn] > 0).mean() * 100), 1) if inn.any() else None,
            "big_loss": round(float(np.mean(bl)) * 100, 1) if bl else None,
            "by_year": {y: round(float(np.mean(v)) * 100, 2) for y, v in sorted(by_year.items())},
            "checks": checks, "passed": all(checks.values())}


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    P = periods(D, exdiv_table(dbname))
    log(f"{len(P)} 期，{time.time() - t0:.0f} 秒")
    res = {"schema_version": 1, "prereg": "docs/prereg_exdiv_1202.md", "generated_at": config.now().isoformat(timespec="seconds"),
           "data_end": D["dates"][-1], "holdout_from": A.HOLDOUT_FROM, "t_need": T_NEED, "cost_pct": round(A.COST * 100, 3),
           "window": list(WIN), "results": {k: judge(P, k) for k in ("X1", "X2")}, "periods": P}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["results"], ensure_ascii=False, indent=1))
