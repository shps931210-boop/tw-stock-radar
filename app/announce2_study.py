"""公告後反應研究第二輪（事前登記：docs/prereg_announce2_1128.md）→ history/backtest/announce2.json。

R2（月營收驚喜＋公告期強勢）是唯一過歷史門檻的規則。這裡用同一套事件時點、成交與判定，測新的「好消息」定義：
G1 季報毛利率比去年同季提升、G2 季報營業利益率比去年同季提升（都要公告期股價強過 0050）；
M2 月營收創近 12 個月新高；W1 大盤弱（加權指數 < 60 日均線）時持有 R2，大盤強時持有 0050。

用法：python -m app.announce2_study [資料庫檔名]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import announce_study as A
from . import config, db
from . import pit_backtest as pb

STUDY_VERSION = "2026-11-28"
OUT = Path(__file__).resolve().parent.parent / "history" / "backtest" / "announce2.json"
T_NEED = 2.5
COST_0050 = 0.00385
NAMES = {"G1": "季報：毛利率比去年同季提升＞0 且公告期強過 0050，兩者綜合最高 10 檔",
         "G2": "季報：營業利益率比去年同季提升＞0 且公告期強過 0050，兩者綜合最高 10 檔",
         "M2": "月營收：創近 12 個月新高（超過幅度＞0）且公告期強過 0050，兩者綜合最高 10 檔",
         "W1": "加權指數 < 60 日均線時持有 R2，否則持有 0050（R2 的月曆）"}


def margin_table(fin: pd.DataFrame, num: str) -> pd.DataFrame:
    """單季利潤率（num／營收）減去年同季，單位百分點。index=period，columns=stock_id。"""
    f = fin.dropna(subset=["revenue", num])
    f = f[f["revenue"] > 0]
    m = (f[num] / f["revenue"] * 100).rename("m")
    M = pd.concat([f[["stock_id", "period"]], m], axis=1).pivot_table(index="period", columns="stock_id", values="m", aggfunc="last").sort_index()
    return M - M.shift(4)


def high_table(rev: pd.DataFrame) -> pd.DataFrame:
    """月營收 ÷ 前 11 個月最高 − 1（＞0 代表創 12 個月新高）。"""
    R = rev.pivot_table(index="ym", columns="stock_id", values="revenue", aggfunc="last")
    R.index = pd.PeriodIndex(R.index, freq="M")
    R = R.reindex(pd.period_range(R.index.min(), R.index.max(), freq="M")).astype(float)
    prev = pd.concat([R.shift(k) for k in range(1, 12)], keys=range(11))
    cnt, mx = prev.groupby(level=1).count(), prev.groupby(level=1).max()
    return (R / mx - 1).where((cnt >= 10) & (mx > 0))


def regime_up(D: dict, idx: pd.Series, i: int) -> bool | None:
    s = idx[idx.index <= D["dates"][i]].astype(float)
    return None if len(s) < 60 else bool(s.iloc[-1] >= s.iloc[-60:].mean())


def quarterly(D: dict, Q: pd.DataFrame, key: str) -> list[dict]:
    dates, out = D["dates"], []
    for per in Q.index:
        av = pb.fin_available(per)
        if av < A.START:
            continue
        i = A._first_on_or_after(dates, av)
        if i is None or i + 1 + A.HOLD >= len(dates):
            continue
        P = A.quarterly_picks(D, Q, per, i)["Q1"]
        out.append({"period": per, "signal": dates[i], key: A.hold(D, P, i + 1, i + 1 + A.HOLD) | {"picks": P}})
    return out


def monthly(D: dict, idx: pd.Series) -> list[dict]:
    S, H = A.surge_table(D["rev"]), high_table(D["rev"])
    dates, out = D["dates"], []
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    prev_0050 = False
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        a, b = i + 1, nxt + 1
        m2 = A.monthly_picks(D, H, ym, i)["R2"] if ym in H.index else []   # 同一個「驚喜＞0 且強過 0050」綜合排序，只是驚喜換成創新高幅度
        row = {"ym": str(ym), "signal": dates[i], "M2": A.hold(D, m2, a, b) | {"picks": m2}}
        up = regime_up(D, idx, i)
        bench = D["bo"].iloc[b] / D["bo"].iloc[a] - 1
        if up and not np.isfinite(bench):
            row["W1"] = {}                               # 0050 當天沒有開盤價（2025-06 分割），和 announce_study.hold 一樣跳過
        elif up:
            net = float(bench - (0 if prev_0050 else COST_0050))
            row["W1"] = {"net": net, "bench": float(bench), "excess": net - float(bench), "n": 1, "big_loss": 0.0, "in_0050": True}
            prev_0050 = True
        else:
            r2 = A.monthly_picks(D, S, ym, i)["R2"]
            row["W1"] = A.hold(D, r2, a, b) | {"in_0050": False}
            prev_0050 = False
        out.append(row)
    return out


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    with db.connect(dbname) as con:
        fin = db.read(con, "SELECT stock_id, period, revenue, gross_profit, operating_income FROM financials")
        idx = db.read(con, "SELECT date, close FROM index_prices ORDER BY date").set_index("date")["close"]
    A.NAMES.update(NAMES)
    G1 = quarterly(D, margin_table(fin, "gross_profit"), "G1")
    G2 = quarterly(D, margin_table(fin, "operating_income"), "G2")
    M = monthly(D, idx)
    res = {"G1": A.judge(G1, "G1"), "G2": A.judge(G2, "G2"), "M2": A.judge(M, "M2"), "W1": A.judge(M, "W1")}
    for k in res:
        res[k]["name"] = NAMES[k]
    w = np.array([e["W1"]["excess"] for e in M if e["signal"] < A.HOLDOUT_FROM and not e["W1"].get("in_0050") and e["W1"].get("excess") is not None])
    res["W1"]["dev_beat_share_r2_months"] = round(float((w > 0).mean() * 100), 1) if len(w) else None   # 持有 0050 的月份超額≈0，不算進贏的比例
    res["W1"]["checks"]["beat_share"] = bool(len(w) and (w > 0).mean() > 0.5)
    res["W1"]["passed"] = bool(all(res["W1"]["checks"].values()))
    res["W1"]["share_in_0050"] = round(float(np.mean([bool(e["W1"].get("in_0050")) for e in M])) * 100, 1)
    strip = lambda E: [{k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "picks"}) for k, v in e.items()} for e in E]
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_announce2_1128.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "data_end": D["dates"][-1],
            "holdout_from": A.HOLDOUT_FROM, "cost_pct": round(A.COST * 100, 3), "t_need": T_NEED,
            "results": res, "passed": [k for k, v in res.items() if v["passed"]],
            "quarterly_G1": strip(G1), "quarterly_G2": strip(G2), "monthly": strip(M), "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    A.T_NEED = T_NEED
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(r["results"], ensure_ascii=False, indent=1))
