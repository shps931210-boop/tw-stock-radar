"""公告後反應第三輪（事前登記：docs/prereg_announce3_1129.md）→ history/backtest/announce3.json。

R2（月營收驚喜＋公告期強勢）、Q1（季報獲利驚喜）、G2（季報營業利益率提升）都過了歷史門檻。
這裡問兩件事：
C1／C2：R2 的候選再要求「最近一季」也是好消息（營業利益率比去年同季好／獲利驚喜 > 0），月營收和季報同時好，會不會更準？
C3：只看公告期股價比 0050 強、不看營收驚喜（對照：營收驚喜到底有沒有加分）。
時點、成交、成本、判定都沿用 app/announce_study.py。

用法：python -m app.announce3_study [資料庫檔名]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import announce2_study as A2
from . import announce_study as A
from . import config, db
from . import pit_backtest as pb

STUDY_VERSION = "2026-11-29"
OUT = Path(__file__).resolve().parent.parent / "history" / "backtest" / "announce3.json"
T_NEED = 2.4   # 3 個候選的 Bonferroni（單尾 5%）
NAMES = {"C1": "R2 的候選中，最近一季營業利益率比去年同季好的，綜合最高 10 檔",
         "C2": "R2 的候選中，最近一季獲利驚喜 > 0 的，綜合最高 10 檔",
         "C3": "只看公告期股價比 0050 強（不看營收驚喜），最強 10 檔（對照）"}


def latest_q(Q: pd.DataFrame, sig: str) -> pd.Series:
    """訊號日當時最新一季（用金融業較晚的法定期限，避免偷看）的值。"""
    ok = [p for p in Q.index if pb.fin_available(p, True) <= sig]
    return Q.loc[ok[-1]] if ok else pd.Series(dtype=float)


def picks_at(D: dict, S: pd.DataFrame, M: pd.DataFrame, E: pd.DataFrame, ym, i: int) -> dict:
    dates, sig = D["dates"], D["dates"][i]
    pre = A._first_on_or_after(dates, f"{(ym + 1).year}-{(ym + 1).month:02d}-01") - 1
    U = A.universe(D, i)
    s = S.loc[ym].reindex(U).dropna() if ym in S.index else pd.Series(dtype=float)
    react = (D["C"].iloc[i] / D["C"].iloc[pre] - 1).reindex(U) - (D["bc"].iloc[i] / D["bc"].iloc[pre] - 1)
    g = pd.DataFrame({"s": s, "r": react.reindex(s.index)}).dropna()
    m, e = latest_q(M, sig), latest_q(E, sig)
    c1 = g[g.index.isin(m[m > 0].index)]
    c2 = g[g.index.isin(e[e > 0].index)]
    announced = react.reindex(s.index).dropna()          # 這個月有公布營收（算得出驚喜）的股票
    c3 = announced[announced > 0].sort_values(ascending=False, kind="mergesort")
    return {"C1": list(A._combo(c1).index[:A.N]), "C2": list(A._combo(c2).index[:A.N]), "C3": list(c3.index[:A.N])}


def run(dbname: str = "stocks.db", log=print) -> dict:
    t0 = time.time()
    D = A.load(dbname)
    with db.connect(dbname) as con:
        fin = db.read(con, "SELECT stock_id, period, revenue, operating_income FROM financials")
    S, M, E = A.surge_table(D["rev"]), A2.margin_table(fin, "operating_income"), A.sue_table(D["fin"])
    dates, ev = D["dates"], []
    months = [p for p in S.index if pb.rev_available(str(p)) >= A.START]
    sig = [A._first_on_or_after(dates, pb.rev_available(str(p))) for p in months]
    for k, (ym, i) in enumerate(zip(months, sig)):
        nxt = sig[k + 1] if k + 1 < len(sig) else None
        if i is None or nxt is None or nxt + 1 >= len(dates):
            continue
        P = picks_at(D, S, M, E, ym, i)
        ev.append({"ym": str(ym), "signal": dates[i], **{c: A.hold(D, P[c], i + 1, nxt + 1) | {"picks": P[c]} for c in NAMES}})
    A.NAMES.update(NAMES)
    A.T_NEED = T_NEED
    res = {c: A.judge(ev, c) for c in NAMES}
    ref = json.loads((OUT.parent / "announce.json").read_text("utf-8"))["results"]["R2"] if (OUT.parent / "announce.json").exists() else {}
    strip = [{k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "picks"}) for k, v in e.items()} for e in ev]
    return {"schema_version": 1, "study_version": STUDY_VERSION, "prereg": "docs/prereg_announce3_1129.md",
            "generated_at": config.now().isoformat(timespec="seconds"), "data_end": dates[-1], "holdout_from": A.HOLDOUT_FROM,
            "cost_pct": round(A.COST * 100, 3), "t_need": T_NEED, "results": res, "passed": [k for k, v in res.items() if v["passed"]],
            "r2_reference": {k: ref.get(k) for k in ("dev_excess", "dev_t", "holdout_excess", "events_dev")},
            "monthly": strip, "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "stocks.db")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(r["results"], ensure_ascii=False, indent=1))
