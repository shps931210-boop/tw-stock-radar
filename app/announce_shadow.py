"""公告後股價反應：通過事前登記門檻的規則（R2 月營收、Q1 季報、G2 營業利益率）只做「影子紀錄」（2026-11-20）。

- 規則：R2 月營收、Q1 季報獲利驚喜、G2 季報營業利益率提升（11/28 加入）、E1 季報虧轉盈（11/29 加入）、
  S3／S13 三個月營收驚喜（12/6 加入，app/revenue3.py；和 R2 同一天封存、同樣持有到下個月訊號日的隔天開盤）、
  Q14 單季＋近四季獲利驚喜（12/7 加入；和 Q1 同一天封存、同樣持有 20 個交易日）。
- 訊號日收盤後封存名單到 history/predictions/announce/{訊號日}.json，已經存在就不覆寫（不得事後修改預測）。
- 到期後用同一套成交規則（隔天開盤買、到期日開盤賣、扣成本）對帳 0050，寫 history/predictions/announce/results.json。
- 不影響正式選股或買賣計畫；要升級必須有足夠的前瞻結果，並經使用者同意。

用法：python -m app.announce_shadow
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import announce2_study as A2
from . import announce4_study as A4
from . import announce_study as A
from . import config, db
from . import revenue3 as R3
from . import pit_backtest as pb

DIR = config.ROOT / "history" / "predictions" / "announce"
RULES = {"R2": A.NAMES["R2"], "Q1": A.NAMES["Q1"], "G2": A2.NAMES["G2"], "E1": A4.NAMES["E1"], **R3.NAMES, **R3.Q_NAMES}  # G2：11/28 通過（docs/result_announce2_1128.md）；E1：11/29 通過（docs/result_announce4_1129.md）
MIN_SEALED_TO_JUDGE = 5


def _read(p: Path):
    try:
        return json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        return None


def trading_days(dbname: str = "stocks.db", since: str = "2026-01-01") -> list[str]:
    with db.connect(dbname) as con:
        return [r[0] for r in con.execute("SELECT date FROM prices WHERE stock_id='0050' AND date>=? ORDER BY date", (since,))]


def due_today(days: list[str]) -> dict:
    """最後一個交易日是不是訊號日：R2 ＝ 當月第一個 ≥ 11 日的交易日；Q1 ＝ 第一個 ≥ 季報法定期限隔天的交易日。"""
    if len(days) < 2:
        return {}
    d, prev = days[-1], days[-2]
    out = {}
    eleven = d[:8] + "11"
    if d >= eleven and prev < eleven:
        p = pd.Period(d[:7], "M") - 1
        out["R2"] = str(p)
    y = int(d[:4])
    for per in (f"{y - 1}-Q4", f"{y}-Q1", f"{y}-Q2", f"{y}-Q3"):
        av = pb.fin_available(per)
        if d >= av > prev:
            out["Q1"] = per
    return out


def _exit_index(dates: list[str], rule: str, i_sig: int) -> int | None:
    if rule in ("Q1", "G2", "E1", "Q14"):
        j = i_sig + 1 + A.HOLD
    else:
        nm = pd.Period(dates[i_sig][:7], "M") + 1
        k = A._first_on_or_after(dates, f"{nm.year}-{nm.month:02d}-11")
        j = None if k is None else k + 1
    return j if j is not None and j < len(dates) else None


MIN_REV_COVERAGE = 0.95   # 2026-12-15：12/11 第一次封存時 11 月營收還沒抓齊，名單和完整資料算的差很多；營收資料要夠齊才封存


def rev_coverage(rev: pd.DataFrame, ym: str) -> float:
    """這個月有營收的股票數 ÷ 上個月有營收的股票數（只算上個月有資料的股票）。"""
    if rev is None or not len(rev):
        return 0.0
    prev = str(pd.Period(ym, "M") - 1)
    a = set(rev.loc[rev["ym"].astype(str) == prev, "stock_id"])
    b = set(rev.loc[rev["ym"].astype(str) == ym, "stock_id"])
    return len(a & b) / len(a) if a else 0.0


def seal(D: dict, due: dict, out: Path = DIR) -> list[str]:
    dates, i = D["dates"], len(D["dates"]) - 1
    sig = dates[i]
    f = out / f"{sig}.json"
    if f.exists():
        return []
    due = dict(due)
    if "R2" in due:
        cov = rev_coverage(D.get("rev"), due["R2"])
        if cov < MIN_REV_COVERAGE:
            print(f"R2 暫不封存：{due['R2']} 營收只有上個月的 {cov:.0%}（需要 {MIN_REV_COVERAGE:.0%}），等下一次完整更新")
            due.pop("R2")
            if not due:
                return []
    rec = {"schema_version": 1, "signal_date": sig, "generated_at": config.now().isoformat(timespec="seconds"),
           "status": "shadow", "prereg": "docs/prereg_announce_1120.md", "study": "history/backtest/announce.json",
           "trade": "訊號日收盤後封存，隔一個交易日開盤買，等權 10 檔；R2 持有到下個月訊號日的隔天開盤，Q1、G2、E1 持有 20 個交易日；扣成本＋滑價 0.2%",
           "rules": {}}
    if "R2" in due:
        P = A.monthly_picks(D, A.surge_table(D["rev"]), pd.Period(due["R2"], "M"), i)
        rec["rules"]["R2"] = {"name": RULES["R2"], "ym": due["R2"], "picks": P["R2"], "universe": P["universe"],
                              "rev_coverage": round(rev_coverage(D["rev"], due["R2"]), 3)}
        P3 = R3.picks(D, pd.Period(due["R2"], "M"), i)
        for k in R3.NAMES:
            rec["rules"][k] = {"name": RULES[k], "ym": due["R2"], "picks": P3[k], "universe": P3["universe"]}
    if "Q1" in due:
        P = A.quarterly_picks(D, A.sue_table(D["fin"]), due["Q1"], i)
        rec["rules"]["Q1"] = {"name": RULES["Q1"], "period": due["Q1"], "picks": P["Q1"], "universe": P["universe"]}
        if D.get("fin_m") is not None:
            G = A.quarterly_picks(D, A2.margin_table(D["fin_m"], "operating_income"), due["Q1"], i)
            rec["rules"]["G2"] = {"name": RULES["G2"], "period": due["Q1"], "picks": G["Q1"], "universe": G["universe"]}
        T = A.quarterly_picks(D, A4.turn_table(D["fin"]), due["Q1"], i)
        rec["rules"]["E1"] = {"name": RULES["E1"], "period": due["Q1"], "picks": T["Q1"], "universe": T["universe"]}
        P14 = R3.q14(D, due["Q1"], i)
        rec["rules"]["Q14"] = {"name": RULES["Q14"], "period": due["Q1"], "picks": P14["Q14"], "universe": P14["universe"]}
    out.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), "utf-8")
    return list(rec["rules"])


def score(D: dict, out: Path = DIR) -> dict:
    dates, rows = D["dates"], []
    for f in sorted(out.glob("????-??-??.json")):
        rec = _read(f) or {}
        sig = rec.get("signal_date")
        if sig not in dates:
            continue
        i = dates.index(sig)
        for rule, r in (rec.get("rules") or {}).items():
            j = _exit_index(dates, rule, i)
            row = {"signal": sig, "rule": rule, "entry": dates[i + 1] if i + 1 < len(dates) else None,
                   "exit": dates[j] if j is not None else None, "matured": j is not None}
            if j is not None:
                row |= {k: round(v * 100, 2) if isinstance(v, float) and k != "n" else v for k, v in A.hold(D, r["picks"], i + 1, j).items()}
            rows.append(row)
    summ = {}
    for rule in RULES:
        m = [r for r in rows if r["rule"] == rule and r.get("excess") is not None]
        ex = np.array([r["excess"] for r in m])
        summ[rule] = {"name": RULES[rule], "sealed": sum(r["rule"] == rule for r in rows), "matured": len(m),
                      "mean_excess": round(float(ex.mean()), 2) if len(m) else None,
                      "beat_share": round(float((ex > 0).mean() * 100), 1) if len(m) else None,
                      "enough": len(m) >= MIN_SEALED_TO_JUDGE}
    res = {"schema_version": 1, "generated_at": config.now().isoformat(timespec="seconds"), "summary": summ, "rows": rows,
           "note": "影子紀錄，只觀察、不影響正式選股；至少 5 批到期才判斷，升級要使用者同意。"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    return res


def current(D: dict, out: Path = DIR) -> dict | None:
    """2026-12-02 網站「這個月證據最強的名單」：最近一次 R2 訊號日的 10 檔、選出後到今天的表現、預定出場日。
    只是把影子規則目前的名單照實顯示（研究用），不是正式選股；名單在訊號日收盤後就固定，之後不改。"""
    dates, last = D["dates"], len(D["dates"]) - 1
    i = None
    for k in range(last, max(last - 40, 0), -1):          # 最近一個「當月第一個 ≥ 11 日的交易日」
        d, prev = dates[k], dates[k - 1]
        if d[8:] >= "11" and (prev[:7] != d[:7] or prev[8:] < "11"):
            i = k
            break
    if i is None:
        return None
    ym = pd.Period(dates[i][:7], "M") - 1
    P = A.monthly_picks(D, A.surge_table(D["rev"]), ym, i)
    j = _exit_index(dates, "R2", i)
    s13 = R3.picks(D, ym, i)["S13"]   # 2026-12-17 積極型的營收驚喜那一半改用 S13（使用者選「改」；docs/result_aggs13_1217.md）
    rows = []
    for sid in P["R2"]:
        c = D["C"][sid]
        e = i + 1 if i + 1 <= last else None
        o_in = float(D["O"][sid].iloc[e]) if e is not None else float("nan")
        now = float(c.iloc[last])
        rows.append({"stock_id": sid, "close_at_signal": round(float(D["CR"][sid].iloc[i]), 2), "close_now": round(float(D["CR"][sid].iloc[last]), 2),
                     "since_entry": round((now / o_in - 1) * 100, 2) if e is not None and np.isfinite(o_in) and o_in > 0 else None})
    b_in = D["bo"].iloc[i + 1] if i + 1 <= last else np.nan
    rec = {"schema_version": 1, "rule": "R2", "name": RULES["R2"], "revenue_month": str(ym), "signal_date": dates[i],
           "entry_date": dates[i + 1] if i + 1 <= last else None, "exit_date": dates[j] if j is not None else None,
           "as_of": dates[last], "picks": rows, "s13": [str(x) for x in s13],
           "bench_since_entry": round((float(D["bc"].iloc[last]) / float(b_in) - 1) * 100, 2) if np.isfinite(b_in) and b_in > 0 else None,
           "exit_rule": "下個月營收公告後（11 日起第一個交易日）的隔天開盤換一批；沒有停損是這條規則回測時的做法",
           "status": "shadow"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "current.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), "utf-8")
    return rec


def main(dbname: str = "stocks.db") -> dict:
    days = trading_days(dbname)
    due = due_today(days)
    D = A.load(dbname)
    with db.connect(dbname) as con:
        D["fin_m"] = db.read(con, "SELECT stock_id, period, revenue, operating_income FROM financials")
    sealed = seal(D, due) if due and D["dates"][-1] == days[-1] else []
    res = score(D)
    try:
        cur = current(D)
    except Exception as e:  # noqa: BLE001  網站名單失敗不影響封存與對帳
        cur = {"error": str(e)}
    return {"due": due, "sealed": sealed, "summary": res["summary"], "current": (cur or {}).get("signal_date")}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
