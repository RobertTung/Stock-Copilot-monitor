"""台股期貨空單避險（微型臺指 TMF → 熟練後改小型臺指 MTX）。

設計原則（依你的偏好）：
- **期貨只做空單、只用來避險**：空單的指數名目金額不超過 00685L 的「加權指數等值曝險」
  （持股市值 × 2，因為 00685L 是兩倍槓桿），所以淨曝險永遠 ≥ 0，不會變成放空大盤。
- **現貨照策略操作**（左側摸底、右側確認、多頭回補）；空單是保險：在「跌勢延續」時把已買進的
  現貨鎖住，止跌（站回均線）就回補，讓左側低成本部位吃到反彈。
- **口數受現金限制**：每口要準備「原始保證金＋緩衝」（預設緩衝＝契約價值 8%，約可承受指數
  反彈 8% 才會被追繳），現金不夠就少做幾口，不會為了避險而借錢。

回測模型（與現貨回測同一套資料、同樣隔日收盤成交）：
- 空單每日損益＝−口數 × 指數變動 −（持有成本：股利減資金成本，預設年化 1.5%，即期貨逆價差）。
- 交易成本：期交稅 10 萬分之 2 ＋手續費＋1 檔滑價（約單邊 0.01%）；每月結算轉倉再付一次來回成本。
- 保證金：權益數低於維持保證金時強制回補到可承受口數（模擬被追繳）。
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import strategy as S

# ---------------------------------------------------------------------------
# 契約規格（保證金為預設值：期交所 2026/08/12 公告；實際以 settings.yaml / 期交所最新公告為準）
# ---------------------------------------------------------------------------
SPECS = {
    "TMF": {"name": "微型臺指期貨", "short": "微台", "mult": 10, "margin": 35050, "maint": 26900, "fee": 20},
    "MTX": {"name": "小型臺指期貨", "short": "小台", "mult": 50, "margin": 175250, "maint": 134500, "fee": 40},
    "TX": {"name": "臺股期貨", "short": "大台", "mult": 200, "margin": 701000, "maint": 538000, "fee": 60},
}
TAX_RATE = 0.00002  # 期交稅：契約金額的 10 萬分之 2（每次交易）

# 規則代碼：<觸發>[@<回補>]，可用 + 組合。
#   lfailX  ：左側 3 批買滿後，收盤再跌破「最後一批價格 −X%」（底沒摸到）→ 空單
#   ddY     ：空頭出場後，指數比出場點再跌 Y% 且在月線下 → 空單
#   bear_ma60 / bear_ma20：空頭期間跌破下彎的季線／月線 → 空單
#   crash   ：任何時候單日 ≥2.5 倍日波動或 5 日跌 ≥7% → 空單
#   回補：@ma20 站回月線、@ma60 站回季線、@cost 漲回觸發時的左側成本、@bull 等多頭確認
EXIT_TXT = {"ma20": "收盤站回月線", "ma60": "收盤站回季線", "cost": "漲回左側最後一批價格", "bull": "多頭確認（回補滿倉）時",
            "ma10": "收盤站回 10 日線"}
DEFAULT_HEDGE = {"rule": "none", "ratio": 1.0, "basis": "left"}


def parse_rule(tok: str) -> tuple[str, float, str]:
    """'lfail10@ma60' → ('lfail', 0.10, 'ma60')。"""
    tok = tok.strip()
    trig, _, ex = tok.partition("@")
    m = re.match(r"([a-z_]+?)(\d+)?$", trig)
    name, num = (m.group(1), m.group(2)) if m else (trig, None)
    if name in ("bear_ma", "bear_ma2", "bear_ma6"):  # bear_ma20 / bear_ma60 這類名稱本身含數字
        name, num = trig, None
    if trig in ("bear_ma20", "bear_ma60", "bear_ma10"):
        name, num = trig, None
    default_exit = {"lfail": "ma60", "dd": "ma60", "bear_ma60": "ma60", "bear_ma20": "ma20", "bear_ma10": "ma10",
                    "crash": "ma10"}.get(name, "ma20")
    return name, (float(num) / 100 if num else 0.0), (ex or default_exit)


def rule_parts(rule: str) -> list[str]:
    return [p for p in str(rule or "none").split("+") if p and p != "none"]


def rule_text(rule: str, steps: int = 3) -> str:
    out = []
    for p in rule_parts(rule):
        name, x, ex = parse_rule(p)
        if name == "lfail":
            t = f"左側 {steps} 批買滿後，收盤跌破最後一批價格 −{x:.0%}（底沒摸到）→ 建立空單"
        elif name == "dd":
            t = f"空頭出場後指數再跌 {x:.0%} 且在月線下 → 建立空單"
        elif name == "bear_ma60":
            t = "空頭期間收盤跌破下彎的季線 → 建立空單"
        elif name == "bear_ma20":
            t = "空頭期間收盤跌破下彎的月線 → 建立空單"
        elif name == "bear_ma10":
            t = "空頭期間收盤跌破下彎的 10 日線 → 建立空單"
        elif name == "crash":
            t = "任何時候單日跌幅 ≥ 2.5 倍日波動或 5 日跌 ≥ 7% → 建立空單"
        else:
            t = p
        out.append(t + f"；{EXIT_TXT.get(ex, ex)} → 回補")
    return "；".join(out) if out else "不避險"


def rule_short(rule: str) -> str:
    out = []
    for p in rule_parts(rule):
        name, x, ex = parse_rule(p)
        lab = {"lfail": f"左側買滿再破底{x:.0%}", "dd": f"出場後再跌{x:.0%}", "bear_ma60": "空頭跌破季線",
               "bear_ma20": "空頭跌破月線", "bear_ma10": "空頭跌破10日線", "crash": "急跌"}.get(name, p)
        out.append(f"{lab}→{EXIT_TXT.get(ex, ex).replace('收盤', '')}回補")
    return "＋".join(out) if out else "不避險"


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
def fut_cfg(settings: dict) -> dict:
    """settings.yaml → futures 區塊（含預設值）。"""
    raw = dict(settings.get("futures") or {})
    inst = str(raw.get("instrument", "TMF")).upper()
    specs = {k: dict(v) for k, v in SPECS.items()}
    for k, v in (raw.get("contracts") or {}).items():
        specs.setdefault(k.upper(), {}).update(v or {})
    sp = specs.get(inst, specs["TMF"])
    return {
        "enabled": bool(raw.get("enabled", True)),
        "market": raw.get("market", "TW"),
        "instrument": inst if inst in specs else "TMF",
        "spec": sp,
        "specs": specs,
        "leverage": float(raw.get("hedge_leverage", 2.0)),      # 00685L＝2 倍
        "buffer": float(raw.get("buffer_pct", 0.08)),           # 每口另備契約價值 8% 當緩衝
        "carry": float(raw.get("carry_cost", 0.015)),           # 空單持有成本（逆價差）年化
        "slip_ticks": float(raw.get("slippage_ticks", 1)),
        "roll_days": int(raw.get("roll_days_before", 2)),       # 結算日前幾個交易日提醒轉倉
        "min_adjust": int(raw.get("min_adjust_contracts", 1)),  # 口數差距 ≥ 這個才建議調整
    }


def cost_rate(cfg: dict, index_level: float) -> float:
    """單邊交易成本占契約金額比例（期交稅＋手續費＋滑價）。"""
    sp = cfg["spec"]
    val = max(index_level, 1.0) * sp["mult"]
    return TAX_RATE + (float(sp.get("fee", 20)) + cfg["slip_ticks"] * sp["mult"]) / val


def margin_rates(cfg: dict, index_level: float) -> tuple[float, float]:
    """（原始保證金率, 維持保證金率）＝ 每口保證金 ÷ 契約價值。"""
    sp = cfg["spec"]
    val = max(index_level, 1.0) * sp["mult"]
    return float(sp["margin"]) / val, float(sp["maint"]) / val


# ---------------------------------------------------------------------------
# 訊號
# ---------------------------------------------------------------------------
def hedge_state(f: pd.DataFrame, st: dict, rule: str, steps: int = 3) -> np.ndarray:
    """每日是否應持有空單（True/False）。只用當日收盤以前的資料。st＝現貨策略狀態（mode、left_n、left_px、events）。"""
    mode = st["mode"]
    n = len(f)
    parts = rule_parts(rule)
    if not parts:
        return np.zeros(n, dtype=bool)
    c = f["close"].to_numpy(float)
    ma = {k: f[f"ma{k}"].to_numpy(float) for k in (10, 20, 60)}
    s20, s60 = f["slope20"].to_numpy(float), f["slope60"].to_numpy(float)
    ma10_prev = pd.Series(ma[10]).shift(3).to_numpy(float)
    r1, r5 = f["ret1"].to_numpy(float), f["ret5"].to_numpy(float)
    vol = f["vol60"].to_numpy(float)
    ln = st.get("left_n", np.zeros(n))
    lpx = st.get("left_px", np.full(n, np.nan))
    exit_px = np.full(n, np.nan)
    for e in st.get("events", []):
        if e["kind"] in ("bear_exit", "crash_exit"):
            exit_px[e["i"]] = c[e["i"]]
    exit_px = pd.Series(exit_px).ffill().to_numpy(float)
    out = np.zeros(n, dtype=bool)
    for p in parts:
        name, x, ex = parse_rule(p)
        on = np.zeros(n, dtype=bool)
        state, since, ref = False, -1, np.nan
        for i in range(n):
            if mode[i] == S.WARMUP or np.isnan(c[i]):
                state = False
                continue
            bear = mode[i] == S.DEF
            if not state:
                if name == "lfail":
                    trig = bear and ln[i] >= steps and lpx[i] == lpx[i] and c[i] < lpx[i] * (1 - x)
                elif name == "dd":
                    trig = bear and exit_px[i] == exit_px[i] and c[i] < exit_px[i] * (1 - x) and c[i] < ma[20][i]
                elif name == "bear_ma60":
                    trig = bear and c[i] < ma[60][i] and s60[i] < 0
                elif name == "bear_ma20":
                    trig = bear and c[i] < ma[20][i] and s20[i] < 0
                elif name == "bear_ma10":
                    trig = bear and c[i] < ma[10][i] and ma[10][i] < ma10_prev[i]
                elif name == "crash":
                    trig = ((r1[i] <= -2.5 * vol[i]) if vol[i] == vol[i] else False) or r5[i] <= -0.07
                else:
                    trig = False
                if trig:
                    state, since, ref = True, i, (lpx[i] if lpx[i] == lpx[i] else c[i])
            else:
                if name != "crash" and not bear:
                    state = False  # 多頭確認 → 現貨回補滿倉，空單一併回補
                elif ex == "ma20":
                    state = not (c[i] > ma[20][i])
                elif ex == "ma60":
                    state = not (c[i] > ma[60][i])
                elif ex == "ma10":
                    state = not (c[i] > ma[10][i] and i - since >= 2)
                elif ex == "cost":
                    state = not (c[i] > ref)
                elif ex == "bull":
                    state = bear
            on[i] = state
        out |= on
    return out


def hedge_basis(st: dict, combo: dict, act: S.ActionCfg, basis: str = "left") -> np.ndarray:
    """要避險的現貨比例：left＝只鎖左側部位；all＝全部現貨。"""
    tgt = np.nan_to_num(st["target"], nan=0.0)
    if basis == "all":
        return np.where(tgt > 0, 1.0, 0.0)
    deploy = 1.0 - float(combo.get("exit_level", 0.0) or 0.0)
    l_step = S.left_share_of(combo, act) * deploy / act.left_steps
    left = st["left_n"] * l_step
    return np.where(tgt > 1e-9, np.minimum(1.0, left / np.maximum(tgt, 1e-9)), 0.0) * (st["mode"] == S.DEF)


# ---------------------------------------------------------------------------
# 回測：現貨策略 ＋ 期貨空單
# ---------------------------------------------------------------------------
def simulate_hedged(dates: pd.DatetimeIndex, nav: np.ndarray, idx: np.ndarray, target: np.ndarray,
                    hratio: np.ndarray, trade_cost: float, lag: int, cash_rate: np.ndarray, cfg: dict,
                    reserve: float = 0.0, drift: float = 0.15) -> dict:
    """現貨（00685L 模擬淨值）照策略目標部位；空單口數＝避險比例 × 2 倍等值曝險（受現金限制）。

    回傳 equity（總權益）、spot_equity（若不避險的同一條現貨路徑無法直接比較，另行回測）、
    exposure（現貨部位%）、hedge（空單名目/權益）、net（淨指數曝險倍數）、trades（每次空單的損益）。
    """
    n = len(nav)
    lev, buf = cfg["leverage"], cfg["buffer"]
    carry_d = cfg["carry"] / 252
    months = dates.month
    roll = np.r_[False, months[1:] != months[:-1]]
    equity = np.full(n, np.nan)
    expo = np.zeros(n)
    hexp = np.zeros(n)
    units, cash, hu = 0.0, 1.0, 0.0
    started, last_tgt, last_h = False, None, 0.0
    trades: list[dict] = []
    cur: dict | None = None
    forced = 0
    for j in range(n):
        ix = idx[j]
        if j > 0:
            cash *= 1.0 + cash_rate[j]
            if hu > 0:
                pnl = -hu * (ix - idx[j - 1]) - hu * idx[j - 1] * carry_d
                cash += pnl
                if cur is not None:
                    cur["pnl"] += pnl
                if roll[j]:
                    c_ = 2 * hu * ix * cost_rate(cfg, ix)
                    cash -= c_
                    if cur is not None:
                        cur["pnl"] -= c_
        k = j - lag
        tgt = target[k] if k >= 0 else np.nan
        if tgt == tgt and reserve > 0:
            tgt = min(tgt, 1.0 - reserve)
        h = float(hratio[k]) if k >= 0 else 0.0
        price = nav[j]
        value = units * price + cash
        spot_changed = False
        if tgt == tgt and (not started or tgt != last_tgt):
            desired = tgt * value / price
            cost = abs(desired - units) * price * trade_cost
            units = desired
            cash = value - units * price - cost
            last_tgt, started, spot_changed = tgt, True, True
        if started:
            m0, mm = margin_rates(cfg, ix)
            breach = hu > 0 and cash < mm * hu * ix
            want0 = h * lev * units * price / ix
            drifted = hu > 0 and want0 > 0 and abs(want0 - hu) / hu > drift
            if spot_changed or h != last_h or breach or drifted:
                want = want0
                cap = max(cash, 0.0) / ((m0 + buf) * ix)
                want = max(0.0, min(want, cap))
                if breach and want < hu:
                    forced += 1
                d = want - hu
                eq_now = units * price + cash
                if abs(d) > 1e-12 and (want == 0 or hu == 0 or abs(d) * ix > 0.01 * eq_now or breach):
                    c_ = abs(d) * ix * cost_rate(cfg, ix)
                    cash -= c_
                    if cur is None and want > 0:
                        cur = {"open_j": j, "pnl": -c_, "eq0": eq_now, "peak_notional": want * ix / max(eq_now, 1e-9)}
                    elif cur is not None:
                        cur["pnl"] -= c_
                        cur["peak_notional"] = max(cur["peak_notional"], want * ix / max(eq_now, 1e-9))
                    hu = want
                    if hu <= 1e-12 and cur is not None:
                        hu = 0.0
                        cur["close_j"] = j
                        trades.append(cur)
                        cur = None
            last_h = h
        eq = units * price + cash if started else 1.0
        equity[j] = eq
        expo[j] = units * price / eq if eq > 0 else 0.0
        hexp[j] = hu * ix / eq if eq > 0 else 0.0
    if cur is not None:
        cur["close_j"] = None
        trades.append(cur)
    net = expo * lev - hexp
    return {"equity": equity, "exposure": expo, "hedge": hexp, "net": net, "trades": trades, "forced": forced}


def hedge_trade_stats(trades: list[dict], s: int = 0, dates: pd.DatetimeIndex | None = None) -> dict:
    t = [x for x in trades if x["open_j"] >= s]
    closed = [x for x in t if x.get("close_j") is not None]
    if not t:
        return {"n": 0, "win_rate": float("nan"), "avg_pnl": float("nan"), "best": float("nan"), "worst": float("nan"),
                "avg_days": float("nan")}
    pn = [x["pnl"] / x["eq0"] for x in closed] or [0.0]
    wins = sum(1 for p in pn if p > 0)
    days = [(x["close_j"] - x["open_j"]) for x in closed] or [0]
    return {"n": len(t), "win_rate": wins / len(closed) if closed else float("nan"),
            "avg_pnl": float(np.mean(pn)), "best": float(np.max(pn)), "worst": float(np.min(pn)),
            "avg_days": float(np.mean(days)), "sum_pnl": float(np.sum(pn))}


# ---------------------------------------------------------------------------
# 結算日／轉倉
# ---------------------------------------------------------------------------
def third_wednesday(y: int, m: int) -> date:
    c = calendar.Calendar()
    weds = [d for d in c.itermonthdates(y, m) if d.month == m and d.weekday() == 2]
    return weds[2]


def contract_months(today: date, n: int = 2) -> list[dict]:
    """近月（今天之後尚未到期的最近月份）與下一個月份；最後交易日＝第 3 個星期三（遇假日順延，請以期交所行事曆為準）。"""
    out = []
    y, m = today.year, today.month
    while len(out) < n:
        ld = third_wednesday(y, m)
        if ld >= today:
            out.append({"code": f"{y}{m:02d}", "last_day": ld, "label": f"{y}/{m:02d} 月（{ld.strftime('%m/%d')} 結算）"})
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def bdays_between(a: date, b: date) -> int:
    """a 之後到 b（含）之間的平日數（不含國定假日）。"""
    if b <= a:
        return 0
    return int(np.busday_count(a + timedelta(days=1), b + timedelta(days=1)))


# ---------------------------------------------------------------------------
# 回測輔助（給 backtest.py 使用）
# ---------------------------------------------------------------------------
DEFAULT_RULES = ["none", "dd20@ma60", "dd25@ma60", "dd30@ma60", "dd35@ma60", "dd40@ma60",
                 "lfail10@ma60", "lfail15@ma60", "bear_ma60", "bear_ma20"]


def enabled_for(settings: dict, mk: str) -> bool:
    c = settings.get("futures") or {}
    return bool(c.get("enabled", False)) and str(c.get("market", "TW")) == mk


def candidates(settings: dict) -> tuple[list[str], list[float]]:
    c = settings.get("futures") or {}
    return list(c.get("hedge_rules") or DEFAULT_RULES), [float(x) for x in (c.get("hedge_ratios") or [0.5, 1.0])]


def first_valid(st: dict) -> int:
    m = st["mode"]
    return int(np.argmax(m != S.WARMUP)) if (m != S.WARMUP).any() else len(m) - 1


def run_hedged(inp: dict, combo: dict, act: S.ActionCfg, cfg: dict, lag: int, st: dict | None = None) -> dict:
    """現貨策略＋期貨空單的完整回測（同一條現貨路徑）。"""
    f = inp["f"]
    st = st or S.run_strategy(f, combo, inp["th"], act)
    rule = combo.get("hedge_rule") or "none"
    ratio = float(combo.get("hedge_ratio") or 1.0)
    on = hedge_state(f, st, rule, act.left_steps)
    basis = hedge_basis(st, combo, act, cfg.get("basis", "all"))
    sim = simulate_hedged(f.index, inp["nav"], f["close"].to_numpy(float), st["target"], on * ratio * basis,
                          inp["trade_cost"], lag, inp["cash_rate"], cfg)
    return {"st": st, "sim": sim, "on": on, "first_valid": first_valid(st)}


def window_stats(dates: pd.DatetimeIndex, equity: np.ndarray, nav: np.ndarray, years_list: list[int], fv: int,
                 min_cov: float, trades: list[dict] | None = None) -> list[dict]:
    rows = []
    end = dates[-1]
    for yrs in years_list:
        s = max(int(dates.searchsorted(end - pd.DateOffset(years=yrs))), fv + 1)
        if s >= len(dates) - 20:
            rows.append({"years": yrs, "available": False})
            continue
        span = (end - dates[s]).days / 365.25
        if span / yrs < min_cov:
            rows.append({"years": yrs, "available": False})
            continue
        eq = equity[s:] / equity[s]
        bh = nav[s:] / nav[s]
        row = {"years": yrs, "available": True, "start": dates[s].strftime("%Y-%m-%d"),
               "cagr": eq[-1] ** (1 / span) - 1, "mdd": float(np.min(eq / np.maximum.accumulate(eq) - 1)),
               "bh_cagr": bh[-1] ** (1 / span) - 1, "bh_mdd": float(np.min(bh / np.maximum.accumulate(bh) - 1))}
        if trades is not None:
            ts = hedge_trade_stats(trades, s)
            row.update({"h_n": ts["n"], "h_win": ts["win_rate"]})
        rows.append(row)
    return rows


def period_stats(dates: pd.DatetimeIndex, equity: np.ndarray, fv: int) -> dict:
    """前後兩段（h1/h2）、三段（t1/t2/t3）與全期的年化／回撤。"""
    n = len(dates)
    lo = fv + 1
    cuts = {"h": [lo, lo + (n - lo) // 2, n], "t": [lo, lo + (n - lo) // 3, lo + 2 * (n - lo) // 3, n]}
    out: dict = {}
    for tag, cs in cuts.items():
        for k in range(len(cs) - 1):
            a, b = cs[k], cs[k + 1]
            e = equity[a:b] / equity[a]
            yrs = max((dates[b - 1] - dates[a]).days / 365.25, 0.25)
            out[f"{tag}{k + 1}_cagr"] = e[-1] ** (1 / yrs) - 1
            out[f"{tag}{k + 1}_mdd"] = float(np.min(e / np.maximum.accumulate(e) - 1))
    e = equity[lo:] / equity[lo]
    yrs = max((dates[-1] - dates[lo]).days / 365.25, 0.25)
    out["full_cagr"] = e[-1] ** (1 / yrs) - 1
    out["full_mdd"] = float(np.min(e / np.maximum.accumulate(e) - 1))
    out["periods"] = {tag: [[dates[cs[k]].strftime("%Y-%m-%d"), dates[cs[k + 1] - 1].strftime("%Y-%m-%d")]
                            for k in range(len(cs) - 1)] for tag, cs in cuts.items()}
    return out


def trade_list(trades: list[dict], dates: pd.DatetimeIndex, idx: np.ndarray, last: int = 12) -> list[dict]:
    out = []
    for t in trades[-last:]:
        a, b = t["open_j"], t.get("close_j")
        out.append({"open": dates[a].strftime("%Y-%m-%d"), "close": dates[b].strftime("%Y-%m-%d") if b is not None else None,
                    "idx_open": float(idx[a]), "idx_close": float(idx[b]) if b is not None else None,
                    "pnl": float(t["pnl"] / t["eq0"]), "days": int(b - a) if b is not None else None})
    return out


# ---------------------------------------------------------------------------
# 每日操作建議
# ---------------------------------------------------------------------------
def _levels(f: pd.DataFrame, st: dict, rule: str, steps: int) -> list[dict]:
    """啟動／回補條件與價位（給 README 顯示）。"""
    c = float(f["close"].iloc[-1])
    ma20, ma60, ma10 = (float(f[k].iloc[-1]) for k in ("ma20", "ma60", "ma10"))
    out = []
    exit_px = None
    for e in reversed(st.get("events", [])):
        if e["kind"] in ("bear_exit", "crash_exit"):
            exit_px = float(f["close"].iloc[e["i"]])
            exit_date = f.index[e["i"]].strftime("%Y-%m-%d")
            break
    ln = int(st["left_n"][-1])
    lpx = float(st["left_px"][-1]) if "left_px" in st else float("nan")
    bear = int(st["mode"][-1]) == S.DEF
    for p in rule_parts(rule):
        name, x, ex = parse_rule(p)
        trig, cond = None, ""
        if name == "dd":
            if bear and exit_px:
                trig = exit_px * (1 - x)
                cond = f"收盤跌破 {trig:,.0f}（{exit_date} 空頭出場點 {exit_px:,.0f} 再跌 {x:.0%}），且在月線 {ma20:,.0f} 之下"
            else:
                cond = f"轉空頭後，指數比出場點再跌 {x:.0%} 且在月線之下（目前為多頭，不會啟動）"
        elif name == "lfail":
            if bear and ln >= steps and lpx == lpx:
                trig = lpx * (1 - x)
                cond = f"收盤跌破 {trig:,.0f}（左側最後一批 {lpx:,.0f} 再跌 {x:.0%}）"
            else:
                cond = f"左側 {steps} 批買滿後，再跌破最後一批價格 {x:.0%}（目前左側 {ln}/{steps} 批）"
        elif name == "bear_ma60":
            trig, cond = ma60, f"空頭期間收盤跌破季線 {ma60:,.0f} 且季線下彎"
        elif name == "bear_ma20":
            trig, cond = ma20, f"空頭期間收盤跌破月線 {ma20:,.0f} 且月線下彎"
        elif name == "bear_ma10":
            trig, cond = ma10, f"空頭期間收盤跌破 10 日線 {ma10:,.0f} 且 10 日線下彎"
        elif name == "crash":
            cond = "單日跌幅 ≥ 2.5 倍日波動或 5 日跌 ≥ 7%"
        cover = {"ma60": ma60, "ma20": ma20, "ma10": ma10}.get(ex)
        out.append({"part": p, "trigger": trig, "trigger_dist": (trig / c - 1) if trig else None, "cond": cond,
                    "cover": cover, "cover_dist": (cover / c - 1) if cover else None,
                    "cover_cond": EXIT_TXT.get(ex, ex) + (f" {cover:,.0f}" if cover else "")})
    return out


def live(settings: dict, f: pd.DataFrame, st: dict, combo: dict, act: S.ActionCfg, spot_value: float,
         cash_after: float, open_pos: dict, today: date, margins: dict | None = None) -> dict:
    """今天的期貨空單建議。spot_value＝執行今日現貨建議後的 00685L 市值；cash_after＝其後台股池現金（含期貨帳戶）。"""
    cfg = fut_cfg(settings)
    if margins:
        for k, v in margins.items():
            if k in cfg["specs"] and v.get("margin") and v.get("maint"):
                cfg["specs"][k].update({"margin": float(v["margin"]), "maint": float(v["maint"]), "margin_date": v.get("date")})
        cfg["spec"] = cfg["specs"][cfg["instrument"]]
    sp = cfg["spec"]
    inst = cfg["instrument"]
    mult = float(sp["mult"])
    close = float(f["close"].iloc[-1])
    rule = combo.get("hedge_rule") or "none"
    ratio = float(combo.get("hedge_ratio") or 1.0)
    on_arr = hedge_state(f, st, rule, act.left_steps)
    on = bool(on_arr[-1]) if len(on_arr) else False
    started = None
    if on:
        k = len(on_arr) - 1
        while k > 0 and on_arr[k - 1]:
            k -= 1
        started = f.index[k].strftime("%Y-%m-%d")
    lev = cfg["leverage"]
    per_contract_cash = float(sp["margin"]) + cfg["buffer"] * close * mult
    capacity = int(max(cash_after, 0.0) // per_contract_cash) if per_contract_cash > 0 else 0
    full_n = lev * max(spot_value, 0.0) / (close * mult) if close > 0 else 0.0
    want = int(round(ratio * full_n)) if on else 0
    target = min(want, capacity)
    # 目前持有（換算成設定商品的口數）
    mults = {k: float(v["mult"]) for k, v in cfg["specs"].items()}
    cur_equiv = sum(float(p.get("contracts", 0)) * mults.get(sym, mult) for sym, p in open_pos.items()) / mult
    cur = int(round(cur_equiv))
    delta = target - cur
    if delta >= cfg["min_adjust"]:
        action = "SHORT"
    elif -delta >= cfg["min_adjust"]:
        action = "COVER"
    else:
        action = "HOLD"
    # 狀態燈號
    if action == "SHORT":
        status = {"emoji": "🔴", "title": f"建立空單 {delta} 口{SPECS.get(inst, {}).get('short', inst)}", "alert": "CAUTION"}
    elif action == "COVER":
        why = "避險條件解除" if not on else "現金不足以支撐保證金" if target < want else "持股減少"
        status = {"emoji": "🟠", "title": f"回補 {-delta} 口（{why}）", "alert": "WARNING"}
    elif cur > 0:
        status = {"emoji": "🔵", "title": f"維持空單 {cur} 口", "alert": "IMPORTANT"}
    else:
        status = {"emoji": "🟢", "title": "目前不需要空單", "alert": "TIP"}
    lv = _levels(f, st, rule, act.left_steps)
    # 啟動時預估口數（現貨隨指數 2 倍變動的粗估）
    est = None
    for x in lv:
        if x["trigger"] and not on:
            chg = x["trigger"] / close - 1
            sv = max(spot_value * (1 + lev * chg), 0.0)
            n_est = int(round(ratio * lev * sv / (x["trigger"] * mult)))
            est = {"price": x["trigger"], "contracts": n_est, "margin": n_est * float(sp["margin"]),
                   "cash_need": n_est * (float(sp["margin"]) + cfg["buffer"] * x["trigger"] * mult)}
            break
    months = contract_months(today, 2)
    roll = None
    open_month = None
    for p in open_pos.values():
        if p.get("contracts", 0) > 0 and p.get("month"):
            open_month = str(p["month"])
    near = months[0]
    if cur > 0:
        ref = next((m for m in months if m["code"] == open_month), near) if open_month else near
        days = bdays_between(today, ref["last_day"])
        if open_month and open_month < near["code"]:
            roll = {"urgent": True, "text": f"持有的 {open_month} 月合約已到期結算，請確認並在 {near['label']} 重新建立空單"}
        elif days <= cfg["roll_days"]:
            nxt = months[1] if ref is months[0] else months[-1]
            roll = {"urgent": True, "text": f"{ref['label']}將到期（剩 {days} 個交易日）：回補 {ref['code']}、改空 {nxt['code']}（轉倉）"}
    small = SPECS["MTX"]["mult"] / mult if inst == "TMF" else None
    return {
        "enabled": True, "instrument": inst, "name": sp.get("name", inst), "short_name": SPECS.get(inst, {}).get("short", inst),
        "mult": mult, "margin": float(sp["margin"]), "maint": float(sp["maint"]), "margin_date": sp.get("margin_date"),
        "rule": rule, "ratio": ratio, "rule_text": rule_text(rule, act.left_steps), "rule_short": rule_short(rule),
        "on": on, "on_since": started, "status": status, "action": action, "delta": int(delta),
        "target": int(target), "want": int(want), "current": cur, "capacity": capacity, "full_hedge": float(full_n),
        "per_contract_cash": per_contract_cash, "cash_after": float(cash_after), "spot_value": float(spot_value),
        "notional_per": close * mult, "close": close, "levels": lv, "estimate": est,
        "near": {"code": near["code"], "last_day": near["last_day"].isoformat(), "label": near["label"]},
        "next": {"code": months[1]["code"], "last_day": months[1]["last_day"].isoformat(), "label": months[1]["label"]},
        "roll": roll, "small_ratio": small, "buffer": cfg["buffer"],
        "net_exposure": (lev * spot_value - target * close * mult) / max(spot_value + cash_after, 1.0),
    }
