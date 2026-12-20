"""策略核心：訊號模組 → 狀態機（多頭持有 / 空頭防守）→ 模擬交易。

回測與每日監測使用「同一套程式」，確保 README 的建議與回測結果一致。

使用者策略偏好（寫死在狀態機裡）：
  1. 多頭：高檔過熱時每次調節 5%（可設定上限），拉回再買回。
     遇到黑天鵝（急跌）或轉空頭 → 盡早出場（降到 exit_level），等底部確認再分批買回。
  2. 空頭：資金分左側交易（摸底，分 3 批）與右側交易（V 轉／突破確認，分 2 批）；
     預設 60／40，資料滿 30 年時依回測自動調整（backtest.param_sweep ④ 左右側比例）。
     多頭確認後回補滿倉。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 可組合的訊號模組（中文說明會顯示在 README）
# ---------------------------------------------------------------------------
REGIMES = {
    "ma200": "年線MA200：連2日跌破出場；站回年線且年線上揚→多頭",
    "ma120": "半年線MA120：連2日跌破出場；站回且半年線上揚→多頭",
    "granville60": "季線葛蘭碧：季線走平/下彎且跌破季線、月線→出場；站上季線+月線>季線→多頭",
    "ma20_60": "月季線交叉：月線<季線且跌破季線→出場；月線>季線且站上月線→多頭",
    "drawdown": "回檔幅度：距52週高點回檔達門檻→出場；站上上揚季線且回檔收斂→多頭",
    "macd60": "MACD零軸+季線：DIF<0、柱狀體<0且跌破季線→出場；DIF>0且站上上揚季線→多頭",
}
CRASHES = {
    "none": "不另設黑天鵝條件",
    "sigma": "單日跌幅≥3倍60日波動（3σ）",
    "drop5d": "5日急跌（台股7%／費半12%）",
    "sigma_drop": "3σ單日急跌 或 5日急跌",
    "vix": "VIX≥30且暴增30% 或 5日急跌",
}
TRIMS = {
    "none": "不做高檔調節",
    "granville4": "葛蘭碧賣④：月線正乖離過大（歷史95百分位）",
    "boll_rsi": "收盤突破布林上軌 且 RSI>70",
    "kd_high": "KD 80以上高檔死亡交叉",
    "any": "任一過熱訊號（葛蘭碧賣④／布林+RSI／KD高檔死叉）",
}
REBUYS = {
    "ma20": "回測月線不破（葛蘭碧買③）→ 買回調節部位",
    "ma60": "回測季線不破 → 買回調節部位",
}
LEFTS = {
    "bias60": "季線負乖離分批（台股7/11/15%、費半12/18/24%）",
    "dd": "距高點回檔分批（台股15/22/30%、費半25/35/45%）",
    "rsi_kd": "RSI<30 + KD 20以下黃金交叉",
    "boll_lower": "跌破布林下軌後收回",
    "granville4": "葛蘭碧買④：負乖離過大",
    "vix_fear": "VIX≥35 恐慌高峰回落15%",
}
LEFT_SHORT = {
    "bias60": "季線負乖離分批", "dd": "距高點回檔分批", "rsi_kd": "RSI<30＋KD低檔金叉",
    "boll_lower": "跌破布林下軌後收回", "granville4": "葛蘭碧買④（負乖離過大）", "vix_fear": "VIX恐慌高峰回落",
}
RIGHTS = {
    "ma20_macd": "站上上揚月線+MACD柱翻正（V轉）→ 站上季線（第2批）",
    "donchian": "突破20日高點（壓力突破）→ 突破55日高點（第2批）",
    "granville1": "葛蘭碧買①：月線止跌翻揚且股價突破 → 站上季線（第2批）",
}
FILTERS = {
    "none": "不加籌碼／情緒濾網",
    "foreign": "外資現貨：右側需外資5日買超；外資20日大賣且跌破月線→提前出場",
    "futures": "外資台指期未平倉：右側需空單回補；淨空單創低且增加→提前出場",
    "margin": "融資餘額：左側需融資減少（散戶斷頭／去槓桿）",
    "vix": "VIX：右側需VIX低於10日均；VIX暴衝且跌破月線→提前出場",
}
FILTERS_BY_MARKET = {"TW": ["none", "foreign", "futures", "margin", "vix"], "US": ["none", "vix"]}

DEFAULT_COMBO = {
    "regime": "granville60",
    "crash": "sigma_drop",
    "trim": "boll_rsi",
    "rebuy": "ma20",
    "left": "bias60",
    "right": "ma20_macd",
    "filter": "none",
    "exit_level": 0.0,
    "max_trim": 0.15,
    "left_stop": False,
    "trim_step": 0.05,      # 每次高檔調節比例（參數掃描會微調）
    "left_first": None,     # 分批型左側（季線乖離/回檔）第1批門檻；None = 用 settings.yaml
    "left_gap": None,       # 左側分批間距：分批型＝每批門檻再加深多少；事件型＝每批至少比上一批低多少
    "left_share": None,     # 空頭時左側（摸底）資金比例，右側＝1−左側；None = 用 settings.yaml（預設 60%）
    "hedge_rule": "none",   # 台股期貨空單避險規則（見 hedge.py）；none＝不避險
    "hedge_ratio": 1.0,     # 啟動時空單占「00685L 兩倍等值曝險」的比例
}

EVENT_LABEL = {
    "crash_exit": "🚨 黑天鵝急跌 → 出場",
    "bear_exit": "🔻 轉空頭 → 出場",
    "trim": "🟠 多頭高檔調節",
    "rebuy": "🟢 拉回不破 → 買回調節部位",
    "bull_reentry": "✅ 多頭確認 → 回補滿倉",
    "left": "🟦 左側摸底買進",
    "right1": "🟩 右側 V 轉確認（第1批）",
    "right2": "🟩 右側突破確認（第2批）",
    "right_stop": "⛔ 右側失敗 → 右側部位出場",
    "left_stop": "⛔ 左側摸底失敗（再跌破停損）→ 左側部位出場",
}

BULL, DEF, WARMUP = 1, 0, -1


@dataclass
class ActionCfg:
    trim_step: float = 0.05
    left_share: float = 0.60
    right_share: float = 0.40
    left_steps: int = 3
    right_steps: int = 2
    trim_cooldown: int = 5
    min_days_out: int = 5

    @classmethod
    def from_settings(cls, s: dict) -> "ActionCfg":
        a = s.get("action", {})
        return cls(
            trim_step=a.get("trim_step", 0.05),
            left_share=a.get("left_share", 0.60),
            right_share=a.get("right_share", 0.40),
            left_steps=int(a.get("left_steps", 3)),
            right_steps=int(a.get("right_steps", 2)),
        )


def combo_key(c: dict) -> tuple:
    def norm(v):
        return round(float(v), 6) if isinstance(v, (float, np.floating)) else v
    return tuple((k, norm(c.get(k))) for k in sorted(DEFAULT_COMBO))


def fmt_pct(x) -> str:
    if x is None:
        return "—"
    t = f"{float(x) * 100:.1f}".rstrip("0").rstrip(".")
    return t + "%"


STEP_LEFTS = ("bias60", "dd")


def trim_step_of(c: dict, act: "ActionCfg | None" = None) -> float:
    v = c.get("trim_step")
    return float(v) if v else float(act.trim_step if act else 0.05)


def trim_count_of(c: dict, act: "ActionCfg | None" = None) -> int:
    st = trim_step_of(c, act)
    return max(0, int(round(float(c.get("max_trim", 0.15)) / st))) if st > 0 else 0


def left_share_of(c: dict, act: "ActionCfg | None" = None) -> float:
    """空頭時左側（摸底）資金比例；組合沒指定時用 settings.yaml（預設 60%）。"""
    v = c.get("left_share")
    if v is not None and v == v:
        return float(v)
    return float(act.left_share) if act else 0.60


def right_share_of(c: dict, act: "ActionCfg | None" = None) -> float:
    """空頭時右側（確認）資金比例＝1−左側；組合沒指定時用 settings.yaml（預設 40%）。"""
    v = c.get("left_share")
    if v is not None and v == v:
        return round(1.0 - float(v), 6)
    return float(act.right_share) if act else 0.40


def left_thresholds(c: dict, th: dict, n: int = 6) -> list[float] | None:
    """分批型左側的門檻（例如季線負乖離 8% / 12% / 16%）。"""
    L = c["left"]
    if L not in STEP_LEFTS:
        return None
    first, gap = c.get("left_first"), c.get("left_gap")
    if first and gap:
        return [float(first) + k * float(gap) for k in range(n)]
    base = list(th["bias60_left"] if L == "bias60" else th["dd_left"])
    while len(base) < n:
        base.append(base[-1] + (base[-1] - base[-2] if len(base) > 1 else 0.05))
    return base


def left_spacing_of(c: dict, th: dict) -> float:
    """事件型左側：下一批至少要比上一批低多少。"""
    g = c.get("left_gap")
    if g and c["left"] not in STEP_LEFTS:
        return float(g)
    return float(th.get("left_spacing", 0.05))


def left_rule_text(c: dict, th: dict | None = None, steps: int = 3) -> str:
    """左側規則與門檻（不含資金比例），例如「季線負乖離 12% / 15% / 18% 分 3 批」。"""
    if th is not None and c["left"] in STEP_LEFTS:
        thr = left_thresholds(c, th)[:steps]
        nm = "季線負乖離" if c["left"] == "bias60" else "距52週高點回檔"
        return f"{nm} {' / '.join(fmt_pct(x) for x in thr)} 分 {steps} 批"
    if th is not None:
        return LEFTS.get(c["left"], c["left"]) + f"；每批至少比上一批再低 {fmt_pct(left_spacing_of(c, th))}"
    return LEFTS.get(c["left"], c["left"])


def share_text(c: dict, act: "ActionCfg | None" = None) -> str:
    """例如「左側 55%／右側 45%」。"""
    return f"左側 {fmt_pct(left_share_of(c, act))}／右側 {fmt_pct(right_share_of(c, act))}"


def describe_combo(c: dict, th: dict | None = None, steps: int = 3, act: "ActionCfg | None" = None) -> list[tuple[str, str]]:
    stp = trim_step_of(c)
    cnt = trim_count_of(c)
    if c["trim"] == "none":
        trim_txt = TRIMS["none"]
    else:
        trim_txt = TRIMS.get(c["trim"], c["trim"]) + f"；每次 {fmt_pct(stp)}，最多 {cnt} 次（累計 {fmt_pct(c.get('max_trim', 0.15))}）"
    left_txt = left_rule_text(c, th, steps)
    rsteps = int(act.right_steps) if act else 2
    deploy = 1.0 - float(c.get("exit_level", 0.0) or 0.0)
    ls, rs = left_share_of(c, act), right_share_of(c, act)
    return [
        ("多空判斷（出場/回補）", REGIMES.get(c["regime"], c["regime"])),
        ("黑天鵝急跌出場", CRASHES.get(c["crash"], c["crash"])),
        ("多頭高檔調節", trim_txt),
        ("調節後買回", REBUYS.get(c["rebuy"], c["rebuy"])),
        ("空頭左側（摸底）", f"資金 {fmt_pct(ls)}：{left_txt}（每批 {fmt_pct(ls * deploy / steps)}）"),
        ("空頭右側（確認）", f"資金 {fmt_pct(rs)}：{RIGHTS.get(c['right'], c['right'])}（分 {rsteps} 批，每批 {fmt_pct(rs * deploy / rsteps)}）"),
        ("籌碼／情緒濾網", FILTERS.get(c["filter"], c["filter"])),
        ("出場後保留部位", f"{c.get('exit_level', 0.0):.0%}"),
        ("左側停損", "有（左側最後一批再跌 台股15%／費半25% 即停損）" if c.get("left_stop") else "無（摸底部位抱到多頭確認）"),
    ] + _hedge_rows(c, steps)


def _hedge_rows(c: dict, steps: int) -> list[tuple[str, str]]:
    rule = c.get("hedge_rule") or "none"
    if rule == "none":
        return []
    from . import hedge as H  # 延遲匯入（hedge 也會用到本模組）

    return [("期貨空單避險", f"{H.rule_text(rule, steps)}；空單＝00685L 兩倍等值曝險 × {fmt_pct(float(c.get('hedge_ratio') or 1.0))}")]


def short_name(c: dict) -> str:
    lg = f"L{c.get('left_first') or '-'}/{c.get('left_gap') or '-'}"
    return " + ".join([c["regime"], c["crash"], c["trim"], c["rebuy"], c["left"], c["right"],
                       c["filter"], f"exit{c.get('exit_level', 0):.1f}",
                       f"trim{trim_step_of(c):.3f}x{trim_count_of(c)}", lg,
                       "lstop" if c.get("left_stop") else "nolstop", f"LR{left_share_of(c):.2f}"]
                      + ([f"H:{c['hedge_rule']}x{float(c.get('hedge_ratio') or 1):.1f}"]
                         if (c.get("hedge_rule") or "none") != "none" else []))


# ---------------------------------------------------------------------------
# 訊號
# ---------------------------------------------------------------------------
def _b(x) -> np.ndarray:
    if isinstance(x, (bool, np.bool_)):
        return None  # 由呼叫端處理
    a = pd.Series(x).astype("float64").to_numpy()
    return np.nan_to_num(a, nan=0.0) > 0.5


def _arr(x, n: int) -> np.ndarray:
    if isinstance(x, (bool, np.bool_, int)):
        return np.full(n, bool(x))
    return _b(x)


def build_signals(f: pd.DataFrame, combo: dict, th: dict) -> dict:
    n = len(f)
    c, ma20, ma60, ma120, ma200 = f["close"], f["ma20"], f["ma60"], f["ma120"], f["ma200"]
    valid = f["ma200"].notna() & f["ma60"].notna() & f["rsi"].notna() & f["bb_mid"].notna() & f["vol60"].notna()

    R = combo["regime"]
    if R == "ma200":
        ex = (c < ma200) & (c.shift(1) < ma200.shift(1))
        bull = (c > ma200) & (c.shift(1) > ma200.shift(1)) & (f["slope200"] > 0)
    elif R == "ma120":
        ex = (c < ma120) & (c.shift(1) < ma120.shift(1))
        bull = (c > ma120) & (c.shift(1) > ma120.shift(1)) & (f["slope120"] > 0)
    elif R == "granville60":
        ex = (c < ma60) & (f["slope60"] <= 0) & (c < ma20)
        bull = (c > ma60) & (ma20 > ma60) & (f["slope60"] > 0)
    elif R == "ma20_60":
        ex = (ma20 < ma60) & (c < ma60)
        bull = (ma20 > ma60) & (c > ma20)
    elif R == "drawdown":
        ex = f["dd252"] <= -th["dd_exit"]
        bull = (c > ma60) & (f["slope60"] > 0) & (f["dd252"] > -th["dd_exit"] / 2)
    elif R == "macd60":
        ex = (f["dif"] < 0) & (f["osc"] < 0) & (c < ma60)
        bull = (f["dif"] > 0) & (c > ma60) & (f["slope60"] > 0)
    else:
        raise ValueError(R)

    sigma = f["ret1"] <= -th["sigma_k"] * f["vol60"].shift(1)
    drop5 = f["ret5"] <= -th["drop5d"]
    vixc = (f["vix"] >= th.get("vix_crash", 30)) & (f["vix"] >= 1.3 * f["vix_ma20"])
    crash = {"none": False, "sigma": sigma, "drop5d": drop5, "sigma_drop": sigma | drop5,
             "vix": vixc | drop5}[combo["crash"]]

    boll_rsi = (c > f["bb_up"]) & (f["rsi"] > 70)
    kd_high = (f["k"] > 80) & (f["d"] > 80) & (f["k"] < f["d"]) & (f["k"].shift(1) >= f["d"].shift(1))
    trims = {"none": False, "granville4": f["g20_sell4"], "boll_rsi": boll_rsi, "kd_high": kd_high,
             "any": f["g20_sell4"] | boll_rsi | kd_high}
    trim = trims[combo["trim"]]
    rebuy = {
        "ma20": (f["low"] <= ma20 * 1.01) & (c > ma60) & (f["slope60"] > 0),
        "ma60": (f["low"] <= ma60 * 1.01) & (c >= ma60 * 0.98) & (f["slope60"] > 0),
    }[combo["rebuy"]]

    L = combo["left"]
    left_metric, left_thr, left_event = None, None, None
    if L == "bias60":
        left_metric, left_thr = f["bias60"].to_numpy(dtype=float), left_thresholds(combo, th)
    elif L == "dd":
        left_metric, left_thr = f["dd252"].to_numpy(dtype=float), left_thresholds(combo, th)
    elif L == "rsi_kd":
        left_event = (f["rsi"].rolling(3, min_periods=1).min() < 30) & (f["k"] > f["d"]) & \
                     (f["k"].shift(1) <= f["d"].shift(1)) & (f["k"] < 30)
    elif L == "boll_lower":
        left_event = (c.shift(1) < f["bb_lo"].shift(1)) & (c > f["bb_lo"])
    elif L == "granville4":
        left_event = f["g60_buy4"] | f["g20_buy4"]
    elif L == "vix_fear":
        left_event = (f["vix_max5"] >= 35) & (f["vix"] <= 0.85 * f["vix_max5"])
    else:
        raise ValueError(L)

    Rr = combo["right"]
    if Rr == "ma20_macd":
        r1 = (c > ma20) & (f["slope20"] > 0) & (f["osc"] > 0)
        r2 = (c > ma60) & (f["slope20"] > 0)
    elif Rr == "donchian":
        r1 = c > f["dch20"]
        r2 = c > f["dch55"]
    elif Rr == "granville1":
        r1 = f["g20_buy1"] | ((c > ma20) & (f["slope20"] > 0) & (c.shift(1) <= ma20.shift(1)))
        r2 = (c > ma60) & (f["slope60"] > -0.01)
    else:
        raise ValueError(Rr)
    right_fail = (c < ma20 * 0.97) & (f["osc"] < 0)

    F = combo["filter"]
    right_ok, left_ok, extra_exit = True, True, False
    if F == "foreign":
        right_ok = ~(f["foreign_5d"] < 0)
        extra_exit = (f["foreign_20d"] < f["foreign_20d_q10"]) & (c < ma20)
    elif F == "futures":
        right_ok = ~(f["fut_oi_chg5"] < 0)
        extra_exit = (f["fut_foreign_oi"] < f["fut_oi_q10"]) & (f["fut_oi_chg5"] < 0) & (c < ma20)
    elif F == "margin":
        left_ok = ~(f["margin_chg10"] > 0)
    elif F == "vix":
        right_ok = ~(f["vix"] > f["vix_ma10"])
        extra_exit = (f["vix"] > 25) & (f["vix"] > 1.25 * f["vix_ma20"]) & (c < ma20)

    sig = {
        "valid": _arr(valid, n),
        "exit": _arr(ex, n) | _arr(extra_exit, n),
        "bull": _arr(bull, n),
        "crash": _arr(crash, n),
        "trim": _arr(trim, n),
        "rebuy": _arr(rebuy, n),
        "left_metric": left_metric,
        "left_thr": left_thr,
        "left_event": None if left_event is None else _arr(left_event, n),
        "right1": _arr(r1, n),
        "right2": _arr(r2, n),
        "right_fail": _arr(right_fail, n),
        "right_ok": _arr(right_ok, n),
        "left_ok": _arr(left_ok, n),
        "close": c.to_numpy(dtype=float),
    }
    return sig


# ---------------------------------------------------------------------------
# 狀態機
# ---------------------------------------------------------------------------
def run_state_machine(sig: dict, combo: dict, act: ActionCfg, th: dict) -> dict:
    n = len(sig["close"])
    close = sig["close"]
    exit_level = float(combo.get("exit_level", 0.0))
    max_trim = float(combo.get("max_trim", 0.15))
    deploy = 1.0 - exit_level
    l_step = left_share_of(combo, act) * deploy / act.left_steps
    r_step = right_share_of(combo, act) * deploy / act.right_steps
    spacing = left_spacing_of(combo, th)
    trim_step = trim_step_of(combo, act)
    use_lstop = bool(combo.get("left_stop", False))
    lstop_pct = float(th.get("left_stop", 0.2))

    mode = np.full(n, WARMUP, dtype=np.int8)
    target = np.full(n, np.nan)
    left_n = np.zeros(n, dtype=np.int8)
    right_n = np.zeros(n, dtype=np.int8)
    trimmed = np.zeros(n)
    left_px = np.full(n, np.nan)
    events: list[dict] = []

    valid, ex, bull, crash = sig["valid"], sig["exit"], sig["bull"], sig["crash"]
    trim_s, rebuy_s = sig["trim"], sig["rebuy"]
    lm, lthr, lev = sig["left_metric"], sig["left_thr"], sig["left_event"]
    r1, r2, rfail, rok, lok = sig["right1"], sig["right2"], sig["right_fail"], sig["right_ok"], sig["left_ok"]

    cur = None
    tr = 0.0
    ln = rn = 0
    def_i = last_trim_i = last_right_i = -10_000
    last_left_px = np.nan
    last_lstop_i = -10_000
    armed = True
    tgt = np.nan

    def ev(i, kind, before, after, extra=""):
        lab = EVENT_LABEL[kind]
        if kind == "left":
            lab = f"{lab}（第{ln}批）"
        elif kind == "trim":
            lab = f"🟠 多頭高檔調節 {fmt_pct(trim_step)}"
        events.append({"i": i, "kind": kind, "label": lab + extra, "before": before, "after": after})

    for i in range(n):
        if not valid[i]:
            continue
        before = tgt
        if cur is None:
            if ex[i] or crash[i]:
                cur, def_i, armed = DEF, i, not bull[i]
            else:
                cur = BULL
        elif cur == BULL:
            if crash[i] or ex[i]:
                cur, def_i = DEF, i
                ln = rn = 0
                tr = 0.0
                last_left_px = np.nan
                armed = not bull[i]
                after = exit_level
                ev(i, "crash_exit" if crash[i] else "bear_exit", before, after)
            elif trim_s[i] and trim_step > 0 and tr + trim_step <= max_trim + 1e-9 and i - last_trim_i >= act.trim_cooldown:
                tr += trim_step
                last_trim_i = i
                ev(i, "trim", before, 1 - tr)
            elif tr > 0 and rebuy_s[i] and i - last_trim_i >= 2:
                tr = 0.0
                ev(i, "rebuy", before, 1.0)
        else:  # DEF
            if not bull[i]:
                armed = True
            days_out = i - def_i
            if bull[i] and not crash[i] and days_out >= act.min_days_out and (armed or days_out >= 20):
                cur, tr = BULL, 0.0
                ev(i, "bull_reentry", before, 1.0)
            else:
                if rn > 0 and (rfail[i] or (crash[i] and days_out > 0)):
                    rn = 0
                    ev(i, "right_stop", before, min(1.0, exit_level + ln * l_step))
                if use_lstop and ln > 0 and close[i] < last_left_px * (1 - lstop_pct):
                    ln = 0
                    last_lstop_i = i
                    last_left_px = close[i]
                    ev(i, "left_stop", before, min(1.0, exit_level + rn * r_step))
                if ln < act.left_steps and days_out >= 1 and lok[i] and i - last_lstop_i >= 5:
                    after_stop = last_lstop_i > def_i
                    if lm is not None:
                        fire = lm[i] <= -lthr[min(ln, len(lthr) - 1)]
                        if after_stop:
                            fire = fire and close[i] <= last_left_px * (1 - spacing)
                    else:
                        fire = bool(lev[i]) and (np.isnan(last_left_px) or close[i] <= last_left_px * (1 - spacing))
                    if fire:
                        b2 = min(1.0, exit_level + ln * l_step + rn * r_step)
                        ln += 1
                        last_left_px = close[i]
                        ev(i, "left", b2, min(1.0, exit_level + ln * l_step + rn * r_step))
                if rok[i] and not crash[i]:
                    if rn == 0 and r1[i]:
                        b2 = min(1.0, exit_level + ln * l_step)
                        rn, last_right_i = 1, i
                        ev(i, "right1", b2, min(1.0, exit_level + ln * l_step + rn * r_step))
                    elif rn == 1 and r2[i] and i - last_right_i >= 3:
                        b2 = min(1.0, exit_level + ln * l_step + rn * r_step)
                        rn = 2
                        ev(i, "right2", b2, min(1.0, exit_level + ln * l_step + rn * r_step))
        tgt = (1.0 - tr) if cur == BULL else min(1.0, exit_level + ln * l_step + rn * r_step)
        mode[i] = cur
        target[i] = tgt
        left_n[i], right_n[i], trimmed[i] = ln, rn, tr
        left_px[i] = last_left_px
    return {"mode": mode, "target": target, "left_n": left_n, "right_n": right_n,
            "trimmed": trimmed, "left_px": left_px, "events": events}


# ---------------------------------------------------------------------------
# 模擬槓桿 ETF 與交易
# ---------------------------------------------------------------------------
def leveraged_nav(close: pd.Series, proxy: dict, rf_annual: pd.Series | None) -> np.ndarray:
    r = close.pct_change().fillna(0.0).to_numpy(dtype=float)
    L = float(proxy.get("leverage", 1))
    dy = float(proxy.get("dividend_yield", 0.0) or 0.0) / 252
    if proxy.get("financing_rate") is None and rf_annual is not None and len(rf_annual):
        rf = rf_annual.reindex(close.index).ffill().bfill().fillna(0.03).to_numpy(dtype=float)
    else:
        rf = np.full(len(r), float(proxy.get("financing_rate") or 0.02))
    fin = (L - 1) * (rf + float(proxy.get("financing_spread", 0.0) or 0.0)) / 252
    exp_ = float(proxy.get("expense_ratio", 0.0)) / 252
    lr = L * (r + dy) - fin - exp_
    lr = np.maximum(lr, -0.95)
    return np.cumprod(1.0 + lr)


def simulate(nav: np.ndarray, target: np.ndarray, trade_cost: float, lag: int,
             cash_rate: np.ndarray, events: list[dict], eval_days: int) -> dict:
    n = len(nav)
    equity = np.full(n, np.nan)
    expo = np.zeros(n)
    units, cash = 0.0, 1.0
    avg_cost = 0.0
    last_exec = np.nan
    sells = []
    started = False
    for j in range(n):
        if j > 0:
            cash *= 1.0 + cash_rate[j]
        k = j - lag
        tgt = target[k] if k >= 0 else np.nan
        price = nav[j]
        value = units * price + cash
        if not np.isnan(tgt) and (not started or tgt != last_exec):
            desired = tgt * value / price
            delta = desired - units
            cost = abs(delta) * price * trade_cost
            if delta < 0 and units > 0:
                pnl = (-delta) * (price - avg_cost) - cost
                sells.append({"j": j, "pnl": pnl, "win": pnl > 0})
            elif delta > 0:
                avg_cost = (units * avg_cost + delta * price) / (units + delta) if units + delta > 0 else price
            units = desired
            cash = value - units * price - cost
            last_exec = tgt
            started = True
        equity[j] = units * price + cash if started else 1.0
        expo[j] = units * price / equity[j] if equity[j] > 0 else 0.0
    out_events = []
    for e in events:
        j = e["i"] + lag
        fwd = np.nan
        if j + eval_days < n:
            fwd = nav[j + eval_days] / nav[j] - 1
        b = e["before"] if e["before"] == e["before"] else 0.0
        a = e["after"] if e["after"] is not None else 0.0
        if abs(a - b) < 1e-9:
            direction, win = 0, None  # 部位沒變（例如已滿倉時的多頭確認）→ 不列入勝率
        else:
            direction = 1 if a > b else -1
            win = None if np.isnan(fwd) else bool(direction * fwd > 0)
        out_events.append({**e, "fwd": fwd, "dir": direction, "win": win})
    return {"equity": equity, "exposure": expo, "events": out_events, "sells": sells}


def run_strategy(f: pd.DataFrame, combo: dict, th: dict, act: ActionCfg) -> dict:
    sig = build_signals(f, combo, th)
    st = run_state_machine(sig, combo, act, th)
    st["sig"] = sig
    return st
