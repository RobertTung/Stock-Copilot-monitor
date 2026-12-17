# -*- coding: utf-8 -*-
"""
台美槓桿 ETF 趨勢監測系統 v3.4 — 核心策略引擎（不含畫面）
============================================================
v3.4：把所有交易邏輯固定成「回測報酬最高」的組合，畫面不再有開關（避免手誤）：
- 00685L：費半多空 + 低檔分批承接 + 訊號摸底 + W 底右側；不做高檔調節、不分批進場；
  微台「確認空頭型」避險（空單名目約台股資金 50%）。
- 美股交易資金：SOXL 波動目標 30%（原本 20%）+ RSI 背離調節 + 盤整調節（積極版 0%）+ 低檔分批承接
  + 右側分批進場（翻多先買 50%、突破 60 日高點補滿，只用在 SOXL）；費半與美光都多頭時 MUU 50%。
- MU (RSU/ESPP，只賣不買)：趨勢+過熱賣出（含 vest 的回測仍是最好）。
- 一次性的「轉換計畫」：從你 2026-12-15 的實際持股（00685L、SOXL+MUU 都滿倉、MU 4 股、微台 0 口）
  轉到模型——不在低檔追殺，等指數收盤站上季線（60 日線）或費半翻多再把多出來的部位調到模型目標。
  起始持股與 vest 時程寫在 my_plan.py。

以下是各版本規則的由來（v3.4 全部固定採用，除非特別註明「不採用」）：

v3.3：美股 MU/MUU
F. 美股交易資金 (SOXL+MUU+現金)：費半多頭 且 美光多頭（美光收盤 vs 150 日線 ±4%）-> MUU 佔 50%（不做波動調整），
   SOXL 用另外 50% 的額度（× 波動調整）；其他時候 MUU 0%，SOXL 用 100% 額度。
G. MU (公司 RSU/ESPP，只賣不買)：費半與美光都多頭時持有；美光收盤高於 60 日線 30% 以上（過熱）-> 賣出手上 MU 的 1/3
   （至少隔 20 個交易日）；費半或美光任一轉空 -> 全部賣出，轉空期間新 vest 的股票直接賣。賣的錢轉入美股交易資金。

v3.2：SOXL 盤整調節（積極版）
E. 費半多頭滿 40 個交易日後，200 日線近 40 個交易日的漲跌在 ±2% 以內（均線走平=盤整）
   -> SOXL 調節到 0%；200 日線 40 日漲幅回到 +2%（重新上揚）-> 買回。00685L 不受影響。

v3.1：三個波段規則
A. SOXL：RSI 背離調節。費半收盤創 60 日新高、RSI ≥ 70，但比前高 RSI 低 5 以上 -> 規則部位調節 10%
   （最低 50%）；費半收盤回落到最後一次調節價 -8% 以下 -> 全部買回。
B. 00685L：訊號摸底。費半空頭時，加權 52 週高點跌 ≥ 15% 且 RSI ≤ 35 -> 加碼 5%，
   每段空頭最多 3 次、每次要比上一次再低 5% 以上。
C. 00685L：W 底右側。訊號摸底後，加權回測不破低點、收盤站上頸線 -> 再加碼 10%（每段空頭一次）。
D. 00685L 高檔調節 5%：不採用（回測會少賺）。

v3：骨架
1. 費半 200 日線 ±4% 判斷多空（兩檔共用）；費半轉空 -> 出清。
2. 低檔分批承接：費半空頭時，指數從 52 週高點跌到門檻就各買 20%
   （加權 -25%/-35%/-45% -> 00685L；費半 -35%/-45%/-55% -> SOXL）；VIX ≥ 40 至少買第 1 批。
3. 確認空頭才用微台避險：費半空頭 且 加權連續 3 天收在季線下 -> 放空；加權站回季線 或 費半翻多 -> 平倉。
4. 高檔過熱（季線乖離過大）：只提醒，不自動調節（自動調節 1/3 回測較差，不採用）。

設計重點
- 即時建議、訊號紀錄與歷史回測呼叫同一套函式。
- 只用「已收盤」K 棒產生正式訊號；盤中價格只做預估。台股某天的訊號要等同一天美股收盤後才確定。
- ETF 建議一律是「目標佔比 %」，微台是口數，MU 是股數（起始股數與 vest 時程在 my_plan.py）。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python < 3.9
    ZoneInfo = None

VERSION = "v3.4"


# --------------------------------------------------------------------------- 參數
@dataclass(frozen=True)
class Params:
    # 多空開關（兩檔共用）：費半收盤 vs 200 日線 ±4%
    regime_ma: int = 200
    regime_band: float = 0.04
    # SOXL 部位 = 規則部位 × min(1, 波動目標 ÷ 費半20日年化波動)；v3.4 回測最佳 30%（15%～不調整都比較過）
    soxl_vol_target: float = 0.30
    vol_window: int = 20
    # 低檔分批承接（左側）
    left_enabled: bool = True
    left_levels_tw: tuple = (0.25, 0.35, 0.45)      # 加權距 52 週高點跌幅門檻 -> 00685L
    left_levels_sox: tuple = (0.35, 0.45, 0.55)     # 費半距 52 週高點跌幅門檻 -> SOXL
    left_size: float = 0.20                         # 每批 20%
    left_vix: float = 40.0                          # VIX ≥ 40 視為黑天鵝，至少買第 1 批
    high_window: int = 252                          # 52 週（約 252 個交易日）
    # 右側分批（v3.4：只用在 SOXL；00685L 不分批，翻多一次補滿）
    right_enabled: bool = True
    right_first: float = 0.50                       # 翻多先買 50%
    right_breakout: int = 60                        # 收盤突破前 60 日最高收盤再補滿
    # 高檔過熱（預設只提醒，不減碼）
    trim_enabled: bool = False
    trim_ma: int = 60
    trim_hi_tw: float = 0.18                        # 加權季線乖離 > 18% -> 過熱
    trim_lo_tw: float = 0.03                        # 乖離回到 3% 以下 -> 解除
    trim_hi_sox: float = 0.15
    trim_lo_sox: float = 0.05
    trim_cut: float = 1 / 3                         # 啟用自動調節時減 1/3
    # ---- v3.1：回測驗證過的波段規則（全部關閉=v3） ----
    # A. SOXL：RSI 背離調節（摸頭）+ 回落買回
    div_enabled: bool = True
    div_high: int = 60                          # 費半收盤創 60 日新高
    div_rsi: float = 70.0                       # 且 RSI(14) ≥ 70
    div_gap: float = 5.0                        # 但比前高 RSI（3 天前往回 40 天的最高）低 5 以上 -> 背離
    div_lookback: int = 40
    div_cut: float = 0.10                       # 每次調節規則部位 10%
    div_floor: float = 0.50                     # 最多調到 50%
    div_buyback: float = 0.08                   # 費半收盤 ≤ 最後一次調節價 × (1 - 8%) -> 全部買回
    # B. 00685L：訊號摸底（加在跌幅分批承接之上）
    sig_enabled: bool = True
    sig_dd: float = 0.15                        # 加權距 52 週高點跌 ≥ 15%
    sig_rsi: float = 35.0                       # 且 RSI(14) ≤ 35
    sig_size: float = 0.05                      # 每次 5%
    sig_max: int = 3                            # 每段空頭最多 3 次
    sig_step: float = 0.05                      # 每次要比上一次買進的收盤再低 5% 以上
    # C. 00685L：W 底右側（回測不破低點、收盤站上頸線）
    wb_enabled: bool = True
    wb_size: float = 0.10                       # 每段空頭一次 10%（要先出現訊號摸底）
    wb_window: int = 40                         # 摸底訊號後開始找 W 底（最多 40+20 個交易日）
    # D. 00685L：高檔調節（選用，持股最低 95%）
    top_enabled: bool = False
    top_rsi: float = 65.0                       # 前一天 RSI ≥ 65 且創 20 日新高
    top_drop: float = 0.005                     # 今天收盤跌 ≥ 0.5%
    top_cut: float = 0.05                       # 調節 5%
    top_floor: float = 0.95                     # 最低 95%
    swing_cooldown: int = 10                    # 同一種訊號至少間隔 10 個交易日
    # ---- v3.2：SOXL 盤整調節（關閉=v3.1） ----
    # E. 費半多頭中，200 日線走平（盤整）-> SOXL 調節；200 日線重新上揚 -> 買回
    flat_enabled: bool = True
    flat_k: int = 40                            # 看 200 日線近 40 個交易日的漲跌幅（均線斜率）
    flat_slope: float = 0.02                    # 漲跌幅在 ±2% 以內=走平（盤整）；≥ +2%=重新上揚 -> 買回
    flat_grace: int = 40                        # 翻多滿 40 個交易日後才開始判斷（剛翻多時均線還在轉折）
    flat_keep: float = 0.0                      # 盤整時保留規則部位的比例：0=積極版（預設）、0.5=溫和版
    # ---- v3.3：美股 MU/MUU（muu_share=0 且 mu_sell="hold"=v3.2） ----
    # F. MUU：費半多頭 且 美光多頭（美光收盤 vs 150 日線 ±4%）-> MUU 佔交易資金 muu_share，SOXL 用剩下的額度
    mu_ma: int = 150
    mu_band: float = 0.04
    muu_share: float = 0.5                      # 0=不用 MUU (=v3.2)、0.33=溫和、0.5=預設
    # G. MU (RSU/ESPP，只賣不買)：趨勢+過熱賣出，賣的錢轉入交易資金
    mu_sell: str = "trend"                      # "trend" 趨勢+過熱（預設）/"vest" vest 後立即賣/"hold" 不賣（只供比較）
    mu_top_ma: int = 60
    mu_top: float = 0.30                        # 美光收盤高於 60 日線 30% 以上（過熱）-> 賣 1/3
    mu_top_cut: float = 1 / 3
    mu_top_cooldown: int = 20                   # 兩次過熱賣出至少隔 20 個交易日
    # 微台避險
    hedge_mode: str = "confirm"                 # "confirm" 確認空頭型 / "crash" 崩跌型 / "off"
    hedge_lots: int = 1                         # 放空幾口（畫面上的建議；v3.4 由 my_plan.HEDGE_LOTS 決定）
    hedge_ratio: float = 0.5                    # 回測假設：空單名目 ÷ 台股資金
    confirm_ma: int = 60                        # 季線
    confirm_days: int = 3                       # 連續幾天收在季線下才算確認
    crash_vol: float = 0.45                     # 崩跌型：費半20日波動 > 45%
    crash_ma: int = 50                          # 崩跌型：且費半 < 50 日線
    # 執行與成本
    rebalance_gap: float = 0.15                 # 實際佔比與目標差距 > 15 個百分點才調整（訊號日一律調整）
    lag: int = 1                                # 收盤後出訊號、下一個交易日執行
    cost_00685l: float = 0.002
    cost_soxl: float = 0.0015
    cost_muu: float = 0.0015
    cost_mu: float = 0.001
    drift_00685l: float = -0.02                 # 模擬 2 倍 ETF 每年額外成本（上市前才用到）
    soxl_fee: float = 0.012                     # 模擬 3 倍 ETF 每年費用（另加 2×短期利率）
    muu_fee: float = 0.12                       # 模擬 MUU (2024-10 上市前)：2 倍美光 - (短期利率+12%) /年；2026 年實測
    cost_fut: float = 0.0002                    # 微台單邊成本（佔名目）
    roll_fut: float = 0.0004                    # 每月轉倉成本（佔名目）
    div_tw: float = 0.035                       # 台股殖利率：放空期貨要付的除息貼水
    rf_tw: float = 0.01                         # 台幣短期利率：放空期貨可賺回


V33_OFF = dict(muu_share=0.0, mu_sell="hold")                       # 不用 MUU、MU 不賣 = v3.2
V32_OFF = dict(flat_enabled=False)                                  # 關掉 v3.2 盤整調節 = v3.1
V31_OFF = dict(div_enabled=False, sig_enabled=False, wb_enabled=False, top_enabled=False, **V32_OFF)  # 再關掉 v3.1 新規則 = v3
CORE_PARAMS = dict(left_enabled=False, right_enabled=False, trim_enabled=False, hedge_mode="off", **V31_OFF)
V33_PREV = dict(soxl_vol_target=0.20, right_enabled=False)          # v3.3 你原本的設定（穩健 20%、SOXL 不分批），回測比較用
DATA_START = "2004-01-01"
TICKERS = {"sox": "^SOX", "twii": "^TWII", "vix": "^VIX", "irx": "^IRX",
           "soxl": "SOXL", "1685": "00685L.TW", "vix3m": "^VIX3M", "mu": "MU", "muu": "MUU"}
REQUIRED = ("sox", "twii")
RISK_LEVELS = {"保守 (15%)": 0.15, "穩健 (20%)": 0.20, "標準 (25%)": 0.25, "積極 (30%)": 0.30}
HEDGE_MODES = {"confirm": "確認空頭型（推薦）", "crash": "崩跌型（v2.2 舊版）", "off": "不使用微台避險"}
TMF_MULTIPLIER = 10                                                 # 微型臺指期貨：每點 10 元
WINDOW_YEARS = (3, 5, 10, 15, 20)


class DataError(RuntimeError):
    pass


# --------------------------------------------------------------------------- 時間（測試時可替換）
def _now(tz: str) -> dt.datetime:
    if ZoneInfo is None:
        return dt.datetime.utcnow()
    return dt.datetime.now(ZoneInfo(tz))


def _in_tz(now: dt.datetime | None, tz: str) -> dt.datetime:
    if now is None:
        return _now(tz)
    if now.tzinfo is not None and ZoneInfo is not None:
        return now.astimezone(ZoneInfo(tz))
    return now


# --------------------------------------------------------------------------- 資料
def fetch_history(ticker: str, start: str = DATA_START, min_len: int = 260) -> pd.DataFrame:
    """用 yfinance 抓日K（已還原分割/配息）。失敗就丟 DataError，絕不默默回傳空值。"""
    import yfinance as yf
    try:
        df = yf.Ticker(ticker).history(start=start, auto_adjust=True)
    except Exception as e:  # 網路、被擋、代號錯
        raise DataError(f"{ticker} 下載失敗：{e}") from e
    if df is None or df.empty or "Close" not in df:
        raise DataError(f"{ticker} 沒有資料")
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")]
    close = pd.to_numeric(df["Close"], errors="coerce")
    df = df[close.notna() & (close > 0)]
    if len(df) < min_len:
        raise DataError(f"{ticker} 資料太短（{len(df)} 筆）")
    return df


def fetch_all(start: str = DATA_START, required=REQUIRED) -> tuple[dict, dict]:
    """回傳（資料 dict, 錯誤 dict）。必要資料（費半、加權）抓不到時丟 DataError。"""
    data, errors = {}, {}
    for key, tk in TICKERS.items():
        try:
            df = fetch_history(tk, start, min_len=260 if key in ("sox", "twii") else 2)
            data[key] = df["Close"].astype(float).rename(tk)
            if key == "soxl" and "Volume" in df:
                data["soxl_volume"] = pd.to_numeric(df["Volume"], errors="coerce").rename("SOXL volume")
        except DataError as e:
            errors[key] = str(e)
    missing = [k for k in required if k not in data]
    if missing:
        raise DataError("必要資料抓取失敗：" + "；".join(errors.get(k, k) for k in missing))
    return data, errors


def split_live_bar(s: pd.Series | None, market: str, now: dt.datetime | None = None):
    """若最後一根K棒是「今天且還沒收盤」，拆成 (已收盤序列, 盤中K棒[1 筆 Series] 或 None)。"""
    if s is None or s.empty:
        return s, None
    tz = "Asia/Taipei" if market == "tw" else "America/New_York"
    close_t = dt.time(13, 35) if market == "tw" else dt.time(16, 5)
    now = _in_tz(now, tz)
    last_day = s.index[-1].date()
    if (last_day == now.date() and now.time() < close_t) or last_day > now.date():
        return s.iloc[:-1], s.iloc[-1:]
    return s, None


def last_final_us_date(now: dt.datetime | None = None) -> pd.Timestamp:
    """最近一個「美股收盤已確定」的日期（紐約時間 16:05 以後算當天，週末與假日也適用）。
    台股 d 日的訊號要用到美股 d 日收盤（或確定美股當天休市），所以要等到這個時間之後才算正式訊號。"""
    ny = _in_tz(now, "America/New_York")
    d = ny.date() if ny.time() >= dt.time(16, 5) else ny.date() - dt.timedelta(days=1)
    return pd.Timestamp(d)


# --------------------------------------------------------------------------- 指標
def hysteresis_state(close: pd.Series, ma_len: int, band: float) -> pd.DataFrame:
    ma = close.rolling(ma_len).mean()
    upper, lower = ma * (1 + band), ma * (1 - band)
    c, u, lo = close.to_numpy(float), upper.to_numpy(float), lower.to_numpy(float)
    state = np.zeros(len(c), dtype=int)
    s = 0
    for i in range(len(c)):
        if np.isnan(u[i]):
            s = 0
        elif s == 0 and c[i] > u[i]:
            s = 1
        elif s == 1 and c[i] < lo[i]:
            s = 0
        state[i] = s
    return pd.DataFrame({"close": close, "ma": ma, "upper": upper, "lower": lower, "state": state},
                        index=close.index)


def realized_vol(close: pd.Series, n: int = 20) -> pd.Series:
    return close.pct_change().rolling(n).std() * np.sqrt(252)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def align_to(series: pd.Series, index: pd.DatetimeIndex, fill=0.0) -> pd.Series:
    """把 A 市場日期的序列對到 B 市場日期（用 B 日當天或之前最近一筆；沒有偷看未來）。"""
    out = series.reindex(series.index.union(index)).ffill().reindex(index)
    return out.fillna(fill) if fill is not None else out


def consecutive_true(b: pd.Series) -> pd.Series:
    b = b.astype(bool)
    return b.astype(int).groupby((~b).cumsum()).cumsum()


# --------------------------------------------------------------------------- v3.1 波段訊號（只用收盤價，即時與回測共用）
def events(cond: pd.Series, cooldown: int) -> pd.Series:
    """把「每天成立的條件」變成「事件」：條件成立、且距上一次事件至少 cooldown 個交易日。"""
    a = cond.fillna(False).astype(bool).to_numpy()
    out = np.zeros(len(a), dtype=bool)
    last = -10 ** 9
    for i in range(len(a)):
        if a[i] and i - last >= cooldown:
            out[i] = True
            last = i
    return pd.Series(out, index=cond.index)


def w_bottom(close: pd.Series, bot: pd.Series, window: int = 40) -> pd.DataFrame:
    """W 底右側：摸底事件後，記錄最低收盤 L 與反彈最高收盤（頸線）；之後出現回測（收盤比前一天低、且低於頸線）
    但沒有跌破 L，再收盤站上頸線且 > L × 1.03 -> 成立。跌破 L 就重新計算；摸底事件後 window+20 天內沒成立就作廢。
    回傳 sig（成立日）與 armed/low/neck/pulled（每天的狀態，畫面顯示用）。"""
    c = close.to_numpy(float)
    be = bot.reindex(close.index, fill_value=False).to_numpy(bool)
    n = len(c)
    sig, arm, pulled = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    low, neck_a = np.full(n, np.nan), np.full(n, np.nan)
    armed, L, iL, neck, pull = -1, np.nan, -1, None, False
    for i in range(n):
        if be[i]:
            armed, L, iL, neck, pull = i, c[i], i, None, False
        if armed >= 0:
            if i - armed > window + 20:
                armed = -1
            elif c[i] < L:
                L, iL, neck, pull = c[i], i, None, False
            else:
                if neck is None or (c[i] > neck and not pull):
                    neck = c[i] if neck is None else max(neck, c[i])
                if i > iL and c[i] < c[i - 1] and neck is not None and c[i] < neck:
                    pull = True
                if pull and c[i] > neck and c[i] > L * 1.03:
                    sig[i] = True
                    armed = -1
        if armed >= 0:
            arm[i], low[i], pulled[i] = True, L, pull
            neck_a[i] = neck if neck is not None else np.nan
    return pd.DataFrame({"sig": sig, "armed": arm, "low": low, "neck": neck_a, "pulled": pulled}, index=close.index)


def tw_swing_signals(tw: pd.Series, p: "Params") -> pd.DataFrame:
    """00685L 的 v3.1 訊號（都看加權指數收盤）：訊號摸底、W 底右側、選用的高檔調節。"""
    r = rsi(tw)
    hi = tw.rolling(p.high_window, min_periods=60).max()
    bot = events((tw / hi - 1 <= -p.sig_dd) & (r <= p.sig_rsi), p.swing_cooldown)
    wb = w_bottom(tw, bot, p.wb_window)
    hi20 = tw >= tw.rolling(20).max() - 1e-9
    hot_y = (r.shift(1) >= p.top_rsi) & hi20.shift(1, fill_value=False)
    top = events(hot_y & (tw.pct_change() <= -p.top_drop), p.swing_cooldown)
    return pd.DataFrame({"rsi": r, "bot_ev": bot, "wb_ev": wb["sig"], "wb_armed": wb["armed"], "wb_low": wb["low"],
                         "wb_neck": wb["neck"], "wb_pulled": wb["pulled"], "top_ev": top}, index=tw.index)


def sox_div_signal(sox: pd.Series, p: "Params") -> pd.DataFrame:
    """SOXL 的 v3.1 訊號：RSI 背離（費半收盤創 60 日新高、RSI ≥ 70，但比前高 RSI 低 div_gap 以上）。"""
    r = rsi(sox)
    prev = r.shift(3).rolling(p.div_lookback).max()
    hi = sox.rolling(p.div_high).max()
    cond = (sox >= hi - 1e-9) & (r >= p.div_rsi) & (r <= prev - p.div_gap)
    return pd.DataFrame({"rsi": r, "rsi_prev": prev, "hi_div": hi, "div_ev": events(cond, p.swing_cooldown)},
                        index=sox.index)


# --------------------------------------------------------------------------- 規則（即時與回測共用）
def position_path(state: pd.Series, close: pd.Series, vix: pd.Series | None, levels, p: Params,
                  hot_hi: float, hot_lo: float, valid: pd.Series | None = None,
                  swing: dict | None = None) -> pd.DataFrame:
    """逐日算出「規則部位」（0~1，SOXL 之後再乘波動調整）與事件代碼。
    事件：bull 翻多、bear 翻空、left1~3 低檔承接第幾批、fill 右側補滿、hot 過熱、cool 過熱解除；
    v3.1：top 高檔/背離調節、buyback 回落買回、refill 多頭時低檔訊號補回、sig1~3 訊號摸底、wb W 底右側。
    swing (v3.1，選用)：top（調節事件）、cut、floor、pull（回落買回幅度，None=不用）、
    bot（摸底事件）、bot_size、bot_max、bot_step、right（W 底事件）、right_size。"""
    n = len(close)
    sw = swing or {}
    T, B, R = sw.get("top"), sw.get("bot"), sw.get("right")
    cut, floor, pull = sw.get("cut", 0.0), sw.get("floor", 1.0), sw.get("pull")
    bsz, bmax, bstep, rsz = sw.get("bot_size", 0.0), sw.get("bot_max", 0), sw.get("bot_step", 0.0), sw.get("right_size", 0.0)
    cl = close.to_numpy(float)
    swing_a, tpx_a, sig_a, last_a = np.ones(n), np.full(n, np.nan), np.zeros(n), np.full(n, np.nan)
    nsig_a, nbot_a, wbd_a = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
    sw_w, tpx, sig, nsig, nbot, lastbuy, wbd = 1.0, np.nan, 0.0, 0, 0, np.nan, False
    st = state.reindex(close.index).fillna(0).astype(int).to_numpy()
    hi = close.rolling(p.high_window, min_periods=60).max()
    dd = (close / hi - 1).to_numpy(float)
    bias = (close / close.rolling(p.trim_ma).mean() - 1).to_numpy(float)
    brk_high = close.rolling(p.right_breakout).max().shift(1)
    brk = (close > brk_high).to_numpy(bool)
    vx = vix.reindex(close.index).to_numpy(float) if vix is not None else np.full(n, np.nan)
    ok = valid.astype(bool).reindex(close.index, fill_value=False).to_numpy(bool) if valid is not None \
        else np.ones(n, dtype=bool)
    raw, base_a, left_a = np.zeros(n), np.zeros(n), np.zeros(n)
    hot_a = np.zeros(n, dtype=bool)
    ev = [""] * n
    base = left = 0.0
    hot = False
    prev = 0
    for i in range(n):
        s, e = st[i], []
        if s == 1 and prev == 0:                                # 翻多：一次補滿（或右側分批先買一半）
            base = max(p.right_first, min(1.0, left + sig)) if p.right_enabled else 1.0
            left, hot = 0.0, False
            sw_w, tpx, sig, nsig, nbot, lastbuy, wbd = 1.0, np.nan, 0.0, 0, 0, np.nan, False
            e.append("bull")
        elif s == 0 and prev == 1:                              # 翻空：出清（承接部位重新開始）
            base, hot = 0.0, False
            sw_w, tpx, sig, nsig, nbot, lastbuy, wbd = 1.0, np.nan, 0.0, 0, 0, np.nan, False
            e.append("bear")
        if s == 1:                                              # v3.1 多頭：調節（摸頭）-> 回落買回 -> 低檔訊號補回
            if T is not None and T[i] and sw_w > floor + 1e-9:
                sw_w, tpx = max(floor, sw_w - cut), cl[i]
                e.append("top")
            if pull is not None and sw_w < 1 - 1e-9 and not np.isnan(tpx) and cl[i] <= tpx * (1 - pull):
                sw_w, tpx = 1.0, np.nan
                e.append("buyback")
            if B is not None and B[i] and bsz > 0 and sw_w < 1 - 1e-9:
                sw_w = min(1.0, sw_w + bsz)
                e.append("refill")
            if R is not None and R[i] and rsz > 0 and sw_w < 1 - 1e-9:
                sw_w = min(1.0, sw_w + rsz)
                e.append("refill")
        elif ok[i]:                                             # v3.1 空頭：訊號摸底（最多 bot_max 次、一次比一次低）-> W 底右側
            if B is not None and B[i]:
                nbot += 1
                if bsz > 0 and nsig < bmax and (np.isnan(lastbuy) or cl[i] <= lastbuy * (1 - bstep)):
                    sig, nsig, lastbuy = sig + bsz, nsig + 1, cl[i]
                    e.append(f"sig{nsig}")
            if R is not None and R[i] and rsz > 0 and not wbd and nbot > 0:
                sig, wbd = sig + rsz, True
                e.append("wb")
        if s == 1 and p.right_enabled and base < 1.0 and brk[i]:
            base = 1.0
            e.append("fill")
        if s == 0 and p.left_enabled and ok[i]:                 # 空頭：跌深分批承接
            k = int(sum(dd[i] <= -lv for lv in levels))
            if p.left_vix and vx[i] >= p.left_vix:              # 黑天鵝 (VIX ≥ 40) 至少第 1 批
                k = max(k, 1)
            new = max(left, min(1.0, k * p.left_size))
            if new > left + 1e-9:
                left = new
                e.append(f"left{int(round(left / p.left_size))}")
        if s == 1 and not np.isnan(bias[i]):                    # 高檔過熱（乖離過大）
            if not hot and bias[i] > hot_hi:
                hot = True
                e.append("hot")
            elif hot and bias[i] < hot_lo:
                hot = False
                e.append("cool")
        if s == 1:
            raw[i] = min(base * (1 - p.trim_cut) if (p.trim_enabled and hot) else base, sw_w)
        else:
            raw[i] = min(1.0, max(base, left) + sig)
        base_a[i], left_a[i], hot_a[i], ev[i] = base, left, hot, ",".join(e)
        swing_a[i], tpx_a[i], sig_a[i], last_a[i] = sw_w, tpx, sig, lastbuy
        nsig_a[i], nbot_a[i], wbd_a[i] = nsig, nbot, wbd
        prev = s
    return pd.DataFrame({"raw": raw, "base": base_a, "left": left_a, "hot": hot_a, "dd": dd, "hi": hi,
                         "bias": bias, "brk_high": brk_high, "ev": ev, "swing": swing_a, "trim_px": tpx_a,
                         "sig": sig_a, "nsig": nsig_a, "nbot": nbot_a, "last_sig": last_a, "wb_done": wbd_a},
                        index=close.index)


def confirm_machine(off: pd.Series, below: pd.Series, above: pd.Series, days: int) -> pd.Series:
    """確認空頭型避險：『費半空頭 且 加權收在季線下』連續 days 天 -> 放空；『加權站回季線 或 費半翻多』-> 平倉。"""
    ent = (off & below).astype(float)
    e = ent.rolling(days).sum().fillna(0).to_numpy() >= days
    x = (above | ~off).to_numpy(bool)
    out = np.zeros(len(e), dtype=int)
    on = False
    for i in range(len(e)):
        if not on:
            if e[i]:
                on = True
        elif x[i]:
            on = False
        out[i] = int(on)
    return pd.Series(out, index=off.index)


def flat_overlay(state: pd.Series, slope: pd.Series, p: Params) -> pd.DataFrame:
    """v3.2 SOXL 盤整調節：費半多頭滿 flat_grace 個交易日後，200 日線近 flat_k 日漲跌在 ±flat_slope 以內（走平）
    -> 規則部位乘 flat_keep（0=積極版）；200 日線 flat_k 日漲幅 ≥ +flat_slope（重新上揚）-> 恢復 100%。
    翻多、翻空時重設。事件：flat 盤整調節、maup 均線重新上揚買回。bull_days=翻多後第幾個交易日（翻多當天 0）。"""
    st = state.fillna(0).astype(int).to_numpy()
    sl = slope.to_numpy(float)
    with np.errstate(invalid="ignore"):
        fl = np.abs(sl) < p.flat_slope
        up = sl >= p.flat_slope
    on = bool(p.flat_enabled) and p.flat_keep < 1 - 1e-9
    n = len(st)
    m, days, ev = np.ones(n), np.zeros(n, dtype=int), [""] * n
    cur, since, prev = 1.0, 10 ** 9, 0
    for i in range(n):
        s = st[i]
        if s == 1 and prev == 0:
            since, cur = 0, 1.0
        if s == 1:
            days[i] = since
            if on and cur >= 1.0 and fl[i] and since >= p.flat_grace:
                cur = p.flat_keep
                ev[i] = "flat"
            elif on and cur < 1.0 and up[i]:
                cur = 1.0
                ev[i] = "maup"
            since += 1
        else:
            cur = 1.0
        m[i], prev = cur, s
    return pd.DataFrame({"flat_m": m, "bull_days": days, "flat_ev": ev}, index=state.index)


def flat_trigger_close(us: pd.DataFrame, p: Params, ratio: float) -> float:
    """估算『下一個交易日費半收盤』要多少，200 日線近 flat_k 日的漲跌幅才會剛好等於 ratio。
    明天的 200 日線 = 今天的 200 日線 + (明天收盤 - 明天移出計算的那根收盤) ÷ 200。收盤高於此價 -> 漲跌幅 > ratio。"""
    c, ma = us["close"].to_numpy(float), us["ma"].to_numpy(float)
    n, L, k = len(c), int(p.regime_ma), int(p.flat_k)
    if n < L + k or np.isnan(ma[-1]) or np.isnan(ma[n - k]):
        return np.nan
    return float(L * (ma[n - k] * (1 + ratio) - ma[-1]) + c[n - L])


def flat_eta(us: pd.DataFrame, p: Params, want_up: bool, horizon: int = 250):
    """假設費半之後每天都收在今天的價位，估算再過幾個交易日：want_up=True -> 200 日線近 flat_k 日漲幅 ≥ +flat_slope (買回)；
    want_up=False -> 漲跌幅跌進 ±flat_slope 內 (盤整調節)。horizon 個交易日內不會發生 -> None。"""
    c = us["close"].to_numpy(float)
    L, k, n = int(p.regime_ma), int(p.flat_k), len(c)
    if n < L + k or np.isnan(c[-1]):
        return None
    ext = np.concatenate([c, np.full(horizon, c[-1])])
    cs = np.concatenate([[0.0], np.cumsum(ext)])
    ma = (cs[L:] - cs[:-L]) / L                           # ma[j] = 第 j+L-1 天的 200 日線
    for h in range(1, horizon + 1):
        t = n - 1 + h
        sl = ma[t - L + 1] / ma[t - k - L + 1] - 1
        if (want_up and sl >= p.flat_slope) or (not want_up and abs(sl) < p.flat_slope):
            return h
    return None


def _eta_txt(eta, what: str, horizon: int = 250) -> str:
    return (f"若費半之後都收在今天的價位，約 {eta} 個交易日後{what}" if eta is not None
            else f"若費半一直停在今天的價位，{horizon} 個交易日內都不會{what}")


def mu_top_events(close: pd.Series, p: Params) -> pd.Series:
    """v3.3 MU 過熱：收盤高於 60 日線 30% 以上 -> 賣 1/3（兩次至少隔 mu_top_cooldown 個交易日）。"""
    c = close.to_numpy(float)
    ma = close.rolling(p.mu_top_ma).mean().to_numpy(float)
    out, last = np.zeros(len(c), dtype=bool), -10 ** 9
    for i in range(len(c)):
        if not np.isnan(ma[i]) and c[i] > ma[i] * (1 + p.mu_top) and i - last >= p.mu_top_cooldown:
            out[i], last = True, i
    return pd.Series(out, index=close.index)


def build_mu(mu: pd.Series | None, us: pd.DataFrame, p: Params) -> pd.DataFrame | None:
    """v3.3（美股日期）：美光多空（收盤 vs 150 日線 ±4%）、MUU 目標佔比、SOXL 額度、MU (RSU/ESPP) 賣出狀態與事件。
    事件：muuon/muuoff MUU 開始/停止持有；musell MU 轉為賣出狀態（全部賣出、之後 vest 直接賣）；muhold 恢復持有；
    mutop 美光過熱賣 1/3。沒有美光資料（或太短）時回傳 None：畫面只顯示 SOXL，等於 v3.2。"""
    if mu is None or len(mu.dropna()) < p.mu_ma + 5:
        return None
    m = align_to(mu.dropna(), us.index, fill=None)
    if m.notna().sum() < p.mu_ma + 5:
        return None
    df = hysteresis_state(m, p.mu_ma, p.mu_band)
    sx = us["state"].fillna(0).astype(int)
    both = ((df["state"] == 1) & (sx == 1)).astype(int)
    df["sox_state"] = sx
    df["both"] = both
    df["w_muu"] = both * float(p.muu_share)
    df["share_soxl"] = 1.0 - df["w_muu"]
    df["ma_top"] = m.rolling(p.mu_top_ma).mean()
    df["bias_top"] = m / df["ma_top"] - 1
    df["vol"] = realized_vol(m, 20)
    if p.mu_sell == "vest":
        sell = pd.Series(1, index=df.index)
    elif p.mu_sell == "hold":
        sell = pd.Series(0, index=df.index)
    else:                                                   # 趨勢+過熱：費半或美光任一空頭 -> 賣出狀態
        sell = (1 - both).astype(int)
    df["mu_sell"] = sell
    top = mu_top_events(m, p) if p.mu_sell == "trend" else pd.Series(False, index=df.index)
    df["mu_top"] = top & (sell == 0)
    b, s_, t = both.to_numpy(), sell.to_numpy(), df["mu_top"].to_numpy(bool)
    ev = []
    for i in range(len(df)):
        e = []
        if i > 0 and p.muu_share > 0 and b[i] != b[i - 1]:
            e.append("muuon" if b[i] else "muuoff")
        if i > 0 and p.mu_sell == "trend" and s_[i] != s_[i - 1]:
            e.append("musell" if s_[i] else "muhold")
        if t[i]:
            e.append("mutop")
        ev.append(",".join(e))
    df["ev"] = ev
    return df


def apply_muu(us: pd.DataFrame, mu: pd.DataFrame | None) -> pd.DataFrame:
    """v3.3：SOXL 目標 = 規則部位 × 波動調整 × SOXL 額度（費半與美光都多頭時 1 - MUU 佔比，其他時候 100%）。"""
    us = us.copy()
    share = mu["share_soxl"].reindex(us.index).fillna(1.0) if mu is not None else pd.Series(1.0, index=us.index)
    us["share"] = share
    us["w_soxl"] = us["raw"] * us["scale"] * share
    return us


def build_us(sox: pd.Series, vix: pd.Series | None, p: Params) -> pd.DataFrame:
    """美股日期：費半多空、波動、SOXL 目標佔比、崩跌型避險條件。"""
    df = hysteresis_state(sox, p.regime_ma, p.regime_band)
    df["vol"] = realized_vol(sox, p.vol_window)
    df["scale"] = (p.soxl_vol_target / df["vol"]).clip(upper=1.0).fillna(0.0)
    vx = align_to(vix, sox.index, fill=None) if vix is not None else pd.Series(np.nan, index=sox.index)
    dv = sox_div_signal(sox, p)
    swing = dict(top=dv["div_ev"].to_numpy(), cut=p.div_cut, floor=p.div_floor, pull=p.div_buyback) \
        if p.div_enabled else None
    path = position_path(df["state"], sox, vx, p.left_levels_sox, p, p.trim_hi_sox, p.trim_lo_sox,
                         valid=df["ma"].notna(), swing=swing)
    df = df.join(path).join(dv)
    df["ma_slope"] = df["ma"] / df["ma"].shift(p.flat_k) - 1        # v3.2：200 日線近 flat_k 日漲跌幅（均線斜率）
    df = df.join(flat_overlay(df["state"], df["ma_slope"], p))
    if p.flat_enabled:                                              # 多頭時規則部位 × 盤整倍數（0=積極版）
        df["raw"] = np.where(df["state"] == 1, df["raw"] * df["flat_m"], df["raw"])
    df["ev"] = [",".join(x for x in (a, b) if x) for a, b in zip(df["ev"], df["flat_ev"])]
    df["w_soxl"] = df["raw"] * df["scale"]
    df["vix"] = vx
    df["ma_crash"] = sox.rolling(p.crash_ma).mean()
    df["crash"] = ((df["vol"] > p.crash_vol) & (sox < df["ma_crash"])).astype(int)
    return df


def build_tw(tw: pd.Series, us: pd.DataFrame, vix: pd.Series | None, p: Params) -> pd.DataFrame:
    """台股日期：00685L 目標佔比（多空看費半、承接看加權）、微台避險訊號。"""
    idx = tw.index
    state = align_to(us["state"].astype(float), idx).round().astype(int)
    valid = align_to(us["ma"].notna().astype(float), idx).astype(bool)
    vx = align_to(vix, idx, fill=None) if vix is not None else pd.Series(np.nan, index=idx)
    sg = tw_swing_signals(tw, p)
    swing = None
    if p.sig_enabled or p.wb_enabled or p.top_enabled:
        swing = dict(top=sg["top_ev"].to_numpy() if p.top_enabled else None, cut=p.top_cut, floor=p.top_floor,
                     pull=None, bot=sg["bot_ev"].to_numpy(), bot_size=p.sig_size if p.sig_enabled else 0.0,
                     bot_max=p.sig_max, bot_step=p.sig_step,
                     right=sg["wb_ev"].to_numpy() if p.wb_enabled else None, right_size=p.wb_size)
    path = position_path(state, tw, vx, p.left_levels_tw, replace(p, right_enabled=False), p.trim_hi_tw, p.trim_lo_tw,
                         valid=valid, swing=swing)                    # v3.4：右側分批只用在 SOXL
    df = pd.DataFrame({"close": tw, "state": state, "valid": valid, "vix": vx}, index=idx).join(path).join(sg)
    df["w_00685l"] = df["raw"]
    ma = tw.rolling(p.confirm_ma).mean()
    off = (state == 0) & valid
    below, above = tw < ma, tw > ma
    df["ma_h"] = ma
    df["below_days"] = consecutive_true(below)
    df["confirm"] = confirm_machine(off, below, above, p.confirm_days)
    crash = align_to(us["crash"].astype(float), idx).round().astype(int)
    df["crash"] = ((crash == 1) & (df["w_00685l"] > 0)).astype(int)
    if p.hedge_mode == "confirm":
        df["hedge_on"] = df["confirm"]
    elif p.hedge_mode == "crash":
        df["hedge_on"] = df["crash"]
    else:
        df["hedge_on"] = 0
    return df


def target_changed(raw: pd.Series) -> pd.Series:
    """規則部位有變（翻多空、承接、補滿、調節）的日子：照建議操作者一定要動作，不受 15 個百分點門檻限制。"""
    return raw.diff().abs().fillna(0) > 1e-9


# --------------------------------------------------------------------------- 槓桿 ETF 與期貨報酬
def leveraged_returns(index_close: pd.Series, L: float, annual_drift) -> pd.Series:
    r = index_close.pct_change()
    if np.isscalar(annual_drift):
        d = annual_drift / 252
    else:
        d = annual_drift.reindex(r.index).ffill().bfill() / 252
    return (L * r + d).clip(lower=-0.95)


def etf_returns(index_close: pd.Series, etf_close: pd.Series | None, L: float, annual_drift) -> pd.Series:
    """ETF 上市後用真實價格報酬，上市前用槓桿公式模擬。"""
    sim = leveraged_returns(index_close, L, annual_drift)
    if etf_close is None or len(etf_close) < 2:
        return sim
    real = etf_close.pct_change().reindex(sim.index)
    out = sim.copy()
    mask = (sim.index >= etf_close.index[1]) & real.notna().to_numpy()
    out[mask] = real[mask]
    return out


def soxl_returns(sox_close: pd.Series, soxl_close: pd.Series | None, irx: pd.Series | None, p: Params) -> pd.Series:
    """SOXL 日報酬：上市後用真實價格，上市前用 3 倍費半、扣費用與 2 倍短期利率模擬。"""
    if irx is not None and len(irx):
        rf = (irx / 100).reindex(irx.index.union(sox_close.index)).ffill().reindex(sox_close.index).bfill()
    else:
        rf = pd.Series(0.02, index=sox_close.index)
    return etf_returns(sox_close, soxl_close, 3, -(2 * rf + p.soxl_fee))


def muu_returns(mu_close: pd.Series, muu_close: pd.Series | None, irx: pd.Series | None, p: Params,
                index: pd.DatetimeIndex) -> pd.Series:
    """MUU 日報酬（美股日期）：上市後用真實價格；上市前用 2 倍美光、扣短期利率與每年 muu_fee 模擬。"""
    mu = align_to(mu_close.dropna(), index, fill=None)
    if irx is not None and len(irx):
        rf = (irx / 100).reindex(irx.index.union(index)).ffill().reindex(index).bfill()
    else:
        rf = pd.Series(0.02, index=index)
    real = None
    if muu_close is not None and len(muu_close.dropna()) > 1:
        real = muu_close.dropna()
        real = real[real.index.isin(index)]
    return etf_returns(mu, real, 2, -(rf + p.muu_fee))


def futures_returns(tw_close: pd.Series, p: Params) -> pd.Series:
    """微台多單日報酬 ≈ 加權日報酬 + (殖利率 - 台幣利率)/252。放空的損益就是它的負值。"""
    return tw_close.pct_change() + (p.div_tw - p.rf_tw) / 252


# --------------------------------------------------------------------------- 回測
def backtest(target: pd.Series, etf_ret: pd.Series, cost: float, lag: int = 1,
             rebalance_gap: float = 0.15, hedge: pd.Series | None = None,
             fut_ret: pd.Series | None = None, cost_fut: float = 0.0002,
             roll_fut: float = 0.0004, force: pd.Series | None = None) -> pd.DataFrame:
    """target：當天收盤後決定的 ETF 目標佔比；lag 天後收盤成交。
    force（選用）：訊號日（規則部位有變）一律調整到目標，不受 rebalance_gap 限制。
    hedge（選用）：微台空單名目 ÷ 資金；fut_ret：期貨多單日報酬。"""
    idx = etf_ret.index
    n = len(idx)
    tg = target.reindex(idx).ffill().fillna(0.0).to_numpy(float)
    r = etf_ret.fillna(0.0).to_numpy(float)
    fc = force.astype(bool).reindex(idx, fill_value=False).to_numpy(bool) if force is not None else np.zeros(n, bool)
    use_h = hedge is not None and fut_ret is not None
    hg = hedge.reindex(idx).ffill().fillna(0.0).to_numpy(float) if use_h else np.zeros(n)
    f = fut_ret.reindex(idx).fillna(0.0).to_numpy(float) if use_h else np.zeros(n)
    mon = idx.month
    E, C, H, last_t, last_h = 0.0, 1.0, 0.0, 0.0, 0.0
    eq, pos, trade = np.empty(n), np.empty(n), np.zeros(n)
    hpos, hpnl, peod = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        V0 = E + C
        pos[i] = E / V0 if V0 > 0 else 0.0
        hpos[i] = H / V0 if V0 > 0 else 0.0
        E *= 1 + r[i]
        if H > 0:                                           # 空單損益（期貨每日結算）
            pnl = -H * f[i]
            C += pnl
            hpnl[i] = pnl / V0 if V0 > 0 else 0.0
            H *= 1 + f[i]
            if i > 0 and mon[i] != mon[i - 1]:              # 每月轉倉
                C -= H * roll_fut
        V = E + C
        j = i - lag
        t = tg[j] if j >= 0 else 0.0
        fz = bool(fc[j]) if j >= 0 else False
        cur = E / V if V > 0 else 0.0
        if abs(t - last_t) > 1e-9 and (abs(t - cur) > rebalance_gap or t == 0 or last_t == 0 or fz):
            tv = t * V - E
            E += tv
            C -= tv + abs(tv) * cost
            last_t = t
            trade[i] = tv / V if V else 0
        elif abs(t - cur) > rebalance_gap:
            tv = t * V - E
            E += tv
            C -= tv + abs(tv) * cost
            trade[i] = tv / V if V else 0
        if use_h:
            th = hg[j] if j >= 0 else 0.0
            V = E + C
            ch = H / V if V > 0 else 0.0
            if abs(th - last_h) > 1e-9 or (th > 0 and abs(ch - th) > rebalance_gap):
                dH = th * V - H
                C -= abs(dH) * cost_fut
                H = th * V
                last_h = th
        eq[i] = E + C
        peod[i] = E / eq[i] if eq[i] > 0 else 0.0           # 當天收盤、調整後的 ETF 佔比
    out = pd.DataFrame({"equity": eq, "pos": pos, "trade": trade, "hedge": hpos, "hedge_pnl": hpnl,
                        "pos_eod": peod}, index=idx)
    out["ret"] = out["equity"].pct_change().fillna(0.0)
    return out


def backtest_us(ta: pd.Series, ra: pd.Series, tb: pd.Series, rb: pd.Series, p: Params,
                force_a: pd.Series | None = None, force_b: pd.Series | None = None,
                mu_ret: pd.Series | None = None, mu_sell: pd.Series | None = None, mu_top: pd.Series | None = None,
                mu0: float = 0.0) -> pd.DataFrame:
    """v3.3 美股：SOXL (A) 與 MUU (B) 共用「交易資金」(A+B+現金)，目標都是佔交易資金的比例；
    每一檔的調整規則與 backtest() 相同（訊號日一律調整、平常差距 > rebalance_gap 才調整）。tb 全為 0 時結果與 backtest() 相同。
    mu0 > 0：一開始另有 mu0 比例的 MU（只賣不買）；mu_sell=賣出狀態（全部賣出、之後也不留），mu_top=過熱賣 mu_top_cut。
    賣 MU 的錢進入交易資金，照當天的 SOXL/MUU 目標配置。"""
    idx = ra.index
    n = len(idx)
    A_t = ta.reindex(idx).ffill().fillna(0.0).to_numpy(float)
    B_t = tb.reindex(idx).ffill().fillna(0.0).to_numpy(float)
    r_a = ra.fillna(0.0).to_numpy(float)
    r_b = rb.fillna(0.0).to_numpy(float)
    fa = force_a.astype(bool).reindex(idx, fill_value=False).to_numpy(bool) if force_a is not None else np.zeros(n, bool)
    fb = force_b.astype(bool).reindex(idx, fill_value=False).to_numpy(bool) if force_b is not None else np.zeros(n, bool)
    use_mu = mu_ret is not None and mu0 > 0
    r_m = mu_ret.reindex(idx).fillna(0.0).to_numpy(float) if use_mu else np.zeros(n)
    ms = mu_sell.reindex(idx).fillna(0).astype(bool).to_numpy() if use_mu and mu_sell is not None else np.zeros(n, bool)
    mt = mu_top.reindex(idx).fillna(False).astype(bool).to_numpy() if use_mu and mu_top is not None else np.zeros(n, bool)
    M, A, B, C = (mu0, 0.0, 0.0, 1.0 - mu0) if use_mu else (0.0, 0.0, 0.0, 1.0)
    la = lb = 0.0
    gap, lag = p.rebalance_gap, p.lag
    eq, pos, pa, pb, pm = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    ea, eb, tra, trb = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        V0 = M + A + B + C
        pos[i] = (M + A + B) / V0 if V0 > 0 else 0.0
        pa[i], pb[i], pm[i] = (A / V0, B / V0, M / V0) if V0 > 0 else (0.0, 0.0, 0.0)
        M *= 1 + r_m[i]
        A *= 1 + r_a[i]
        B *= 1 + r_b[i]
        j = i - lag
        if j >= 0 and M > 0:
            if ms[j]:
                C += M * (1 - p.cost_mu)
                M = 0.0
            elif mt[j]:
                x = M * p.mu_top_cut
                C += x * (1 - p.cost_mu)
                M -= x
        for k in (0, 1):
            S_ = A + B + C
            if S_ <= 0:
                continue
            t = (A_t if k == 0 else B_t)[j] if j >= 0 else 0.0
            fz = bool((fa if k == 0 else fb)[j]) if j >= 0 else False
            E, last, cost = (A, la, p.cost_soxl) if k == 0 else (B, lb, p.cost_muu)
            cur = E / S_
            tv = None
            if abs(t - last) > 1e-9 and (abs(t - cur) > gap or t == 0 or last == 0 or fz):
                tv, last = t * S_ - E, t
            elif abs(t - cur) > gap:
                tv = t * S_ - E
            if tv is not None:
                C -= tv + abs(tv) * cost
                if k == 0:
                    A += tv
                    tra[i] = tv / S_
                else:
                    B += tv
                    trb[i] = tv / S_
            if k == 0:
                la = last
            else:
                lb = last
        S_ = A + B + C
        eq[i] = M + S_
        ea[i], eb[i] = (A / S_, B / S_) if S_ > 0 else (0.0, 0.0)
    out = pd.DataFrame({"equity": eq, "pos": pos, "pos_a": pa, "pos_b": pb, "pos_mu": pm, "pos_eod_a": ea, "pos_eod_b": eb,
                        "trade_a": tra, "trade_b": trb}, index=idx)
    out["ret"] = out["equity"].pct_change().fillna(0.0)
    return out


def trade_list(bt: pd.DataFrame) -> pd.DataFrame:
    """一筆交易＝從開始有部位到完全出清（中間的分批加碼、調整都算同一筆）。"""
    rows, start = [], None
    eq, inpos = bt["equity"].to_numpy(), (bt["pos"] > 1e-6).to_numpy()
    d = bt.index
    for i in range(len(d)):
        if inpos[i] and start is None:
            start = max(i - 1, 0)
        if (not inpos[i]) and start is not None:
            rows.append((d[start], d[i - 1], eq[i - 1] / eq[start] - 1))
            start = None
    if start is not None:
        rows.append((d[start], d[-1], eq[-1] / eq[start] - 1))
    df = pd.DataFrame(rows, columns=["進場日", "出場日", "報酬"])
    if not df.empty and start is not None:
        df.loc[df.index[-1], "出場日"] = pd.NaT               # 仍持有中
    return df


def hedge_list(bt: pd.DataFrame) -> pd.DataFrame:
    """每一段微台空單期間的損益（佔當時台股資金的 %，逐日加總）。"""
    rows, s = [], None
    if "hedge" not in bt:
        return pd.DataFrame(columns=["開始", "結束", "交易日數", "避險損益"])
    on, d, pnl = (bt["hedge"] > 1e-6).to_numpy(), bt.index, bt["hedge_pnl"].to_numpy()
    for i in range(len(d)):
        if on[i] and s is None:
            s = i
        if (not on[i]) and s is not None:
            rows.append((d[s], d[i - 1], i - s, pnl[s:i].sum()))
            s = None
    if s is not None:
        rows.append((d[s], pd.NaT, len(d) - s, pnl[s:].sum()))
    return pd.DataFrame(rows, columns=["開始", "結束", "交易日數", "避險損益"])


def hedge_episodes(sig: pd.Series, tw: pd.Series, p: Params, start=None) -> pd.DataFrame:
    """避險規則本身的每一筆（固定口數的微台空單，與回測、實際操作一致）：
    訊號日收盤後確認 -> 下一個交易日收盤進場；解除訊號 -> 下一個交易日收盤平倉。
    損益 = 1 - 出場價/進場價（佔進場時每口名目，口數固定、不每天調整），
    已扣進出成本、每月轉倉與除息貼水；元/口 = 損益 × 進場時每口名目（加權 × 10 元）。
    還沒平倉的那一筆算到最新收盤，只扣進場成本。"""
    cols = ["訊號日", "進場日", "出場訊號日", "出場日", "進場加權", "出場加權", "交易日數", "加權漲跌",
            "損益", "每口損益(元)"]
    s = sig.fillna(0).astype(float).to_numpy() > 0
    d = sig.index
    c = tw.reindex(d).ffill().to_numpy(float)
    f = futures_returns(tw, p).reindex(d).fillna(0.0).to_numpy(float)
    n, lag = len(d), max(int(p.lag), 0)
    rows, k = [], None
    for i in range(n + 1):
        on = bool(s[i]) if i < n else False
        prev = bool(s[i - 1]) if i > 0 else False
        if on and not prev:
            k = i                                           # 放空訊號日
        if (not on) and prev and k is not None:
            m = i if i < n else None                        # 解除訊號日（None = 還在避險）
            a = k + lag                                     # 進場成交日（訊號隔天收盤）
            if a < n:
                done = m is not None and m + lag < n
                b = m + lag if done else n - 1              # 出場成交日；未平倉 = 最新收盤
                pnl = (1 - np.prod(1 + f[a + 1:b + 1]) - p.cost_fut * (2 if done else 1)
                       - p.roll_fut * ((b - a) // 21))
                rows.append({"訊號日": d[k], "進場日": d[a],
                             "出場訊號日": d[m] if m is not None else pd.NaT,
                             "出場日": d[b] if done else pd.NaT,
                             "進場加權": c[a], "出場加權": c[b], "交易日數": b - a,
                             "加權漲跌": c[b] / c[a] - 1, "損益": pnl,
                             "每口損益(元)": pnl * c[a] * TMF_MULTIPLIER})
            k = None
    ep = pd.DataFrame(rows, columns=cols)
    if start is not None and not ep.empty:
        ep = ep[ep["進場日"] >= pd.Timestamp(start)].reset_index(drop=True)
    return ep


def episode_stats(ep: pd.DataFrame, years: float) -> dict:
    done = ep.dropna(subset=["出場日"]) if not ep.empty else ep
    if done.empty:
        return {}
    pn = done["損益"].to_numpy()
    win = pn > 0
    streak = worst = 0
    for w in win:
        streak = 0 if w else streak + 1
        worst = max(worst, streak)
    loss = -pn[~win].sum()
    return {"次數": len(pn), "每年次數": len(pn) / years if years > 0 else np.nan, "勝率": win.mean(),
            "平均賺": pn[win].mean() if win.any() else np.nan, "平均賠": pn[~win].mean() if (~win).any() else np.nan,
            "獲利因子": pn[win].sum() / loss if loss > 0 else np.nan, "合計": pn.sum(), "最多連虧": worst}


def perf_stats(bt: pd.DataFrame, start=None, end=None) -> dict:
    x = bt.loc[start:end]
    if len(x) < 60:
        return {}
    r = x["ret"]
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    dd = (eq / eq.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    m = (1 + r).resample("ME").prod() - 1
    tl = trade_list(x)
    closed = tl.dropna(subset=["出場日"]) if not tl.empty else tl
    wins = closed["報酬"] > 0 if not closed.empty else pd.Series(dtype=bool)
    gains = closed.loc[wins, "報酬"].sum() if not closed.empty else 0
    losses = -closed.loc[~wins, "報酬"].sum() if not closed.empty else 0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    out = {
        "年化報酬": cagr,
        "最大回撤": dd,
        "報酬/回撤": cagr / abs(dd) if dd < 0 else np.nan,
        "夏普值": r.mean() * 252 / vol if vol > 0 else np.nan,
        "持有比例": x["pos"].mean(),
        "完整交易次數": len(closed),
        "交易勝率": wins.mean() if len(closed) else np.nan,
        "獲利因子": gains / losses if losses > 0 else np.nan,
        "月勝率": (m > 0).mean(),
        "總倍數": eq.iloc[-1],
    }
    if "hedge" in x and (x["hedge"] > 1e-6).any():
        hl = hedge_list(x)
        out.update({"避險次數": len(hl), "避險勝率": (hl["避險損益"] > 0).mean(),
                    "避險損益合計": hl["避險損益"].sum(), "避險天數比例": (x["hedge"] > 1e-6).mean()})
    return out


def window_stats(bt: pd.DataFrame, end=None, years=WINDOW_YEARS, first_valid=None) -> dict:
    """最近 N 年 (3/5/10/15/20) 的績效；資料不夠長的期間回傳 None。"""
    end = pd.Timestamp(end) if end is not None else bt.index[-1]
    out = {}
    for y in years:
        s = end - pd.DateOffset(years=y)
        ok = s >= bt.index[0] and (first_valid is None or s >= first_valid)
        out[y] = perf_stats(bt, s, end) if ok else None
    return out


def bear_markets(close: pd.Series, thr: float = 0.20) -> list:
    """指數從高點跌 ≥20% 的空頭區間（低點反彈 20% 視為結束）。"""
    eps, c, idx = [], close.to_numpy(), close.index
    pk, pk_i, tr, tr_i, down = c[0], 0, c[0], 0, False
    for i in range(1, len(c)):
        if not down:
            if c[i] > pk:
                pk, pk_i = c[i], i
            elif c[i] <= pk * (1 - thr):
                down, tr, tr_i = True, c[i], i
        else:
            if c[i] < tr:
                tr, tr_i = c[i], i
            elif c[i] >= tr * (1 + thr):
                eps.append((idx[pk_i], idx[tr_i], tr / pk - 1))
                down, pk, pk_i = False, c[i], i
    if down:
        eps.append((idx[pk_i], idx[tr_i], tr / pk - 1))
    return eps


# --------------------------------------------------------------------------- 照建議操作時，下一個交易日要不要動作
def next_action(target: pd.Series, ret: pd.Series, cost: float, p: Params,
                force: pd.Series | None = None) -> dict:
    """用與回測完全相同的 backtest()，推算「之前都照建議操作」的人現在的佔比，
    再往後多算一天（假設價格不變），看下一個交易日要不要動作。不需要任何持股資料。"""
    nxt = target.index[-1] + pd.Timedelta(days=1)
    t2 = pd.concat([target, pd.Series([target.iloc[-1]], index=[nxt])])
    r2 = pd.concat([ret.reindex(target.index).fillna(0.0), pd.Series([0.0], index=[nxt])])
    f2 = None
    if force is not None:
        f2 = pd.concat([force.astype(bool).reindex(target.index, fill_value=False), pd.Series([False], index=[nxt])])
    bt = backtest(t2, r2, cost, p.lag, p.rebalance_gap, force=f2)
    w_now, w_next = float(bt["pos_eod"].iloc[-2]), float(bt["pos_eod"].iloc[-1])
    traded = abs(float(bt["trade"].iloc[-1])) > 1e-9
    t = float(target.iloc[-1])
    if not traded:
        kind = "flat" if t <= 1e-9 and w_now < 1e-6 else "hold"
    elif w_next < 1e-6:
        kind = "exit"
    elif w_now < 1e-6:
        kind = "entry"
    elif w_next > w_now:
        kind = "add"
    else:
        kind = "reduce"
    return {"kind": kind, "target": t, "model_w": w_now, "new_w": w_next, "bt": bt.iloc[:-1]}


def _kind(w_now: float, w_next: float, traded: bool, t: float) -> str:
    if not traded:
        return "flat" if t <= 1e-9 and w_now < 1e-6 else "hold"
    if w_next < 1e-6:
        return "exit"
    if w_now < 1e-6:
        return "entry"
    return "add" if w_next > w_now else "reduce"


def next_action_us(us: pd.DataFrame, mu: pd.DataFrame, rsx: pd.Series, rmuu: pd.Series, p: Params):
    """v3.3：SOXL 與 MUU 共用交易資金，用 backtest_us 推算照建議操作者目前的佔比，再往後算一天。回傳 (SOXL, MUU)。"""
    ta = us["w_soxl"]
    tb = mu["w_muu"].reindex(us.index).fillna(0.0)
    fa, fb = target_changed(us["raw"] * us["share"]), target_changed(tb)
    nxt = us.index[-1] + pd.Timedelta(days=1)

    def ext(x, v):
        return pd.concat([x, pd.Series([v], index=[nxt])])
    bt = backtest_us(ext(ta, float(ta.iloc[-1])), ext(rsx.reindex(us.index).fillna(0.0), 0.0),
                     ext(tb, float(tb.iloc[-1])), ext(rmuu.reindex(us.index).fillna(0.0), 0.0), p,
                     force_a=ext(fa, False), force_b=ext(fb, False))
    out = []
    for t_ser, ce, ct in ((ta, "pos_eod_a", "trade_a"), (tb, "pos_eod_b", "trade_b")):
        w_now, w_next = float(bt[ce].iloc[-2]), float(bt[ce].iloc[-1])
        traded = abs(float(bt[ct].iloc[-1])) > 1e-9
        t = float(t_ser.iloc[-1])
        sub = bt[[ce, ct]].rename(columns={ce: "pos_eod", ct: "trade"}).iloc[:-1]
        out.append({"kind": _kind(w_now, w_next, traded, t), "target": t, "model_w": w_now, "new_w": w_next, "bt": sub})
    return out[0], out[1]


MU_RULES = ("v3.4：MU 趨勢+過熱賣出", "MU vest 後立即賣", "MU 長抱（不賣）")


def mu_rule_backtests(inp: dict, p: Params, start=None) -> dict:
    """MU (RSU/ESPP) 賣出規則比較：從 start 那天開始，MU 與美股交易資金各半；三種賣法，交易資金都照你的 SOXL/MUU 設定。
    inp=backtest_suite 回傳的 "mu" (us、mu、rsx、rmuu、rmu)。"""
    us3, mu3 = inp["us"], inp["mu"]
    tb_all = mu3["w_muu"].reindex(us3.index).fillna(0.0)
    fa_all, fb_all = target_changed(us3["raw"] * us3["share"]), target_changed(tb_all)
    both_all = mu3["both"].reindex(us3.index).fillna(0)
    top_all = mu_top_events(mu3["close"].reindex(us3.index), p) & (both_all == 1)
    idx = us3.index if start is None else us3.index[us3.index >= pd.Timestamp(start)]
    sl = lambda x: x.reindex(idx)
    kw = dict(force_a=sl(fa_all), force_b=sl(fb_all), mu_ret=sl(inp["rmu"]), mu0=0.5)
    args = (sl(us3["w_soxl"]), sl(inp["rsx"]), sl(tb_all), sl(inp["rmuu"]), p)
    return {MU_RULES[0]: backtest_us(*args, **kw, mu_sell=sl(1 - both_all), mu_top=sl(top_all)),
            MU_RULES[1]: backtest_us(*args, **kw, mu_sell=pd.Series(1, index=idx)),
            MU_RULES[2]: backtest_us(*args, **kw)}


def mu_window_stats(inp: dict, p: Params, end=None, years=WINDOW_YEARS, first_valid=None) -> dict:
    """MU 賣出規則的各期間績效：每個期間都從「那一天 MU 與交易資金各半」重新開始算（不是切同一條權益曲線）。"""
    idx = inp["us"].index
    end = pd.Timestamp(end) if end is not None else idx[-1]
    out = {n: {} for n in MU_RULES}
    for y in years:
        s0 = end - pd.DateOffset(years=y)
        ok = s0 >= idx[0] and (first_valid is None or s0 >= first_valid)
        bts = mu_rule_backtests(inp, p, start=s0) if ok else {}
        for n in MU_RULES:
            out[n][y] = perf_stats(bts[n], s0, end) if ok else None
    return out


def mu_advice(res: dict) -> dict | None:
    """v3.3 MU (RSU/ESPP，只賣不買) 今天的建議。kind：sell_all（今天轉為賣出）、sell_part（過熱賣 1/3）、
    sold（賣出狀態，手上還有就賣、新 vest 直接賣）、hold（續抱）、vest（設定為 vest 後立即賣）、keep（設定為不賣）。"""
    p, mu = res["p"], res.get("mu")
    if mu is None:
        return None
    last = mu.iloc[-1]
    codes = [c for c in str(last["ev"]).split(",") if c]
    top_lv = float(last["ma_top"]) * (1 + p.mu_top) if pd.notna(last["ma_top"]) else np.nan
    if p.mu_sell == "hold":
        return {"kind": "keep", "target": "續抱", "action": "續抱（你選了「不賣」，只供比較；回測長抱比較差）", "why": ""}
    if p.mu_sell == "vest":
        return {"kind": "vest", "target": "賣出", "action": "vest 後直接賣，錢轉入美股交易資金（照 SOXL/MUU 目標）", "why": ""}
    why_bear = "、".join(x for x in (("費半空頭" if int(last["sox_state"]) == 0 else ""),
                                      ("美光跌破 150 日線 -4%（空頭）" if int(last["state"]) == 0 else "")) if x)
    if "musell" in codes:
        return {"kind": "sell_all", "target": "賣出",
                "action": "全部賣出；之後新 vest 的股票也直接賣，錢轉入交易資金", "why": why_bear}
    if "mutop" in codes:
        return {"kind": "sell_part", "target": "持有（賣 1/3）",
                "action": f"賣出手上 MU 的 1/3，錢轉入交易資金",
                "why": f"美光收盤高於 {p.mu_top_ma} 日線 {last['bias_top']:+.0%}（> {p.mu_top:.0%}，過熱）"}
    if int(last["mu_sell"]) == 1:
        return {"kind": "sold", "target": "賣出",
                "action": "賣出狀態：手上還有 MU 就賣出；新 vest 的股票直接賣，錢轉入交易資金", "why": why_bear}
    tail = f"；美光收盤 > {top_lv:,.0f}（{p.mu_top_ma} 日線 +{p.mu_top:.0%}）賣 1/3" if not np.isnan(top_lv) else ""
    return {"kind": "hold", "target": "持有",
            "action": f"續抱（新 vest 也先留著）{tail}；費半或美光轉空就全部賣", "why": ""}


# --------------------------------------------------------------------------- 一次算出今天的所有建議
def compute(data: dict, p: Params, now: dt.datetime | None = None, include_live: bool = False) -> dict:
    """include_live=False：正式訊號（只用已收盤、且美股同日已收盤的資料）。
    include_live=True：預估（把盤中價、已收盤但美股還沒收盤的台股K棒都算進去）。"""
    sox, sox_live = split_live_bar(data["sox"], "us", now)
    tw, tw_live = split_live_bar(data["twii"], "tw", now)
    vix, vix_live = split_live_bar(data.get("vix"), "us", now)
    cut = last_final_us_date(now)
    if include_live:
        if sox_live is not None:
            sox = pd.concat([sox, sox_live])
        if vix_live is not None and vix is not None:
            vix = pd.concat([vix, vix_live])
        if tw_live is not None:
            tw = pd.concat([tw, tw_live])
    else:
        tw = tw[tw.index <= cut]
    us = build_us(sox, vix, p)
    twf = build_tw(tw, us, vix, p)
    mu = build_mu(data.get("mu"), us, p)                      # v3.3：沒有美光資料時為 None (=v3.2)
    us = apply_muu(us, mu)
    r685 = etf_returns(tw, data.get("1685"), 2, p.drift_00685l)
    rsx = soxl_returns(sox, data.get("soxl"), data.get("irx"), p)
    rmuu = muu_returns(data["mu"], data.get("muu"), data.get("irx"), p, us.index) if mu is not None else None
    f685, fsx = target_changed(twf["raw"]), target_changed(us["raw"] * us["share"])
    if mu is not None and p.muu_share > 0:
        asx, amuu = next_action_us(us, mu, rsx, rmuu, p)
    else:
        asx, amuu = next_action(us["w_soxl"], rsx, p.cost_soxl, p, force=fsx), None
    return {
        "p": p, "us": us, "tw": twf, "sox": sox, "twii": tw, "vix": vix, "cut": cut,
        "sox_live": sox_live, "tw_live": tw_live,
        "tw_pending": data["twii"].loc[(data["twii"].index > cut)] if not include_live else None,
        "r685": r685, "rsx": rsx, "f685": f685, "fsx": fsx,
        "a685": next_action(twf["w_00685l"], r685, p.cost_00685l, p, force=f685),
        "asx": asx, "amuu": amuu, "mu": mu, "rmuu": rmuu,
        "hedge": hedge_advice(twf, p),
    }


def hedge_advice(twf: pd.DataFrame, p: Params) -> dict:
    """微台避險建議。sig=規則本身（不論是否啟用都會算）；on/prev=依你選的模式，下一個交易日/今天的空單狀態。"""
    last, prev = twf.iloc[-1], twf.iloc[-2]
    on, was = int(last["hedge_on"]), int(prev["hedge_on"])
    lots = int(p.hedge_lots)
    if p.hedge_mode == "off":
        act, kind = "未啟用", "off"
    elif on and not was:
        act, kind = f"放空微台 {lots} 口（下一個台股交易日）", "open"
    elif on:
        act, kind = f"續抱微台空單 {lots} 口", "hold"
    elif was:
        act, kind = "微台空單全部平倉（下一個台股交易日）", "close"
    else:
        act, kind = "不需避險（不放空）", "none"
    ma, c = float(last["ma_h"]), float(last["close"])
    return {"mode": p.hedge_mode, "on": on, "was": was, "kind": kind, "action": act, "lots": lots,
            "ma": ma, "close": c, "below_days": int(last["below_days"]), "state": int(last["state"]),
            "confirm": int(last["confirm"]), "crash": int(last["crash"]),
            "contract_value": c * TMF_MULTIPLIER}


# --------------------------------------------------------------------------- 文字說明
def _pct(x, d=0):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def describe_events(codes: str, row: pd.Series, which: str, p: Params) -> list[str]:
    """把事件代碼變成白話。which = '00685l' 或 'soxl'；row 為當天的資料列。"""
    name = "00685L" if which == "00685l" else "SOXL"
    idx_name = "加權" if which == "00685l" else "費半"
    w = float(row["w_00685l"]) if which == "00685l" else float(row["w_soxl"])
    hot_hi = p.trim_hi_tw if which == "00685l" else p.trim_hi_sox
    out = []
    codes = [c for c in str(codes).split(",") if c]
    if "bull" in codes and "fill" in codes:                # 翻多當天就突破：只說翻多補滿
        codes.remove("fill")
    for code in codes:
        if code == "bull":
            out.append(f"費半轉多：{name} 買進/補滿至 {w:.0%}")
        elif code == "bear":
            out.append(f"費半轉空：{name} 出清至 {w:.0%}" + ("（已跌深，保留承接部位）" if w > 0 else ""))
        elif code.startswith("left"):
            k = code[4:]
            vix_txt = f"、VIX {row['vix']:.0f}" if "vix" in row and pd.notna(row["vix"]) and row["vix"] >= p.left_vix else ""
            out.append(f"低檔承接第 {k} 批：{name} 加碼至 {w:.0%}（{idx_name}距 52 週高點 {row['dd']:+.1%}{vix_txt}）")
        elif code == "fill":
            out.append(f"突破 {p.right_breakout} 日高點：{name} 補滿至 {w:.0%}")
        elif code == "hot":
            if p.trim_enabled:
                out.append(f"乖離過大（{idx_name}季線乖離 {row['bias']:+.1%}）：{name} 調節至 {w:.0%}")
            else:
                out.append(f"過熱提醒：{idx_name}季線乖離 {row['bias']:+.1%}（> {hot_hi:.0%}，提醒、不需動作）")
        elif code == "cool":
            if p.trim_enabled:
                out.append(f"乖離回落：{name} 買回至 {w:.0%}")
        elif code == "top":
            if which == "soxl":
                now_w = (f"盤整調節中，SOXL 目前 {w:.0%}" if float(row.get("flat_m", 1.0)) < 1 - 1e-9
                         else f"× 波動 = {w:.0%}")
                out.append(f"RSI 背離調節：費半創 {p.div_high} 日新高、RSI {row['rsi']:.0f} 比前高 {row['rsi_prev']:.0f} 低，"
                           f"SOXL 規則部位調到 {row['swing']:.0%}（{now_w}）；"
                           f"費半收盤 ≤ {row['trim_px'] * (1 - p.div_buyback):,.0f} 再買回")
            else:
                out.append(f"高檔調節：加權前一天 RSI ≥ {p.top_rsi:.0f} 創 20 日新高、今天收盤跌，00685L 調節至 {w:.0%}")
        elif code == "buyback":
            if float(row.get("flat_m", 1.0)) < 1 - 1e-9:
                out.append(f"回落買回：費半收盤低於調節價 {p.div_buyback:.0%} 以上，背離調節的部位恢復（盤整調節中，SOXL 目前 {w:.0%}）")
            else:
                out.append(f"回落買回：費半收盤低於調節價 {p.div_buyback:.0%} 以上，SOXL 買回至 {w:.0%}")
        elif code == "flat":
            out.append(f"盤整調節：費半 200 日線近 {p.flat_k} 日只變動 {row['ma_slope']:+.2%}（±{p.flat_slope:.0%} 內=走平），"
                       f"SOXL 調節至 {w:.0%}；200 日線 {p.flat_k} 日漲幅回到 +{p.flat_slope:.0%} 以上再買回")
        elif code == "maup":
            out.append(f"均線重新上揚：費半 200 日線近 {p.flat_k} 日 {row['ma_slope']:+.2%}（≥ +{p.flat_slope:.0%}），"
                       f"SOXL 買回至 {w:.0%}")
        elif code == "refill":
            out.append(f"低檔訊號補回：{name} 回到 {w:.0%}")
        elif code.startswith("sig"):
            out.append(f"訊號摸底第 {code[3:]} 次：{name} +{p.sig_size:.0%}，合計 {w:.0%}"
                       f"（加權距 52 週高點 {row['dd']:+.1%}、RSI {row['rsi']:.0f}）")
        elif code == "wb":
            out.append(f"W 底右側：加權回測不破低點、站上頸線，{name} +{p.wb_size:.0%}，合計 {w:.0%}")
    return out


def describe_mu_events(codes: str, row: pd.Series, p: Params) -> list[tuple[str, str]]:
    """v3.3：MU/MUU 事件代碼 -> (標的, 白話)。row 為 build_mu 當天的資料列。"""
    out = []
    codes = [c for c in str(codes).split(",") if c]
    bear = "、".join(x for x in (("費半轉空" if int(row["sox_state"]) == 0 else ""),
                                  ("美光跌破 150 日線 -4%" if int(row["state"]) == 0 else "")) if x)
    for code in codes:
        if code == "muuon":
            out.append(("🇺🇸 MUU", f"費半與美光都是多頭（美光站上 {p.mu_ma} 日線 +{p.mu_band:.0%}）：MUU 買進至 {p.muu_share:.0%}"
                                   f"（佔交易資金），SOXL 額度改為 {1 - p.muu_share:.0%}"))
        elif code == "muuoff":
            out.append(("🇺🇸 MUU", f"{bear or '多頭結束'}：MUU 出清，SOXL 額度回到 100%"))
        elif code == "musell":
            out.append(("🟡 MU", f"{bear or '多頭結束'}：MU 全部賣出；之後新 vest 直接賣，錢轉入交易資金"))
        elif code == "muhold":
            out.append(("🟡 MU", "費半與美光都轉多：MU 恢復持有（新 vest 先留著）"))
        elif code == "mutop":
            out.append(("🟡 MU", f"美光過熱（收盤高於 {p.mu_top_ma} 日線 {row['bias_top']:+.0%}）：賣出手上 MU 的 1/3，錢轉入交易資金"))
    return out


def signal_log(res: dict, n: int = 15) -> pd.DataFrame:
    """最近需要動作/值得注意的訊號（新→舊）。訊號日=收盤日，下一個交易日執行。"""
    p, us, tw = res["p"], res["us"], res["tw"]
    rows = []
    mu = res.get("mu")
    share_days = set()
    if mu is not None:
        for d, codes in mu["ev"].items():
            if codes:
                for mkt, txt in describe_mu_events(codes, mu.loc[d], p):
                    rows.append({"訊號日": d.date(), "標的": mkt, "內容": txt})
                if "muuon" in codes or "muuoff" in codes:
                    share_days.add(d)
    for which, df, act, mkt in (("00685l", tw, res["a685"], "🇹🇼 00685L"), ("soxl", us, res["asx"], "🇺🇸 SOXL")):
        ev_days = set()
        for d, codes in df["ev"].items():
            if codes:
                txt = describe_events(codes, df.loc[d], which, p)
                if txt:
                    rows.append({"訊號日": d.date(), "標的": mkt, "內容": "；".join(txt)})
                ev_days.add(d)
        tr = act["bt"]["trade"].reindex(df.index).fillna(0.0).to_numpy()
        w = act["bt"]["pos_eod"].reindex(df.index).fillna(0.0).to_numpy()
        col = "w_00685l" if which == "00685l" else "w_soxl"
        for j in range(p.lag, len(df)):
            i = j - p.lag
            if abs(tr[j]) > 1e-9 and df.index[i] not in ev_days and (df[col].iloc[i] > 0 or df.index[i] in share_days):
                why = f"費半波動 {df['vol'].iloc[i]:.0%}" if which == "soxl" else "漲跌佔比偏離超過門檻"
                if which == "soxl" and df.index[i] in share_days:
                    why = f"MUU {'開始' if float(df['share'].iloc[i]) < 1 - 1e-9 else '停止'}持有，SOXL 額度改為 {df['share'].iloc[i]:.0%}"
                rows.append({"訊號日": df.index[i].date(), "標的": mkt,
                             "內容": f"{mkt[2:]} 調整至 {w[j]:.0%}（{why}）"})
        if act["kind"] in ("add", "reduce") and not df["ev"].iloc[-1]:
            rows.append({"訊號日": df.index[-1].date(), "標的": mkt,
                         "內容": f"{mkt[2:]} 調整至 {act['new_w']:.0%}（照建議操作者目前約 {act['model_w']:.0%}）"})
    amuu = res.get("amuu")
    if mu is not None and amuu is not None:             # MUU 漲跌佔比偏離超過門檻的調整
        tr = amuu["bt"]["trade"].reindex(mu.index).fillna(0.0).to_numpy()
        w = amuu["bt"]["pos_eod"].reindex(mu.index).fillna(0.0).to_numpy()
        evd = {d for d, c in mu["ev"].items() if "muuon" in c or "muuoff" in c}
        for j in range(p.lag, len(mu)):
            i = j - p.lag
            if abs(tr[j]) > 1e-9 and mu.index[i] not in evd and mu["w_muu"].iloc[i] > 0:
                rows.append({"訊號日": mu.index[i].date(), "標的": "🇺🇸 MUU",
                             "內容": f"MUU 調整至 {w[j]:.0%}（漲跌佔比偏離超過門檻）"})
        if amuu["kind"] in ("add", "reduce") and not mu["ev"].iloc[-1]:
            rows.append({"訊號日": mu.index[-1].date(), "標的": "🇺🇸 MUU",
                         "內容": f"MUU 調整至 {amuu['new_w']:.0%}（照建議操作者目前約 {amuu['model_w']:.0%}）"})
    if p.hedge_mode != "off":
        h = tw["hedge_on"].to_numpy()
        for i in range(1, len(tw)):
            if h[i] != h[i - 1]:
                if p.hedge_mode == "confirm":
                    txt = (f"確認空頭：放空微台 {p.hedge_lots} 口（加權連 {p.confirm_days} 天收在季線下、費半空頭）"
                           if h[i] else "微台空單平倉（加權站回季線或費半翻多）")
                else:
                    txt = f"崩跌避險：放空微台 {p.hedge_lots} 口" if h[i] else "崩跌避險解除：微台空單平倉"
                rows.append({"訊號日": tw.index[i].date(), "標的": "🔴 微台", "內容": txt})
    if not rows:
        return pd.DataFrame(columns=["訊號日", "標的", "內容"])
    out = pd.DataFrame(rows).sort_values("訊號日", ascending=False, kind="stable")
    return out.head(n).reset_index(drop=True)


def status_text(df: pd.DataFrame, which: str, p: Params) -> str:
    """目前處在哪個階段（多頭滿倉/過熱提醒/空頭承接第幾批…）。"""
    last = df.iloc[-1]
    levels = p.left_levels_tw if which == "00685l" else p.left_levels_sox
    idx_name = "加權" if which == "00685l" else "費半"
    sw = float(last.get("swing", 1.0))
    if int(last["state"]) == 1:
        if p.right_enabled and last["base"] < 1.0:
            s = f"多頭：右側分批，先持有 {last['base']:.0%}，等收盤突破 {last['brk_high']:,.0f} 補滿"
        else:
            s = "多頭：滿倉"
        if sw < 1 - 1e-9 and which == "soxl":
            s = (f"多頭：RSI 背離已調節，規則部位 {sw:.0%}"
                 f"（費半收盤 ≤ {last['trim_px'] * (1 - p.div_buyback):,.0f} 買回）")
        elif sw < 1 - 1e-9:
            s = f"多頭：已高檔調節，持有 {sw:.0%}"
        if which == "soxl" and float(last.get("flat_m", 1.0)) < 1 - 1e-9:
            s = (f"多頭但 200 日線走平（近 {p.flat_k} 日 {last['ma_slope']:+.2%}）：盤整調節中，規則部位 {last['raw']:.0%}"
                 f"（200 日線 {p.flat_k} 日漲幅 ≥ +{p.flat_slope:.0%} 再買回）")
        if bool(last["hot"]):
            s += "（🔥 過熱" + ("，已調節 1/3）" if p.trim_enabled else "提醒）")
        sh = float(last.get("share", 1.0))
        if which == "soxl" and sh < 1 - 1e-9:
            s += f"；SOXL 額度 {sh:.0%}（另 {1 - sh:.0%} 給 MUU）"
        return s
    k = int(round(last["left"] / p.left_size)) if p.left_enabled else 0
    nsig, wbd = int(last.get("nsig", 0)), bool(last.get("wb_done", False))
    parts = ([f"跌幅分批 {k} 批 {last['left']:.0%}"] if k else []) + \
            ([f"訊號摸底 {nsig} 次 {nsig * p.sig_size:.0%}"] if nsig else []) + ([f"W 底 {p.wb_size:.0%}"] if wbd else [])
    tails = []
    if p.left_enabled:
        if k < len(levels):                                 # 第 k+1 批要等「k+1 個門檻都跌破」
            lvl = last["hi"] * (1 - levels[k])
            t = f"下一批：{idx_name}收盤 ≤ {lvl:,.0f}（距今 {lvl / last['close'] - 1:+.1%}）"
            tails.append(t + (f" 或 VIX ≥ {p.left_vix:.0f}" if k == 0 and p.left_vix else ""))
        else:
            tails.append("跌幅分批已滿，抱到費半翻多")
    if which == "00685l" and p.sig_enabled and nsig < p.sig_max:
        tails.append(f"訊號摸底：加權 ≤ {sig_level(last, p):,.0f} 且 RSI ≤ {p.sig_rsi:.0f}")
    raw = float(last["raw"])
    if raw <= 1e-9:
        head = "空頭：空手，等跌深承接" if (p.left_enabled or (which == "00685l" and p.sig_enabled)) else "空頭：空手等待費半翻多"
    elif which == "soxl":
        head = f"空頭：已承接規則部位 {raw:.0%}（{'+'.join(parts)}）× 波動調整 {last['scale']:.0%} = {raw * last['scale']:.0%}"
    else:
        head = f"空頭：已承接 {raw:.0%}（{'+'.join(parts)}）"
    return "；".join([head] + tails)


def sig_level(row: pd.Series, p: Params) -> float:
    """00685L 下一次訊號摸底的加權價位上限（距 52 週高點 -15%，且比上一次摸底再低 5%）；另外還要 RSI ≤ 35。"""
    lv = float(row["hi"]) * (1 - p.sig_dd)
    if int(row.get("nsig", 0)) > 0 and pd.notna(row.get("last_sig")):
        lv = min(lv, float(row["last_sig"]) * (1 - p.sig_step))
    return lv


def action_text(a: dict, which: str, p: Params, with_when: bool = True) -> str:
    when = "下一個台股交易日" if which == "00685l" else "下一個美股交易日，台北時間晚上"
    t, w, nw = a["target"], a["model_w"], a["new_w"]
    k = a["kind"]
    if k == "flat":
        return "空手等待（目標 0%）"
    if k == "exit":
        return f"出清至 0%" + (f"（{when}）" if with_when else "")
    if k == "entry":
        return f"買進至 {nw:.0%}" + (f"（{when}）" if with_when else "")
    if k == "add":
        return f"加碼至 {nw:.0%}（" + (f"{when}；" if with_when else "") + f"照建議操作者目前約 {w:.0%}）"
    if k == "reduce":
        return f"減碼至 {nw:.0%}（" + (f"{when}；" if with_when else "") + f"照建議操作者目前約 {w:.0%}）"
    gap = abs(t - w)
    if gap < 0.005:
        return f"續抱，目標 {t:.0%}"
    return (f"續抱，不需調整：照建議操作者目前約 {w:.0%}，與目標 {t:.0%} 相差 {gap * 100:.0f} 個百分點"
            f"（超過 {p.rebalance_gap * 100:.0f} 才調整）")


def key_levels(res: dict) -> pd.DataFrame:
    """下一步的關鍵價位：多空翻轉線、承接價位、避險進出、過熱線、右側補滿線。"""
    p, us, tw = res["p"], res["us"], res["tw"]
    u, t = us.iloc[-1], tw.iloc[-1]
    rows = []

    def add(item, level, close, note):
        dist = level / close - 1 if level and close and not np.isnan(level) else np.nan
        rows.append({"項目": item, "價位": "-" if np.isnan(level) else f"{level:,.0f}",
                     "距今": "-" if np.isnan(dist) else f"{dist:+.1%}", "說明": note})
    mu = res.get("mu")
    if int(u["state"]) == 1:
        add("費半轉空線 (200日線 -4%)", u["lower"], u["close"], "收盤跌破 → 兩檔出清，進入空頭"
            + ("（MUU 也出清、MU 全部賣出）" if mu is not None and p.mu_sell == "trend" else ""))
    else:
        add("費半轉多線 (200日線 +4%)", u["upper"], u["close"], "收盤站上 → 兩檔一次補滿"
            + ("（美光也是多頭時 MUU 買進、MU 恢復持有）" if mu is not None else ""))
    if mu is not None:                                      # v3.3 美光多空與過熱
        m = mu.iloc[-1]
        if int(m["state"]) == 1:
            add(f"美光轉空線 ({p.mu_ma}日線 -{p.mu_band:.0%})", m["lower"], m["close"],
                "收盤跌破 → MUU 出清" + ("、MU 全部賣出" if p.mu_sell == "trend" else ""))
        else:
            add(f"美光轉多線 ({p.mu_ma}日線 +{p.mu_band:.0%})", m["upper"], m["close"],
                "收盤站上且費半多頭 → MUU 買進 " + f"{p.muu_share:.0%}" + ("（、MU 恢復持有" if p.mu_sell == "trend" else ""))
        if p.mu_sell == "trend" and int(m["mu_sell"]) == 0 and pd.notna(m["ma_top"]):
            add(f"MU 過熱線 ({p.mu_top_ma}日線 +{p.mu_top:.0%})", m["ma_top"] * (1 + p.mu_top), m["close"],
                "美光收盤高於此 → 賣出手上 MU 的 1/3（至少隔 20 個交易日）")
    if p.left_enabled and int(u["state"]) == 0:
        for name, row, levels, idx_name in (("00685L", t, p.left_levels_tw, "加權"), ("SOXL", u, p.left_levels_sox, "費半")):
            k = int(round(row["left"] / p.left_size))
            for j, lv in enumerate(levels, start=1):
                if j > k:
                    add(f"{name} 承接第 {j} 批（{idx_name}跌 {lv:.0%}）", row["hi"] * (1 - lv), row["close"],
                        f"{idx_name}收盤 ≤ 此價位 → 加碼 {p.left_size:.0%}" + ("（SOXL 再乘波動調整）" if name == "SOXL" else ""))
        if min(int(round(t["left"] / p.left_size)), int(round(u["left"] / p.left_size))) == 0:
            rows.append({"項目": "黑天鵝 (VIX)", "價位": f"VIX ≥ {p.left_vix:.0f}",
                         "距今": f"目前 {u['vix']:.1f}" if pd.notna(u["vix"]) else "-",
                         "說明": "VIX 收盤 ≥ 40 → 還沒承接的那一檔至少買第 1 批"})
    # ---- v3.1 波段規則
    if int(t["state"]) == 0 and p.sig_enabled and int(t["nsig"]) < p.sig_max:
        add(f"00685L 訊號摸底第 {int(t['nsig']) + 1} 次（共 {p.sig_max} 次）", sig_level(t, p), t["close"],
            f"加權收盤 ≤ 此價位 且 RSI ≤ {p.sig_rsi:.0f}（目前 {t['rsi']:.0f}）→ 加碼 {p.sig_size:.0%}")
    if int(t["state"]) == 0 and p.wb_enabled and not bool(t["wb_done"]) and bool(t["wb_armed"]) \
            and pd.notna(t["wb_neck"]):
        need = "已回測、沒破低 ✅" if bool(t["wb_pulled"]) else f"要先回測、且收盤不破 {t['wb_low']:,.0f}"
        cond = "" if int(t["nbot"]) > 0 else "（這段空頭還沒有訊號摸底，成立也不加碼）"
        add("00685L W 底頸線", max(float(t["wb_neck"]), float(t["wb_low"]) * 1.03), t["close"],
            f"{need}；再收盤站上此價位 → 加碼 {p.wb_size:.0%}{cond}")
    if p.top_enabled and int(t["state"]) == 1 and float(t["swing"]) > p.top_floor + 1e-9:
        rows.append({"項目": "00685L 高檔調節（選用）", "價位": "-", "距今": "-",
                     "說明": f"加權 RSI ≥ {p.top_rsi:.0f} 且創 20 日新高後，隔天收盤跌 ≥ {p.top_drop:.1%} → "
                             f"調節 {p.top_cut:.0%}（最低 {p.top_floor:.0%}）；目前 RSI {t['rsi']:.0f}"})
    if p.div_enabled and int(u["state"]) == 1:
        if float(u["swing"]) < 1 - 1e-9 and pd.notna(u["trim_px"]):
            add(f"SOXL 回落買回線（調節價 -{p.div_buyback:.0%}）", u["trim_px"] * (1 - p.div_buyback), u["close"],
                "費半收盤 ≤ 此價位 → SOXL 規則部位買回 100%（再乘波動調整）")
        if float(u["swing"]) > p.div_floor + 1e-9 and pd.notna(u["rsi_prev"]):
            lim = float(u["rsi_prev"]) - p.div_gap
            if lim >= p.div_rsi:
                note = (f"費半收盤創 {p.div_high} 日新高、RSI 在 {p.div_rsi:.0f}~{lim:.0f}（前高 {u['rsi_prev']:.0f} - "
                        f"{p.div_gap:.0f}）→ 調節 {p.div_cut:.0%}；目前 RSI {u['rsi']:.0f}")
            else:
                note = (f"前高 RSI 只有 {u['rsi_prev']:.0f}（要 ≥ {p.div_rsi + p.div_gap:.0f} 才可能背離），"
                        f"暫時不會觸發；目前 RSI {u['rsi']:.0f}")
            hi = float(u["hi_div"])
            rows.append({"項目": f"SOXL RSI 背離調節（{p.div_high} 日新高）", "價位": f"≥ {hi:,.0f}",
                         "距今": f"{hi / u['close'] - 1:+.1%}", "說明": note})
    if p.flat_enabled and int(u["state"]) == 1:               # v3.2 SOXL 盤整調節
        days, slope = int(u["bull_days"]), float(u["ma_slope"])
        lv = flat_trigger_close(us, p, p.flat_slope)
        tag = f"200 日線 {p.flat_k} 日漲幅 +{p.flat_slope:.0%}"
        if float(u["flat_m"]) < 1 - 1e-9:
            eta = _eta_txt(flat_eta(us, p, True), "買回")
            if lv > 0:
                add(f"SOXL 盤整買回線（{tag}）", lv, u["close"],
                    f"目前 200 日線 {p.flat_k} 日 {slope:+.2%}（走平）；費半下一個交易日收盤 ≥ 此價位 → 均線重新上揚，SOXL 買回"
                    f"（價位每天會變）；{eta}")
            elif lv <= 0:
                rows.append({"項目": f"SOXL 盤整買回線（{tag}）", "價位": "-", "距今": "-",
                             "說明": f"目前 200 日線 {p.flat_k} 日 {slope:+.2%}；下一個交易日不論收盤多少，均線都會重新上揚 → SOXL 買回"})
        elif days + 1 < p.flat_grace:
            rows.append({"項目": f"SOXL 盤整調節（翻多滿 {p.flat_grace} 日才判斷）", "價位": "-", "距今": "-",
                         "說明": f"翻多已 {days} 個交易日，還差 {p.flat_grace - days} 日開始判斷；"
                                 f"目前 200 日線 {p.flat_k} 日 {slope:+.2%}"})
        elif slope >= p.flat_slope:
            eta = _eta_txt(flat_eta(us, p, False), "走平、盤整調節")
            if lv > 0:
                add(f"SOXL 盤整調節線（{tag}）", lv, u["close"],
                    f"目前 200 日線 {p.flat_k} 日 {slope:+.2%}；費半下一個交易日收盤 < 此價位 → 均線走平，"
                    f"SOXL 規則部位調到 {p.flat_keep:.0%}（價位每天會變）；{eta}")
            elif lv <= 0:
                rows.append({"項目": f"SOXL 盤整調節線（{tag}）", "價位": "-", "距今": "-",
                             "說明": f"目前 200 日線 {p.flat_k} 日 {slope:+.2%}，還在上揚；下一個交易日不論收盤多少都不會走平；{eta}"})
        else:
            rows.append({"項目": "SOXL 盤整調節", "價位": "-", "距今": "-",
                         "說明": f"200 日線 {p.flat_k} 日 {slope:+.2%}（正在下彎，不算盤整）；跌破轉空線就出清"})
    if p.hedge_mode == "confirm" and (int(t["confirm"]) or int(t["state"]) == 0):
        if int(t["confirm"]):
            add("微台平倉線（加權季線）", t["ma_h"], t["close"], "加權收盤站上季線 或 費半翻多 → 空單平倉")
        else:
            cond = "費半空頭 ✅" if int(t["state"]) == 0 else "費半仍是多頭 ❌"
            add("微台放空線（加權季線）", t["ma_h"], t["close"],
                f"{cond}；加權已連續 {int(t['below_days'])} 天收在季線下（需 {p.confirm_days} 天）")
    for name, row, hi_, lo_, nm in (("00685L", t, p.trim_hi_tw, p.trim_lo_tw, "加權"),
                                    ("SOXL", u, p.trim_hi_sox, p.trim_lo_sox, "費半")):
        if int(row["state"]) != 1 or np.isnan(row["bias"]):
            continue
        ma60 = row["close"] / (1 + row["bias"])
        if bool(row["hot"]):
            add(f"{name} 過熱解除線（{nm}季線 +{lo_:.0%}）", ma60 * (1 + lo_), row["close"],
                "目前過熱中；收盤低於此 → 解除" + ("（並買回" if p.trim_enabled else "提醒"))
        else:
            add(f"{name} 過熱線（{nm}季線 +{hi_:.0%}）", ma60 * (1 + hi_), row["close"],
                "收盤高於此 → 過熱" + ("，調節 1/3" if p.trim_enabled else "提醒"))
    if p.right_enabled:
        for name, row in (("00685L", t), ("SOXL", u)):
            if int(row["state"]) == 1 and row["base"] < 1.0:
                add(f"{name} 右側補滿線（前 {p.right_breakout} 日高）", row["brk_high"], row["close"], "收盤突破 → 補滿")
    return pd.DataFrame(rows, columns=["項目", "價位", "距今", "說明"])


def ammo_status(res: dict) -> pd.DataFrame:
    """子彈狀態：現金（子彈）佔比、目前用了哪些承接/調節、下一批的觸發條件、新收入怎麼放。"""
    p, us, tw = res["p"], res["us"], res["tw"]
    u = us.iloc[-1]
    rows = []
    for which, df, a, nm in (("00685l", tw, res["a685"], "🇹🇼 00685L（台股資金）"),
                             ("soxl", us, res["asx"], "🇺🇸 SOXL（美股交易資金）")):
        last = df.iloc[-1]
        tgt, raw, sw = float(a["target"]), float(last["raw"]), float(last["swing"])
        levels = p.left_levels_tw if which == "00685l" else p.left_levels_sox
        idx_name = "加權" if which == "00685l" else "費半"
        nxt = []
        if int(last["state"]) == 1:
            if which == "soxl":
                fm = float(last["flat_m"]) if "flat_m" in last else 1.0
                sh = float(last["share"]) if "share" in last else 1.0
                now_txt = (f"多頭：規則部位 {raw:.0%} × 波動調整 {last['scale']:.0%}"
                           + (f" × SOXL 額度 {sh:.0%}" if sh < 1 - 1e-9 else "") + f" = {tgt:.0%}")
                if fm < 1 - 1e-9:
                    now_txt += "（200 日線走平，盤整調節中）"
                elif sw < 1 - 1e-9:
                    now_txt += f"（RSI 背離已調節 {1 - sw:.0%}）"
                if p.flat_enabled:
                    lv = flat_trigger_close(us, p, p.flat_slope)
                    days = int(last["bull_days"])
                    lv_txt = f"估下一個交易日費半收盤 {{}} {lv:,.0f}" if lv > 0 else ""
                    sure = lv <= 0                                 # 下一個交易日不論收盤多少都（不）會成立；NaN=資料不足
                    if fm < 1 - 1e-9:
                        eta = flat_eta(us, p, True)
                        nxt.append(f"200 日線 {p.flat_k} 日漲幅 ≥ +{p.flat_slope:.0%}"
                                   + (f"（{lv_txt.format('≥')}；費半持平約 {eta} 個交易日）" if lv_txt and eta is not None
                                      else f"（{lv_txt.format('≥')}）" if lv_txt
                                      else "（下一個交易日就會成立）" if sure else "") + " → 買回")
                    elif days + 1 < p.flat_grace:
                        nxt.append(f"翻多滿 {p.flat_grace} 個交易日後（還差 {p.flat_grace - days} 日）開始判斷盤整")
                    elif float(last["ma_slope"]) >= p.flat_slope:
                        nxt.append(f"200 日線 {p.flat_k} 日漲幅跌到 ±{p.flat_slope:.0%} 內"
                                   + (f"（{lv_txt.format('<')}）" if lv_txt else "（下一個交易日不會發生）" if sure else "")
                                   + f" → 盤整調節到 {p.flat_keep:.0%}")
                zero = fm < 1 - 1e-9 and p.flat_keep <= 1e-9        # 盤整調節到 0% 時，背離與波動調整都不影響目標
                if p.div_enabled and sw < 1 - 1e-9 and pd.notna(last["trim_px"]) and not zero:
                    nxt.append(f"費半收盤 ≤ {last['trim_px'] * (1 - p.div_buyback):,.0f} → 買回")
                if p.div_enabled and sw > p.div_floor + 1e-9 and not zero:
                    nxt.append(f"費半創 {p.div_high} 日新高但 RSI 背離 → 調節 {p.div_cut:.0%}")
                if last["scale"] < 1 - 1e-9 and not zero:
                    nxt.append(f"費半波動降到 {p.soxl_vol_target:.0%} 以下 → 自動加碼（目前 {last['vol']:.0%}）")
            else:
                now_txt = "多頭滿倉" if sw >= 1 - 1e-9 else f"多頭：已高檔調節，持有 {sw:.0%}"
                if sw < 1 - 1e-9 and (p.sig_enabled or p.wb_enabled):
                    nxt.append(f"加權距 52 週高點跌 ≥ {p.sig_dd:.0%} 且 RSI ≤ {p.sig_rsi:.0f}（或 W 底）→ 補回")
                if p.top_enabled and sw > p.top_floor + 1e-9:
                    nxt.append(f"加權 RSI ≥ {p.top_rsi:.0f} 創 20 日新高後轉跌 → 調節 {p.top_cut:.0%}")
            nxt.append(f"費半收盤 < {u['lower']:,.0f}（轉空線，{u['lower'] / u['close'] - 1:+.1%}）→ 出清，現金留到空頭分批承接")
            income = f"直接買到目標 {tgt:.0%}" + ("，其餘留現金" if tgt < 0.995 else "")
            if which == "soxl" and "flat_m" in last and float(last["flat_m"]) < 1 - 1e-9:
                income = "先留現金；200 日線重新上揚、出現買回訊號時照新目標一起買"
        else:
            k = int(round(last["left"] / p.left_size)) if p.left_enabled else 0
            nsig, wbd = int(last["nsig"]), bool(last["wb_done"])
            parts = [f"跌幅分批 {k}/{len(levels)} 批"] if p.left_enabled else []
            if which == "00685l" and p.sig_enabled:
                parts.append(f"訊號摸底 {nsig}/{p.sig_max} 次")
            if which == "00685l" and p.wb_enabled:
                parts.append("W 底 " + ("已用" if wbd else "未用"))
            now_txt = f"空頭：已承接 {raw:.0%}" + (f"（{'、'.join(parts)}）" if parts else "")
            if which == "soxl" and raw > 1e-9:
                now_txt += f" × 波動調整 {last['scale']:.0%} = {tgt:.0%}"
            if p.left_enabled and k < len(levels):
                lvl = last["hi"] * (1 - levels[k])
                nxt.append(f"{idx_name} ≤ {lvl:,.0f}（{lvl / last['close'] - 1:+.1%}）→ 跌幅分批 +{p.left_size:.0%}")
            if which == "00685l" and p.sig_enabled and nsig < p.sig_max:
                lv = sig_level(last, p)
                nxt.append(f"加權 ≤ {lv:,.0f}（{lv / last['close'] - 1:+.1%}）且 RSI ≤ {p.sig_rsi:.0f} → 訊號摸底 +{p.sig_size:.0%}")
            if which == "00685l" and p.wb_enabled and not wbd and bool(last["wb_armed"]) \
                    and pd.notna(last["wb_neck"]) and int(last["nbot"]) > 0:
                lv = max(float(last["wb_neck"]), float(last["wb_low"]) * 1.03)
                nxt.append(f"回測不破 {last['wb_low']:,.0f}、再站上 {lv:,.0f} → W 底 +{p.wb_size:.0%}")
            nxt.append(f"費半收盤 > {u['upper']:,.0f}（轉多線，{u['upper'] / u['close'] - 1:+.1%}）→ 一次補滿")
            income = "先留現金；上面任一條件成立時，照新目標一起加碼"
        cash = 1 - tgt
        if which == "soxl" and res.get("amuu") is not None:
            cash -= float(res["amuu"]["target"])
        rows.append({"標的": nm, "現金（子彈）": f"{cash:.0%}", "目前": now_txt,
                     "下一批觸發條件": "；".join(nxt), "新收入怎麼放": income})
    mu, amuu = res.get("mu"), res.get("amuu")
    if mu is not None and amuu is not None:                    # v3.3 MUU
        m = mu.iloc[-1]
        if int(m["both"]) == 1:
            now_txt = f"費半與美光都是多頭：MUU {p.muu_share:.0%}（不做波動調整）"
            nxt = [f"美光收盤 < {m['lower']:,.0f}（{p.mu_ma} 日線 -{p.mu_band:.0%}，{m['lower'] / m['close'] - 1:+.1%}）"
                   f"或費半收盤 < {u['lower']:,.0f} → MUU 出清"]
            income = f"直接買到 MUU {p.muu_share:.0%}"
        else:
            why = "、".join(x for x in (("費半空頭" if int(m["sox_state"]) == 0 else ""),
                                        ("美光空頭" if int(m["state"]) == 0 else "")) if x)
            now_txt = f"{why}：MUU 0%"
            need = []
            if int(m["state"]) == 0:
                need.append(f"美光收盤 > {m['upper']:,.0f}（{p.mu_ma} 日線 +{p.mu_band:.0%}，{m['upper'] / m['close'] - 1:+.1%}）")
            if int(m["sox_state"]) == 0:
                need.append(f"費半收盤 > {u['upper']:,.0f}（轉多線）")
            nxt = ["且".join(need) + f" → MUU 買進 {p.muu_share:.0%}"]
            income = "MUU 先不買；照 SOXL 目標"
        rows.append({"標的": "🇺🇸 MUU（美股交易資金）", "現金（子彈）": "與 SOXL 共用", "目前": now_txt,
                     "下一批觸發條件": "；".join(nxt), "新收入怎麼放": income})
    return pd.DataFrame(rows).set_index("標的")


def market_snapshot(res: dict, data: dict) -> dict:
    """畫面用的市場數字（不參與訊號）。"""
    us, tw = res["us"], res["tw"]
    sox, twc = res["sox"], res["twii"]
    out = {
        "sox": float(sox.iloc[-1]), "sox_chg": float(sox.pct_change().iloc[-1]), "sox_date": sox.index[-1].date(),
        "sox_ma200": float(us["ma"].iloc[-1]), "sox_ma50": float(sox.rolling(50).mean().iloc[-1]),
        "sox_dd": float(us["dd"].iloc[-1]), "sox_vol": float(us["vol"].iloc[-1]), "sox_scale": float(us["scale"].iloc[-1]),
        "sox_rsi": float(rsi(sox).iloc[-1]), "sox_chg5": float(sox.iloc[-1] / sox.iloc[-6] - 1) if len(sox) > 6 else np.nan,
        "tw": float(twc.iloc[-1]), "tw_chg": float(twc.pct_change().iloc[-1]), "tw_date": twc.index[-1].date(),
        "tw_ma20": float(twc.rolling(20).mean().iloc[-1]), "tw_ma60": float(tw["ma_h"].iloc[-1]),
        "tw_ma200": float(twc.rolling(200).mean().iloc[-1]), "tw_dd": float(tw["dd"].iloc[-1]),
        "tw_hi": float(tw["hi"].iloc[-1]), "tw_rsi": float(rsi(twc).iloc[-1]),
        "tw_chg5": float(twc.iloc[-1] / twc.iloc[-6] - 1) if len(twc) > 6 else np.nan,
    }
    vix = res.get("vix")
    if vix is not None and len(vix) > 1:
        out.update(vix=float(vix.iloc[-1]), vix_chg=float(vix.iloc[-1] - vix.iloc[-2]))
    v3 = data.get("vix3m")
    if v3 is not None and vix is not None and len(v3):
        v3c = v3.loc[:vix.index[-1]]
        if len(v3c) and v3c.index[-1] == vix.index[-1]:
            out["vix_term"] = float(vix.iloc[-1] / v3c.iloc[-1])
    vol = data.get("soxl_volume")
    if vol is not None:
        vc = vol.loc[:sox.index[-1]].dropna()
        vc = vc[vc > 0]
        if len(vc) > 21:
            out["soxl_vol_ratio"] = float(vc.iloc[-1] / vc.iloc[-21:-1].mean())
    return out


def summary_tw(res: dict, snap: dict, chips: dict | None) -> list[str]:
    """台股每日總結（加權＋籌碼＋建議）。籌碼只做參考，不參與訊號。"""
    p, tw = res["p"], res["tw"]
    last = tw.iloc[-1]
    s = snap
    lines = [f"加權指數 **{s['tw']:,.0f}**（{s['tw_chg']:+.2%}，近 5 日 {s['tw_chg5']:+.1%}）；"
             f"季線 {s['tw_ma60']:,.0f}（乖離 {s['tw'] / s['tw_ma60'] - 1:+.1%}）、200 日線 {s['tw_ma200']:,.0f}"
             f"（乖離 {s['tw'] / s['tw_ma200'] - 1:+.1%}）；距 52 週高點 {s['tw_hi']:,.0f} **{s['tw_dd']:+.1%}**；RSI {s['tw_rsi']:.0f}"]
    if int(last["state"]) == 1:
        lines.append("趨勢：費半多頭 → 00685L 跟著持有"
                     + (f"；已高檔調節到 {last['swing']:.0%}" if float(last["swing"]) < 1 - 1e-9 else "")
                     + ("；🔥 季線乖離過大（過熱提醒）" if bool(last["hot"]) else ""))
    else:
        lines.append(f"趨勢：費半空頭 → 00685L 只用「跌深分批承接」({status_text(tw, '00685l', p).split('；', 1)[-1]})")
    if chips:
        inst = chips.get("inst")
        if inst:
            lines.append(f"三大法人（{inst['date']}）：外資 {inst['foreign']:+.1f} 億、投信 {inst['trust']:+.1f} 億、"
                         f"自營商 {inst['dealer']:+.1f} 億，合計 **{inst['total']:+.1f} 億**")
        mg = chips.get("margin")
        if mg:
            trend = "散戶加槓桿" if mg["change"] > 0 else "散戶去槓桿、籌碼變乾淨"
            lines.append(f"融資餘額（{mg['date']}）：{mg['balance']:,.0f} 億，較前日 **{mg['change']:+.1f} 億**（{trend}）")
        fut = chips.get("fut")
        if fut:
            side = "淨空單" if fut["net_oi"] < 0 else "淨多單"
            lean = "偏多" if fut["net_trade"] > 0 else ("偏空" if fut["net_trade"] < 0 else "持平")
            lines.append(f"外資台指期（{fut['date']}）：{side} **{abs(fut['net_oi']):,.0f} 口**，當日淨部位 "
                         f"{fut['net_trade']:+.0f} 口（{lean}）")
        pcr = chips.get("pcr")
        if pcr:
            lines.append(f"臺指選擇權 Put/Call 未平倉比（{pcr['date']}）：{pcr['oi_ratio']:.0f}%")
    h = res["hedge"]
    if p.hedge_mode == "confirm":
        lines.append(f"微台避險（確認空頭型）：{h['action']}；加權連續 {h['below_days']} 天收在季線下、"
                     f"費半{'空頭' if h['state'] == 0 else '多頭'}")
    elif p.hedge_mode == "crash":
        lines.append(f"微台避險（崩跌型）：{h['action']}")
    lines.append(f"**→ 00685L 建議：目標 {res['a685']['target']:.0%}（佔台股資金） — {action_text(res['a685'], '00685l', p)}**")
    return lines


def summary_us(res: dict, snap: dict) -> list[str]:
    p, us = res["p"], res["us"]
    last = us.iloc[-1]
    s = snap
    flip = (f"轉空線 {last['lower']:,.0f}（{last['lower'] / last['close'] - 1:+.1%}）" if int(last["state"]) == 1
            else f"轉多線 {last['upper']:,.0f}（還差 {last['upper'] / last['close'] - 1:+.1%}）")
    lines = [f"費半指數 **{s['sox']:,.0f}**（{s['sox_chg']:+.2%}，近 5 日 {s['sox_chg5']:+.1%}）；"
             f"200 日線 {s['sox_ma200']:,.0f}（乖離 {s['sox'] / s['sox_ma200'] - 1:+.1%}）；{flip}；"
             f"距 52 週高點 **{s['sox_dd']:+.1%}**；RSI {s['sox_rsi']:.0f}"]
    lines.append(f"波動：費半 20 日年化 {s['sox_vol']:.0%} → SOXL 部位乘上 {s['sox_scale']:.0%}"
                 f"（波動目標 {p.soxl_vol_target:.0%}）")
    mu = res.get("mu")
    if mu is not None:                                      # v3.3 美光
        m = mu.iloc[-1]
        mc = mu["close"]
        chg = float(mc.iloc[-1] / mc.iloc[-2] - 1) if len(mc) > 1 else np.nan
        mflip = (f"轉空線 {m['lower']:,.0f}（{m['lower'] / m['close'] - 1:+.1%}）" if int(m["state"]) == 1
                 else f"轉多線 {m['upper']:,.0f}（還差 {m['upper'] / m['close'] - 1:+.1%}）")
        lines.append(f"美光 MU **{m['close']:,.2f}**（{chg:+.2%}）；{p.mu_ma} 日線 {m['ma']:,.0f}"
                     f"（乖離 {m['close'] / m['ma'] - 1:+.1%}，{'多頭' if int(m['state']) == 1 else '空頭'}）；{mflip}；"
                     f"{p.mu_top_ma} 日線乖離 {m['bias_top']:+.1%}（> +{p.mu_top:.0%} 過熱）；20 日年化波動 {m['vol']:.0%}")
    senti = []
    if "vix" in s:
        senti.append(f"VIX {s['vix']:.1f}（{s['vix_chg']:+.1f}）")
    if "vix_term" in s:
        senti.append(f"VIX/三個月 VIX {s['vix_term']:.2f}（{'> 1 恐慌升溫' if s['vix_term'] > 1 else '< 1 正常'}）")
    if "soxl_vol_ratio" in s:
        senti.append(f"SOXL 成交量為 20 日均量 {s['soxl_vol_ratio']:.1f} 倍")
    if senti:
        lines.append("情緒與量能：" + "；".join(senti))
    if int(last["state"]) == 1:
        extra = ""
        if p.div_enabled and float(last["swing"]) < 1 - 1e-9:
            extra = (f"；RSI 背離已調節到 {last['swing']:.0%}，費半收盤 ≤ "
                     f"{last['trim_px'] * (1 - p.div_buyback):,.0f} 買回")
        elif p.div_enabled and pd.notna(last["rsi_prev"]):
            extra = f"；RSI 背離監測：RSI {last['rsi']:.0f}，前高 {last['rsi_prev']:.0f}"
        if p.flat_enabled and float(last["flat_m"]) < 1 - 1e-9:
            extra = (f"；📉 200 日線走平（近 {p.flat_k} 日 {last['ma_slope']:+.2%}），盤整調節中，"
                     f"200 日線 {p.flat_k} 日漲幅 ≥ +{p.flat_slope:.0%} 再買回")
        elif p.flat_enabled and pd.notna(last["ma_slope"]):
            extra += f"；200 日線近 {p.flat_k} 日 {last['ma_slope']:+.2%}（±{p.flat_slope:.0%} 內=盤整）"
        lines.append("趨勢：費半多頭 → SOXL 依波動持有" + extra
                     + ("；🔥 季線乖離過大（過熱提醒）" if bool(last["hot"]) else ""))
    else:
        lines.append(f"趨勢：費半空頭 → SOXL 只用「跌深分批承接」({status_text(us, 'soxl', p).split('；', 1)[-1]})")
    lines.append(f"**→ SOXL 建議：目標 {res['asx']['target']:.0%}（佔美股交易資金） — {action_text(res['asx'], 'soxl', p)}**")
    if res.get("amuu") is not None:
        lines.append(f"**→ MUU 建議：目標 {res['amuu']['target']:.0%}（佔美股交易資金） — {action_text(res['amuu'], 'muu', p)}**")
    ma = mu_advice(res)
    if ma is not None:
        lines.append(f"**→ MU (RSU/ESPP)：{ma['action']}**" + (f"（{ma['why']}）" if ma["why"] else ""))
    return lines


def us_close_in_taipei(now: dt.datetime | None = None) -> str:
    """美股收盤（紐約 16:00）換算成台北時間：冬令 05:00、夏令 04:00。"""
    if ZoneInfo is None:
        return "05:00（夏令 04:00）"
    ny = _in_tz(now, "America/New_York")
    c = ny.replace(hour=16, minute=0, second=0, microsecond=0)
    return c.astimezone(ZoneInfo("Asia/Taipei")).strftime("%H:%M")


# --------------------------------------------------------------------------- 回測組合（畫面「回測驗證」用）
def backtest_suite(res: dict, data: dict, p: Params) -> dict:
    """v3.4 回測（與今日建議相同的資料與函式）：00685L（含/不含微台避險、買進持有）；
    美股交易資金（v3.4、v3.3 原設定、SOXL/MUU 買進持有）；MU (RSU/ESPP) 賣出規則（假設一開始 MU 與交易資金各半）。"""
    sox, tw, vix = res["sox"], res["twii"], res["vix"]
    us3, tw3, mu3 = res["us"], res["tw"], res.get("mu")
    r685, rsx = res["r685"], res["rsx"]
    kw685 = dict(cost=p.cost_00685l, lag=p.lag, rebalance_gap=p.rebalance_gap)
    kwsx = dict(cost=p.cost_soxl, lag=p.lag, rebalance_gap=p.rebalance_gap)
    hed = dict(fut_ret=futures_returns(tw, p), cost_fut=p.cost_fut, roll_fut=p.roll_fut)
    f685 = target_changed(tw3["raw"])
    out685 = {
        "v3.4（含微台避險）": backtest(tw3["w_00685l"], r685, force=f685, hedge=tw3["hedge_on"] * p.hedge_ratio, **kw685, **hed),
        "v3.4 不含避險": backtest(tw3["w_00685l"], r685, force=f685, **kw685),
        "00685L 買進持有": backtest(pd.Series(1.0, index=r685.index), r685, **kw685),
    }
    pv = replace(p, **V33_PREV)
    usv = build_us(sox, vix, pv)
    mu_close = data.get("mu")
    outsx, outmu = {}, None
    prev_name = "v3.3 原設定（波動 20%、SOXL 不分批）"
    if mu3 is not None:
        rmuu = res["rmuu"]
        muv = build_mu(mu_close, usv, pv)
        usv = apply_muu(usv, muv)
        tb = mu3["w_muu"].reindex(us3.index).fillna(0.0)
        tbv = muv["w_muu"].reindex(usv.index).fillna(0.0)
        outsx["v3.4 (SOXL+MUU)"] = backtest_us(us3["w_soxl"], rsx, tb, rmuu, p,
                                              force_a=target_changed(us3["raw"] * us3["share"]), force_b=target_changed(tb))
        outsx[prev_name] = backtest_us(usv["w_soxl"], rsx, tbv, rmuu, pv,
                                       force_a=target_changed(usv["raw"] * usv["share"]), force_b=target_changed(tbv))
        rmu = align_to(mu_close.dropna(), us3.index, fill=None).pct_change()
        outmu = {"us": us3[["w_soxl", "raw", "share"]], "mu": mu3[["w_muu", "both", "close"]], "rsx": rsx, "rmuu": rmuu,
                 "rmu": rmu}
    else:
        usv = apply_muu(usv, None)
        outsx["v3.4（只有 SOXL：美光報價抓不到）"] = backtest(us3["w_soxl"], rsx, force=target_changed(us3["raw"]), **kwsx)
        outsx[prev_name] = backtest(usv["w_soxl"], rsx, force=target_changed(usv["raw"]), **kwsx)
    outsx["SOXL 買進持有"] = backtest(pd.Series(1.0, index=rsx.index), rsx, **kwsx)
    if mu3 is not None:
        outsx["MUU 買進持有（上市前用 2 倍美光模擬）"] = backtest(pd.Series(1.0, index=rsx.index), res["rmuu"], **kwsx)
    first_valid_us = us3["ma"].first_valid_index()
    if mu3 is not None:
        first_valid_us = max(first_valid_us, mu3["ma"].first_valid_index())
    return {"00685l": out685, "soxl": outsx, "mu": outmu, "hedge_sig": tw3["confirm"], "tw": tw, "sox": sox,
            "first_valid": first_valid_us, "us3": us3, "tw3": tw3}


# --------------------------------------------------------------------------- v3.4 轉換計畫：從你的實際持股轉到模型（一次性）
TRANS_MA = 60                                               # 「站上季線」=收盤 > 60 日線


def _trans_one(trig: pd.Series, df: pd.DataFrame) -> dict:
    if len(trig) and bool(trig.any()):
        d = trig.idxmax()                                   # 第一個成立的收盤日（訊號日）
        return {"status": "signal" if d == df.index[-1] else "done", "date": d}
    return {"status": "waiting", "date": None}


def transition_plan(res: dict, plan) -> dict | None:
    """plan=my_plan 模組（START_DATE 起 00685L、SOXL+MUU 都滿倉）。回測選出的轉換規則：不在低檔追殺——
    台股：加權收盤站上季線（60 日線）或費半翻多 -> 下一個台股交易日把 00685L 調到模型目標；微台一律照模型。
    美股：費半收盤站上季線（60 日線）或費半翻多 -> 下一個美股交易日 SOXL、MUU 調到模型目標，MU 開始照規則賣。
    status: waiting=還在轉換期（先不減碼）；signal=今天收盤觸發（下一個交易日調整）；done=已完成（照模型）。"""
    if plan is None:
        return None
    start = pd.Timestamp(plan.START_DATE)
    tw, us = res["tw"], res["us"]
    ta = tw.loc[tw.index >= start]
    ta = ta if len(ta) else tw.iloc[[-1]]                   # 起始日當天還沒有新收盤：先用最近一個收盤判斷
    out = {"start": start, "tw": _trans_one((ta["close"] > ta["ma_h"]) | (ta["state"] == 1), tw)}
    ma_u = res["sox"].rolling(TRANS_MA).mean().reindex(us.index)
    ua = us.loc[us.index >= start]
    ua = ua if len(ua) else us.iloc[[-1]]
    out["us"] = _trans_one((ua["close"] > ma_u.reindex(ua.index)) | (ua["state"] == 1), us)
    t, u = tw.iloc[-1], us.iloc[-1]
    out["tw"].update(level=float(t["ma_h"]), close=float(t["close"]), model=float(tw["w_00685l"].iloc[-1]))
    out["us"].update(level=float(ma_u.iloc[-1]), close=float(u["close"]), upper=float(u["upper"]))
    return out


def hedge_since(twf: pd.DataFrame) -> pd.Timestamp | None:
    """目前這一段微台空單從哪一個訊號日開始（沒有空單時回傳 None）。"""
    h = twf["hedge_on"].to_numpy()
    if not len(h) or not h[-1]:
        return None
    i = len(h) - 1
    while i > 0 and h[i - 1]:
        i -= 1
    return twf.index[i]


def mu_plan(res: dict, plan, trans: dict | None) -> dict | None:
    """MU (RSU/ESPP) 股數推算：START_DATE 手上 MU_SHARES 股，之後照 MU_VESTS 增加；
    轉換期（費半還沒站上季線）先留著，之後照規則：賣出狀態 -> 全部賣（新 vest 也直接賣）；過熱 -> 賣 1/3（四捨五入、至少 1 股）。
    決定在收盤後、下一個美股交易日執行。回傳目前應持有股數、待執行的賣出、紀錄、接下來的 vest。"""
    mu = res.get("mu")
    if plan is None or mu is None:
        return None
    start = pd.Timestamp(plan.START_DATE)
    vests = sorted((pd.Timestamp(d), int(n)) for d, n in plan.MU_VESTS)
    vi = 0
    while vi < len(vests) and vests[vi][0] < start:         # 起始日以前 vest 的已經算在 MU_SHARES 裡
        vi += 1
    us_go = trans["us"]["date"] if trans and trans["us"]["status"] != "waiting" else None
    shares, pending, log = int(plan.MU_SHARES), None, []
    for d in mu.index[mu.index >= start]:
        if pending is not None:                             # 昨天收盤的決定，今天執行
            kind, n = pending
            shares -= n
            log.append({"日期": d.date(), "動作": "全部賣出" if kind == "all" else "賣 1/3", "股數": -n, "之後持有": shares})
            pending = None
        while vi < len(vests) and vests[vi][0] <= d:
            shares += vests[vi][1]
            log.append({"日期": vests[vi][0].date(), "動作": "vest", "股數": vests[vi][1], "之後持有": shares})
            vi += 1
        if us_go is not None and d >= us_go and shares > 0:
            if int(mu.at[d, "mu_sell"]) == 1:
                pending = ("all", shares)
            elif bool(mu.at[d, "mu_top"]):
                pending = ("third", max(1, int(round(shares / 3))))
    last = mu.iloc[-1]
    return {"shares": shares, "pending": pending, "log": log, "next_vests": vests[vi:vi + 3],
            "remaining": sum(n for _, n in vests[vi:]), "active": us_go is not None,
            "sell_state": int(last["mu_sell"]) == 1}
