"""技術指標與籌碼特徵（全部向量化，只使用「當天以前」的資料，無未來函數）。

包含：均線(5/10/20/60/120/200/240)、乖離率、布林通道、RSI、KD、MACD、ATR、
唐奇安通道（N 日高低點突破）、52 週回檔、量能、葛蘭碧八大法則（月線、季線）、
VIX 恐慌指數、三大法人、外資台指期未平倉、融資餘額。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = au / ad.replace(0.0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(ad != 0, 100.0).where(au.notna())


def kd(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 9):
    """台灣常用 KD：K = 2/3 前K + 1/3 RSV，D = 2/3 前D + 1/3 K（初值 50）。"""
    hh = high.rolling(n, min_periods=n).max()
    ll = low.rolling(n, min_periods=n).min()
    rng = (hh - ll).replace(0.0, np.nan)
    rsv = ((close - ll) / rng * 100).where(hh.notna())
    rsv = rsv.where(~(hh.notna() & rng.isna()), 50.0).to_numpy(dtype=float)
    k = np.full(len(rsv), np.nan)
    d = np.full(len(rsv), np.nan)
    pk = pdv = 50.0
    for i, v in enumerate(rsv):
        if np.isnan(v):
            continue
        pk = pk * 2 / 3 + v / 3
        pdv = pdv * 2 / 3 + pk / 3
        k[i], d[i] = pk, pdv
    return pd.Series(k, index=close.index), pd.Series(d, index=close.index)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9):
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, sig)
    return dif, dea, dif - dea


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rolling_q(s: pd.Series, q: float, win: int = 750, minp: int = 250) -> pd.Series:
    return s.rolling(win, min_periods=minp).quantile(q)


def granville(c: pd.Series, h: pd.Series, l: pd.Series, ma: pd.Series, n_slope: int,
              q_hi: pd.Series, q_lo: pd.Series, flat: float = 0.002) -> pd.DataFrame:
    """葛蘭碧八大法則（回傳 8 個布林欄位）。

    買① 均線由下彎轉平/上揚，股價由下往上突破均線
    買② 均線仍上揚，股價跌破均線（假跌破）
    買③ 股價在上揚均線之上，回測均線不破後轉強
    買④ 股價在下彎均線之下且負乖離過大（跌深反彈）
    賣① 均線由上揚轉平/下彎，股價由上往下跌破均線
    賣② 均線仍下彎，股價突破均線（假突破）
    賣③ 股價在下彎均線之下，反彈到均線附近不過後轉弱
    賣④ 股價在上揚均線之上且正乖離過大（漲多拉回）
    """
    sl = ma / ma.shift(n_slope) - 1
    sl_prev = sl.shift(n_slope)
    rising, falling = sl > flat, sl < -flat
    above, below = c > ma, c < ma
    cross_up = above & (c.shift(1) <= ma.shift(1))
    cross_dn = below & (c.shift(1) >= ma.shift(1))
    bias = c / ma - 1
    out = pd.DataFrame(index=c.index)
    out["buy1"] = cross_up & (sl > -flat) & (sl_prev < 0)
    out["buy2"] = cross_dn & rising
    out["buy3"] = rising & above & (l <= ma * 1.01) & (c >= c.shift(1))
    out["buy4"] = falling & (bias < q_lo)
    out["sell1"] = cross_dn & (sl < flat) & (sl_prev > 0)
    out["sell2"] = cross_up & falling
    out["sell3"] = falling & below & (h >= ma * 0.99) & (c <= c.shift(1))
    out["sell4"] = rising & (bias > q_hi)
    return out.fillna(False).astype(bool)


def compute_features(px: pd.DataFrame, vix: pd.Series | None = None,
                     chips: pd.DataFrame | None = None) -> pd.DataFrame:
    """輸入指數日K，輸出所有指標欄位。缺高低價（如 FRED 只有收盤）時以收盤價代替。"""
    df = px.copy()
    c = df["Close"].astype(float)
    h = df["High"].astype(float).fillna(c)
    l = df["Low"].astype(float).fillna(c)
    h = np.maximum(h, c)
    l = np.minimum(l, c)
    o = df["Open"].astype(float).fillna(c)
    v = df["Volume"].astype(float) if "Volume" in df else pd.Series(np.nan, index=df.index)

    f = pd.DataFrame(index=df.index)
    f["open"], f["high"], f["low"], f["close"], f["volume"] = o, h, l, c, v
    f["ret1"] = c.pct_change()
    f["ret5"] = c / c.shift(5) - 1
    f["ret20"] = c / c.shift(20) - 1
    for n in (5, 10, 20, 60, 120, 200, 240):
        f[f"ma{n}"] = sma(c, n)
    f["slope20"] = f["ma20"] / f["ma20"].shift(5) - 1
    f["slope60"] = f["ma60"] / f["ma60"].shift(10) - 1
    f["slope120"] = f["ma120"] / f["ma120"].shift(20) - 1
    f["slope200"] = f["ma200"] / f["ma200"].shift(20) - 1
    f["bias20"] = c / f["ma20"] - 1
    f["bias60"] = c / f["ma60"] - 1
    f["bias200"] = c / f["ma200"] - 1
    f["bias20_q95"] = rolling_q(f["bias20"], 0.95)
    f["bias20_q05"] = rolling_q(f["bias20"], 0.05)
    f["bias60_q95"] = rolling_q(f["bias60"], 0.95)
    f["bias60_q05"] = rolling_q(f["bias60"], 0.05)

    mid = sma(c, 20)
    sd = c.rolling(20, min_periods=20).std(ddof=0)
    f["bb_mid"], f["bb_up"], f["bb_lo"] = mid, mid + 2 * sd, mid - 2 * sd
    f["bb_pctb"] = (c - f["bb_lo"]) / (f["bb_up"] - f["bb_lo"])
    f["bb_bw"] = (f["bb_up"] - f["bb_lo"]) / mid

    f["rsi"] = rsi(c, 14)
    f["k"], f["d"] = kd(h, l, c, 9)
    f["dif"], f["dea"], f["osc"] = macd(c)
    f["atr"] = atr(h, l, c, 14)
    f["atr_pct"] = f["atr"] / c
    f["vol60"] = f["ret1"].rolling(60, min_periods=40).std()

    f["high252"] = c.rolling(252, min_periods=20).max()
    f["low252"] = c.rolling(252, min_periods=20).min()
    f["dd252"] = c / f["high252"] - 1
    f["dch20"] = h.shift(1).rolling(20, min_periods=20).max()
    f["dch55"] = h.shift(1).rolling(55, min_periods=55).max()
    f["dcl20"] = l.shift(1).rolling(20, min_periods=20).min()
    f["low10"] = l.rolling(10, min_periods=5).min()

    if v.notna().sum() > 100 and (v.fillna(0) > 0).mean() > 0.5:
        f["vol_ratio"] = v / v.rolling(20, min_periods=10).mean()
    else:
        f["vol_ratio"] = np.nan

    g20 = granville(c, h, l, f["ma20"], 5, f["bias20_q95"], f["bias20_q05"])
    g60 = granville(c, h, l, f["ma60"], 10, f["bias60_q95"], f["bias60_q05"])
    for col in g20.columns:
        f[f"g20_{col}"] = g20[col]
        f[f"g60_{col}"] = g60[col]

    # ---- VIX（全球風險情緒；台股也受影響） ----
    if vix is not None and len(vix):
        vx = vix.reindex(f.index).ffill(limit=3)
        f["vix"] = vx
        f["vix_ma10"] = vx.rolling(10, min_periods=5).mean()
        f["vix_ma20"] = vx.rolling(20, min_periods=10).mean()
        f["vix_max5"] = vx.rolling(5, min_periods=3).max()
    else:
        for col in ("vix", "vix_ma10", "vix_ma20", "vix_max5"):
            f[col] = np.nan

    # ---- 台股籌碼 ----
    chip_cols = ["foreign_net", "trust_net", "dealer_net", "fut_foreign_oi", "margin_bal"]
    if chips is not None and len(chips):
        ch = chips.reindex(f.index)
        for col in chip_cols:
            f[col] = ch[col] if col in ch else np.nan
        f["foreign_5d"] = f["foreign_net"].rolling(5, min_periods=3).sum()
        f["foreign_20d"] = f["foreign_net"].rolling(20, min_periods=10).sum()
        f["foreign_20d_q10"] = rolling_q(f["foreign_20d"], 0.10, 750, 120)
        f["trust_5d"] = f["trust_net"].rolling(5, min_periods=3).sum()
        oi = f["fut_foreign_oi"].ffill(limit=2)
        f["fut_oi_chg5"] = oi - oi.shift(5)
        f["fut_oi_q10"] = rolling_q(oi, 0.10, 750, 120)
        mb = f["margin_bal"].ffill(limit=2)
        f["margin_chg10"] = mb / mb.shift(10) - 1
    else:
        for col in chip_cols + ["foreign_5d", "foreign_20d", "foreign_20d_q10", "trust_5d",
                                "fut_oi_chg5", "fut_oi_q10", "margin_chg10"]:
            f[col] = np.nan
    return f
