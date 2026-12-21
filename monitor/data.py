"""資料抓取與快取。

來源（依優先順序，失敗自動改用下一個）：
  自備  : data/import/ 內使用者提供的 CSV（例如 Investing.com 下載的加權指數），涵蓋的日期最優先
  價格  : yfinance → Yahoo chart API → FRED（僅收盤）→ 本地快取
          加權指數另有：FinMind（TAIEX 日K，一次取得完整歷史）→ 證交所逐月資料（1999 起）
  籌碼  : FinMind（三大法人、外資台指期未平倉、融資）→ 證交所 / 期交所當日資料 → 本地快取
  總經  : FRED（3 個月國庫券、VIX、高收益債利差、10Y-2Y）

模式（mode）：
  full    : 下載完整歷史（GitHub Actions 使用）
  recent  : 讀本地快取，只補最近 ~120 天（本機快速更新用）
  offline : 只讀本地快取
"""
from __future__ import annotations

import io
import json
import logging
import re
import time
from datetime import date, datetime, timedelta
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from .config import CACHE_DIR, STATE_DIR, TZ_NY, TZ_TW, env

log = logging.getLogger(__name__)

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
COLS = ["Open", "High", "Low", "Close", "Volume"]

# Yahoo 失敗時的 FRED 備援（只有收盤價）
FRED_FALLBACK = {
    "^SOX": "NASDAQSOX",
    "^VIX": "VIXCLS",
    "^VIX3M": "VXVCLS",
    "^GSPC": "SP500",
    "^IXIC": "NASDAQCOM",
    "^NDX": "NASDAQ100",
    "TWD=X": "DEXTAUS",
}

STATUS: list[tuple[str, str]] = []  # (level, message) 給 README 顯示資料來源狀態


def _status(level: str, msg: str) -> None:
    STATUS.append((level, msg))
    getattr(log, "warning" if level != "info" else "info")(msg)


# ----------------------------------------------------------------------------
# 快取
# ----------------------------------------------------------------------------
def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def cache_path(kind: str, name: str):
    return CACHE_DIR / f"{kind}_{_safe(name)}.csv"


def read_cache(kind: str, name: str) -> pd.DataFrame:
    p = cache_path(kind, name)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def write_cache(kind: str, name: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    out = df.copy()
    out.index.name = "Date"
    out.to_csv(cache_path(kind, name), float_format="%.6g")


META_FILE = CACHE_DIR / "meta.json"


def _meta() -> dict:
    if META_FILE.exists():
        try:
            return json.loads(META_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _meta_set(key: str, value) -> None:
    m = _meta()
    m[key] = value
    META_FILE.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


def market_of(symbol: str) -> str:
    s = symbol.upper()
    return "TW" if (s.endswith(".TW") or s.endswith(".TWO") or s in ("^TWII", "TAIEX")) else "US"


def _final_only(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """存檔時排除「今天尚未收盤」的K棒，避免把盤中資料寫進快取。"""
    if df.empty:
        return df
    if market == "TW":
        now = datetime.now(TZ_TW)
        closed = now.hour > 14 or (now.hour == 14 and now.minute >= 30)
    else:
        now = datetime.now(TZ_NY)
        closed = now.hour > 16 or (now.hour == 16 and now.minute >= 30)
    today = pd.Timestamp(now.date())
    if not closed:
        return df[df.index < today]
    return df[df.index <= today]


def split_partial(df: pd.DataFrame, market: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """把「今天尚未收盤」的盤中K棒分出來 → (已收盤資料, 盤中K棒或 None)。
    模型訊號只用已收盤的K棒（與回測一致）；盤中價只拿來顯示與預警。"""
    if df is None or df.empty:
        return df, None
    fin = _final_only(df, market)
    if len(fin) == len(df):
        return df, None
    return fin, df.iloc[len(fin):]


def _merge(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    if old is None or old.empty:
        return new.sort_index()
    if new is None or new.empty:
        return old.sort_index()
    out = new.combine_first(old)
    return out[~out.index.duplicated(keep="first")].sort_index()


def _clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    df = df.copy()
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLS].apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    return df


# ----------------------------------------------------------------------------
# 價格來源
# ----------------------------------------------------------------------------
def _yf_history(symbol: str, start: str | None = None, period: str | None = None) -> pd.DataFrame:
    import yfinance as yf  # 延遲載入

    t = yf.Ticker(symbol)
    for attempt in range(3):
        try:
            if period:
                df = t.history(period=period, auto_adjust=False, actions=False)
            else:
                df = t.history(start=start, auto_adjust=False, actions=False)
            if df is not None and not df.empty:
                return _clean_ohlc(df)
        except Exception as e:  # noqa: BLE001
            log.warning("yfinance %s 第 %d 次失敗：%s", symbol, attempt + 1, e)
        time.sleep(2 + attempt * 3)
    return pd.DataFrame(columns=COLS)


def _yahoo_chart(symbol: str, start: str | None = None, days: int | None = None) -> pd.DataFrame:
    p2 = int(time.time()) + 86400
    if days:
        p1 = p2 - days * 86400
    else:
        p1 = int(pd.Timestamp(start or "1985-01-01").timestamp())
    for host in ("query2", "query1"):
        try:
            url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
            r = requests.get(
                url,
                params={"period1": p1, "period2": p2, "interval": "1d", "includeAdjustedClose": "true"},
                headers=UA,
                timeout=30,
            )
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            off = res.get("meta", {}).get("gmtoffset", 0) or 0
            ts = pd.to_datetime(np.asarray(res["timestamp"]) + off, unit="s").normalize()
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame(
                {
                    "Open": q.get("open"),
                    "High": q.get("high"),
                    "Low": q.get("low"),
                    "Close": q.get("close"),
                    "Volume": q.get("volume"),
                },
                index=ts,
            )
            return _clean_ohlc(df)
        except Exception as e:  # noqa: BLE001
            log.warning("Yahoo chart API %s (%s) 失敗：%s", symbol, host, e)
    return pd.DataFrame(columns=COLS)


def fetch_fred(series_id: str, start: str | None = None) -> pd.Series:
    """FRED 公開 CSV（不需 API key）。"""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    params = {"id": series_id}
    if start:
        params["cosd"] = start
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            dcol = df.columns[0]
            vcol = df.columns[-1]
            s = pd.to_numeric(df[vcol].replace(".", np.nan), errors="coerce")
            s.index = pd.to_datetime(df[dcol]).dt.normalize()
            s = s.dropna()
            s.name = series_id
            return s.sort_index()
        except Exception as e:  # noqa: BLE001
            log.warning("FRED %s 第 %d 次失敗：%s", series_id, attempt + 1, e)
            time.sleep(2 + attempt * 3)
    return pd.Series(dtype=float, name=series_id)


def _roc_date(s: str) -> pd.Timestamp:
    y, m, d = s.strip().split("/")
    return pd.Timestamp(int(y) + 1911, int(m), int(d))


def _num(x) -> float:
    try:
        return float(str(x).replace(",", "").replace("+", "").strip())
    except ValueError:
        return np.nan


def _twse_get(url: str, params: dict) -> dict | None:
    try:
        r = requests.get(url, params=params, headers=UA, timeout=30)
        r.raise_for_status()
        j = r.json()
        if str(j.get("stat", "OK")).upper() not in ("OK", "") and not j.get("tables"):
            return None
        return j
    except Exception as e:  # noqa: BLE001
        log.warning("證交所 %s 失敗：%s", url, e)
        return None


def fetch_twse_taiex(months: int = 2, pause: float = 1.5) -> pd.DataFrame:
    """證交所「發行量加權股價指數歷史資料」（每次請求一個月）。

    months=2：補 Yahoo 還沒更新的最新日期；months≈336：Yahoo 與 FinMind 都失敗時，
    從 1999 年起逐月補齊完整歷史（約 10～13 分鐘，只在第一次缺歷史時執行）。
    """
    rows = []
    today = date.today()
    misses = 0
    for k in range(months):
        y, m = today.year, today.month - k
        while m <= 0:
            y, m = y - 1, m + 12
        if y < 1999:
            break
        j = _twse_get(
            "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST",
            {"date": f"{y}{m:02d}01", "response": "json"},
        )
        if j and j.get("data"):
            misses = 0
            for r in j["data"]:
                rows.append((_roc_date(r[0]), _num(r[1]), _num(r[2]), _num(r[3]), _num(r[4])))
        else:
            misses += 1
            if months > 6 and misses >= 6:  # 連續失敗（可能被限流）就停止，避免空等
                log.warning("證交所加權指數連續 %d 個月失敗，停止逐月下載", misses)
                break
        time.sleep(pause)
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close"]).set_index("Date")
    df["Volume"] = np.nan
    return _clean_ohlc(df)


LONG_HISTORY_YEARS = 20  # 加權指數至少要有這麼長的日K，才算「有完整歷史」


def _span_years(df: pd.DataFrame | None) -> float:
    if df is None or len(df) < 2:
        return 0.0
    return (df.index[-1] - df.index[0]).days / 365.25


def fetch_finmind_taiex(start: str) -> pd.DataFrame:
    """FinMind 加權指數日K（TaiwanStockPrice，data_id=TAIEX）。一次請求就能拿到完整歷史。"""
    df = _finmind("TaiwanStockPrice", start, data_id="TAIEX")
    if df.empty or "close" not in df.columns or "date" not in df.columns:
        return pd.DataFrame(columns=COLS)
    out = pd.DataFrame(
        {
            "Open": df.get("open"),
            "High": df.get("max"),
            "Low": df.get("min"),
            "Close": df["close"],
            "Volume": df.get("Trading_Volume"),
        }
    )
    out.index = pd.to_datetime(df["date"], errors="coerce")
    out = out[out.index.notna()]
    return _clean_ohlc(out)


def _taiex_backfill(new: pd.DataFrame, cached: pd.DataFrame, start: str, mode: str) -> pd.DataFrame:
    """Yahoo 失敗或歷史太短時，用 FinMind → 證交所逐月資料補齊加權指數。"""
    def span_now() -> float:
        return _span_years(_merge(new, cached) if not new.empty else cached)

    if not new.empty and span_now() >= LONG_HISTORY_YEARS:
        return new
    long_ok = span_now() >= LONG_HISTORY_YEARS
    fm_start = (cached.index[-1] - timedelta(days=15)).strftime("%Y-%m-%d") if long_ok else start
    fm = fetch_finmind_taiex(fm_start)
    if not fm.empty:
        new = _merge(new, fm) if not new.empty else fm  # Yahoo 有的日期優先，FinMind 補缺
        _status("warn", f"^TWII：Yahoo 資料不足，改用 FinMind 加權指數補齊（{fm.index[0].date()} 起）")
    if span_now() < LONG_HISTORY_YEARS and mode == "full":
        months = (date.today().year - 1999) * 12 + date.today().month
        tw = fetch_twse_taiex(months=months, pause=2.2)
        if not tw.empty:
            new = _merge(new, tw) if not new.empty else tw
            _status("warn", f"^TWII：改用證交所逐月資料補齊歷史（{tw.index[0].date()} 起）")
    return new


def _manual(symbol: str) -> pd.DataFrame:
    """data/import/ 內使用者提供的 CSV（涵蓋的日期優先於線上來源）。"""
    try:
        from .importer import manual_prices
        return _clean_ohlc(manual_prices(symbol))
    except Exception as e:  # noqa: BLE001
        log.warning("%s：讀取 data/import 失敗：%s", symbol, e)
        return pd.DataFrame(columns=COLS)


def get_price(symbol: str, mode: str = "full", start: str = "1990-01-01") -> pd.DataFrame:
    """取得日K（Open/High/Low/Close/Volume），自動合併快取與 data/import/ 的自備資料。"""
    cached = _clean_ohlc(read_cache("px", symbol))
    manual = _manual(symbol)
    if not manual.empty:
        cached = _merge(manual, cached)
    if mode == "offline":
        if cached.empty:
            _status("warn", f"{symbol}：沒有本地快取資料")
        return cached

    new = pd.DataFrame(columns=COLS)
    need_full = mode == "full" or cached.empty or not _meta().get(f"full:{symbol}")
    try:
        new = _yf_history(symbol, start=start) if need_full else _yf_history(symbol, period="6mo")
    except ImportError:
        pass
    if new.empty:
        new = _yahoo_chart(symbol, start=start if need_full else None, days=None if need_full else 200)
    if symbol == "^TWII":
        new = _taiex_backfill(new, cached, start, mode)
    if need_full and not new.empty and len(new) > 250:
        _meta_set(f"full:{symbol}", datetime.now(TZ_TW).strftime("%Y-%m-%d"))
    if new.empty and symbol in FRED_FALLBACK:
        s = fetch_fred(FRED_FALLBACK[symbol], start=None if cached.empty else "2000-01-01")
        if not s.empty:
            new = _clean_ohlc(pd.DataFrame({"Close": s}))
            _status("warn", f"{symbol}：Yahoo 失敗，改用 FRED（只有收盤價）")
    if symbol == "^TWII":
        tw = fetch_twse_taiex(months=2)
        if not tw.empty:
            # 證交所為官方資料：補上 Yahoo 還沒更新的最新日期
            missing = tw[~tw.index.isin(new.index)] if not new.empty else tw
            new = _merge(missing, new) if not new.empty else tw
    if new.empty:
        if cached.empty:
            _status("error", f"{symbol}：所有資料來源皆失敗，且無快取")
        else:
            _status("warn", f"{symbol}：線上資料抓取失敗，使用快取（至 {cached.index[-1].date()}）")
        return cached

    merged = _merge(new, cached)
    if not manual.empty:
        merged = _merge(manual, merged)  # 自備資料涵蓋的日期以自備資料為準
    write_cache("px", symbol, _final_only(merged, market_of(symbol)))
    return merged


# ----------------------------------------------------------------------------
# 利率 / 總經 / 風險指標
# ----------------------------------------------------------------------------
def get_fred_cached(series_id: str, mode: str = "full") -> pd.Series:
    cached = read_cache("fred", series_id)
    old = cached.iloc[:, 0] if not cached.empty else pd.Series(dtype=float)
    if mode == "offline":
        return old
    if mode == "recent" and not old.empty and (pd.Timestamp.today() - old.index[-1]).days < 4:
        return old
    new = fetch_fred(series_id, start=None if (mode == "full" or old.empty) else
                     (old.index[-1] - timedelta(days=30)).strftime("%Y-%m-%d"))
    if new.empty:
        return old
    merged = new.combine_first(old).sort_index() if not old.empty else new
    write_cache("fred", series_id, merged.to_frame(series_id))
    return merged


def get_rf(mode: str = "full") -> pd.Series:
    """美國 3 個月國庫券利率（年化小數）。"""
    s = get_fred_cached("DTB3", mode)
    if s.empty:
        s = get_fred_cached("TB3MS", mode)
    return (s / 100.0).rename("rf")


# ----------------------------------------------------------------------------
# 台股籌碼
# ----------------------------------------------------------------------------
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"


def _finmind(dataset: str, start: str, end: str | None = None, data_id: str | None = None) -> pd.DataFrame:
    params = {"dataset": dataset, "start_date": start}
    if end:
        params["end_date"] = end
    if data_id:
        params["data_id"] = data_id
    headers = dict(UA)
    tok = env("FINMIND_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, headers=headers, timeout=90)
            j = r.json()
            if j.get("status") == 200:
                return pd.DataFrame(j.get("data", []))
            log.warning("FinMind %s：%s", dataset, j.get("msg"))
            if "limit" in str(j.get("msg", "")).lower():
                time.sleep(30)
        except Exception as e:  # noqa: BLE001
            log.warning("FinMind %s 第 %d 次失敗：%s", dataset, attempt + 1, e)
        time.sleep(3 + attempt * 5)
    return pd.DataFrame()


def _year_chunks(start: str) -> list[tuple[str, str]]:
    s = pd.Timestamp(start)
    e = pd.Timestamp.today()
    out = []
    while s <= e:
        t = min(s + pd.DateOffset(years=1) - pd.Timedelta(days=1), e)
        out.append((s.strftime("%Y-%m-%d"), t.strftime("%Y-%m-%d")))
        s = t + pd.Timedelta(days=1)
    return out


def _fm_institutional(start: str) -> pd.DataFrame:
    df = _finmind("TaiwanStockTotalInstitutionalInvestors", start)
    if df.empty or "name" not in df.columns:
        return pd.DataFrame()
    df["net"] = pd.to_numeric(df["buy"], errors="coerce") - pd.to_numeric(df["sell"], errors="coerce")
    df["name"] = df["name"].astype(str).str.lower()
    piv = df.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
    piv.index = pd.to_datetime(piv.index)
    out = pd.DataFrame(index=piv.index)

    def pick(*keys):
        cols = [c for c in piv.columns if any(k in c for k in keys)]
        return piv[cols].sum(axis=1, min_count=1) if cols else pd.Series(np.nan, index=piv.index)

    out["foreign_net"] = pick("foreign_investor") / 1e8
    out["trust_net"] = pick("investment_trust") / 1e8
    out["dealer_net"] = pick("dealer_self", "dealer_hedging") / 1e8
    return out


FUT_OI_FROM = "2018-06-01"  # FinMind 期貨三大法人資料自 2018-06-05 起


def _fm_futures_oi(start: str) -> pd.DataFrame:
    start = max(pd.Timestamp(start), pd.Timestamp(FUT_OI_FROM)).strftime("%Y-%m-%d")
    frames = []
    for s, e in _year_chunks(start):
        df = _finmind("TaiwanFuturesInstitutionalInvestors", s, e, data_id="TX")
        if not df.empty:
            frames.append(df)
        time.sleep(0.6)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    inv_col = next((c for c in df.columns if "institutional" in c.lower()), None)
    lcol = next((c for c in df.columns if "long_open_interest_balance_volume" in c.lower()), None)
    scol = next((c for c in df.columns if "short_open_interest_balance_volume" in c.lower()), None)
    if not (inv_col and lcol and scol):
        log.warning("FinMind 期貨法人欄位不符：%s", list(df.columns))
        return pd.DataFrame()
    m = df[inv_col].astype(str).str.contains("外資|Foreign", case=False, regex=True)
    d = df[m].copy()
    d["net_oi"] = pd.to_numeric(d[lcol], errors="coerce") - pd.to_numeric(d[scol], errors="coerce")
    s = d.groupby("date")["net_oi"].sum()
    s.index = pd.to_datetime(s.index)
    return s.to_frame("fut_foreign_oi")


def _fm_margin(start: str) -> pd.DataFrame:
    df = _finmind("TaiwanStockTotalMarginPurchaseShortSale", start)
    if df.empty or "name" not in df.columns:
        return pd.DataFrame()
    d = df[df["name"].astype(str).str.contains("MarginPurchaseMoney", case=False)]
    if d.empty:
        return pd.DataFrame()
    s = pd.to_numeric(d["TodayBalance"], errors="coerce")
    s.index = pd.to_datetime(d["date"])
    s = s.groupby(level=0).last()
    scale = 1e8 if s.median() > 1e10 else 1e5  # 元 → 億；千元 → 億
    return (s / scale).to_frame("margin_bal")


def fetch_tw_chips_day(day: date) -> dict:
    """直接向證交所 / 期交所抓某一天的籌碼（FinMind 尚未更新時補最新日）。"""
    out: dict = {}
    ds = day.strftime("%Y%m%d")
    j = _twse_get("https://www.twse.com.tw/rwd/zh/fund/BFI82U",
                  {"type": "day", "dayDate": ds, "response": "json"})
    if j and j.get("data") and str(j.get("date", ds)) == ds:
        dealer = 0.0
        for r in j["data"]:
            name, diff = str(r[0]), _num(r[3])
            if name.startswith("外資及陸資"):
                out["foreign_net"] = diff / 1e8
            elif name.startswith("投信"):
                out["trust_net"] = diff / 1e8
            elif name.startswith("自營商"):
                dealer += diff
        out["dealer_net"] = dealer / 1e8
    time.sleep(1.2)
    j = _twse_get("https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN",
                  {"date": ds, "selectType": "MS", "response": "json"})
    if j and str(j.get("date", ds)) == ds:
        tables = j.get("tables") or [{"data": j.get("creditList") or j.get("data") or []}]
        for t in tables:
            for r in t.get("data") or []:
                if r and "融資金額" in str(r[0]):
                    out["margin_bal"] = _num(r[-1]) / 1e5  # 仟元 → 億元
    time.sleep(1.2)
    try:
        qd = day.strftime("%Y/%m/%d")
        r = requests.post(
            "https://www.taifex.com.tw/cht/3/futContractsDate",
            data={"queryType": "1", "goDay": "", "doQuery": "1", "dateaddcnt": "", "queryDate": qd,
                  "commodityId": "TXF"},
            headers=UA,
            timeout=30,
        )
        txt = re.sub(r"<[^>]+>", " ", r.text)
        txt = re.sub(r"\s+", " ", txt)
        i = txt.find("臺股期貨")
        if i >= 0 and qd in txt:  # 確認回傳的是指定日期（避免把最新一天誤植到舊日期）
            seg = txt[i: i + 1500]
            m = re.search(r"外資[^\d\-]*((?:-?[\d,]+\s+){11}-?[\d,]+)", seg)
            if m:
                nums = [_num(x) for x in m.group(1).split()]
                out["fut_foreign_oi"] = nums[10]
    except Exception as e:  # noqa: BLE001
        log.warning("期交所 %s 失敗：%s", day, e)
    return out


# 三種籌碼資料集：(名稱, 代表欄位, FinMind 資料起始日)
CHIP_SETS = (
    ("三大法人買賣超", "foreign_net", "2004-04-01"),
    ("外資台指期未平倉", "fut_foreign_oi", "2018-06-05"),
    ("融資餘額", "margin_bal", "2001-01-01"),
)
CHIP_MAX_GAP_DAYS = 20  # 春節連假最長約 12 天沒交易；超過 20 天沒資料＝中間漏抓一段


def chip_history_gap(df: pd.DataFrame, col: str, lo) -> str | None:
    """某個籌碼欄位的歷史是否完整：完整回傳 None，否則回傳原因（尚未下載／起點太晚／中間缺一段）。"""
    lo = pd.Timestamp(lo)
    if df is None or df.empty or col not in df.columns:
        return "尚未下載"
    s = df[col].dropna()
    s = s[s.index >= lo]
    if len(s) < 20:
        return "尚未下載"
    if s.index[0] > lo + pd.Timedelta(days=45):
        return f"只有 {s.index[0].date()} 之後"
    gaps = np.diff(s.index.values).astype("timedelta64[D]").astype(int)
    if len(gaps) and gaps.max() > CHIP_MAX_GAP_DAYS:
        k = int(gaps.argmax())
        return f"{s.index[k].date()} ~ {s.index[k + 1].date()} 中間缺資料"
    return None


def get_tw_chips(mode: str = "full", start: str = "2004-01-01", index_dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    cols = ["foreign_net", "trust_net", "dealer_net", "fut_foreign_oi", "margin_bal"]
    cached = read_cache("chips", "TW")
    if mode == "offline":
        return cached
    today = datetime.now(TZ_TW).strftime("%Y-%m-%d")
    meta = _meta()
    fetchers = {"foreign_net": _fm_institutional, "fut_foreign_oi": _fm_futures_oi, "margin_bal": _fm_margin}
    parts, failed = [], []
    for name, col, first in CHIP_SETS:
        lo = max(pd.Timestamp(start), pd.Timestamp(first))
        have = cached[col].dropna() if (not cached.empty and col in cached.columns) else pd.Series(dtype=float)
        # 每種籌碼各自檢查：歷史不完整（第一次下載、或之前只抓到一部分）就從頭重抓，否則只補最近 10 天。
        # 今天已經重抓過、資料仍有缺（可能是資料源本身的缺口）→ 今天先只補最近，明天再重抓一次。
        full = have.empty or (chip_history_gap(cached, col, lo) is not None
                              and meta.get(f"chips_full:{col}") != today)
        frm = lo if full else max(lo, have.index[-1] - timedelta(days=10))
        df = fetchers[col](frm.strftime("%Y-%m-%d"))
        if df.empty:
            failed.append(name)
            continue
        parts.append(df)
        if full:
            _meta_set(f"chips_full:{col}", today)
    new = pd.concat(parts, axis=1) if parts else pd.DataFrame(columns=cols)
    merged = _merge(new, cached) if not new.empty else cached.copy()
    if failed:
        _status("warn", f"FinMind 籌碼（{'、'.join(failed)}）這次抓取失敗：最新幾天先用證交所／期交所資料，"
                        "下次執行會自動重抓")

    # 用證交所 / 期交所補齊最近幾個交易日
    if index_dates is not None and len(index_dates):
        recent = [d for d in index_dates[-6:] if merged.empty or d not in merged.index
                  or merged.loc[d, [c for c in cols if c in merged.columns]].isna().any()
                  or any(c not in merged.columns for c in cols)]
        for d in recent[-4:]:
            vals = fetch_tw_chips_day(d.date())
            if vals:
                row = pd.DataFrame(vals, index=[d])
                merged = _merge(row, merged)
    for c in cols:
        if c not in merged.columns:
            merged[c] = np.nan
    merged = merged[cols].sort_index()
    if not merged.empty:
        write_cache("chips", "TW", _final_only(merged, "TW"))
    # 回報還沒補齊的籌碼歷史（三種都補齊前，台股策略不會鎖定）
    gaps = [f"{name}（{why}）" for name, col, first in CHIP_SETS
            if (why := chip_history_gap(merged, col, max(pd.Timestamp(start), pd.Timestamp(first))))]
    if gaps:
        _status("warn", "籌碼歷史尚未補齊：" + "；".join(gaps) + "。每次執行會自動補抓，補齊前台股策略先不鎖定")
    return merged


# ----------------------------------------------------------------------------
# 期交所保證金（微台／小台／大台）
# ----------------------------------------------------------------------------
TAIFEX_MARGIN_URL = "https://www.taifex.com.tw/cht/5/indexMarging"
FUT_NAMES = {"TX": "臺股期貨", "MTX": "小型臺指", "TMF": "微型臺指期貨"}


def parse_taifex_margins(html: str) -> dict:
    """期交所「保證金一覽表－股價指數類」→ {代碼: {margin 原始, maint 維持, settle 結算}}。"""
    import re

    txt = re.sub(r"<[^>]+>", " ", html)
    txt = re.sub(r"\s+", " ", txt)
    out = {}
    for code, name in FUT_NAMES.items():
        m = re.search(rf"(?<!客製化){name} ([\d,]+) ([\d,]+) ([\d,]+)", txt)
        if m:
            a, b, c = (int(x.replace(",", "")) for x in m.groups())  # 欄位順序：結算、維持、原始
            if c >= b >= a > 0:
                out[code] = {"margin": c, "maint": b, "settle": a}
    upd = re.search(r"更新日期[:：]\s*(\d{4}/\d{2}/\d{2})", txt)
    return {"contracts": out, "date": upd.group(1) if upd else None}


def get_futures_margins(mode: str = "full") -> dict:
    p = STATE_DIR / "futures_margin.json"
    cached = {}
    if p.exists():
        try:
            cached = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cached = {}
    today = datetime.now(TZ_TW).strftime("%Y-%m-%d")
    if mode == "offline" or cached.get("fetched") == today:
        return cached
    try:
        r = requests.get(TAIFEX_MARGIN_URL, headers=UA, timeout=30)
        res = parse_taifex_margins(r.text)
        if res["contracts"]:
            out = {"fetched": today, "date": res["date"] or today, "contracts": res["contracts"]}
            for v in out["contracts"].values():
                v["date"] = out["date"]
            p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            return out
        _status("warn", "期交所保證金表格式不符，沿用 settings.yaml 的保證金")
    except Exception as e:  # noqa: BLE001
        log.warning("期交所保證金抓取失敗：%s", e)
    return cached


# ----------------------------------------------------------------------------
# 一次載入全部
# ----------------------------------------------------------------------------
def load_all(settings: dict, mode: str = "full") -> dict:
    STATUS.clear()
    start = settings.get("backtest", {}).get("history_start", "1990-01-01")
    out: dict = {"markets": {}, "assets": {}, "extra": {}, "mode": mode}

    for mk, m in settings["markets"].items():
        idx = get_price(m["index"], mode, start)
        # 盤中（台北 09:00 的台股、23:00／23:30 的美股）：今天的K棒還沒收盤 → 不進模型，只做盤中預警
        idx, live_bar = split_partial(idx, market_of(m["index"]))
        chips = None
        if m.get("chips") and mk == "TW":
            try:
                chips = get_tw_chips(mode, index_dates=idx.index if not idx.empty else None)
            except Exception as e:  # noqa: BLE001
                _status("warn", f"台股籌碼資料失敗：{e}")
        man = _manual(m["index"])
        out["markets"][mk] = {
            "index": idx, "chips": chips, "live": live_bar,
            # 使用者自備 CSV 涵蓋的範圍（README 註明資料來源用）
            "manual": None if man.empty else [man.index[0].strftime("%Y-%m-%d"),
                                              man.index[-1].strftime("%Y-%m-%d"), int(len(man))],
        }

    for code, h in settings["holdings"].items():
        out["assets"][code] = get_price(h["yahoo"], mode, start)
        und = h.get("underlying")
        if und and und not in out["assets"]:
            out["assets"][und] = get_price(und, mode, start)

    for sym in settings.get("extra_watch", {}):
        if sym in ("^VIX",):
            continue
        if sym in out["assets"]:
            out["extra"][sym] = out["assets"][sym]
        else:
            out["extra"][sym] = get_price(sym, mode, start)

    vix = get_price("^VIX", mode, start)
    out["vix"] = vix["Close"] if not vix.empty else pd.Series(dtype=float)
    out["extra"]["^VIX"] = vix
    v3 = get_price("^VIX3M", mode, "2006-01-01")
    out["vix3m"] = v3["Close"] if not v3.empty else pd.Series(dtype=float)
    fx = out["extra"].get("TWD=X")
    if fx is None or fx.empty:
        fx = get_price("TWD=X", mode, "2000-01-01")
    out["fx"] = fx["Close"] if fx is not None and not fx.empty else pd.Series(dtype=float)
    out["rf"] = get_rf(mode)
    out["hy"] = get_fred_cached("BAMLH0A0HYM2", mode)
    out["t10y2y"] = get_fred_cached("T10Y2Y", mode)
    if (settings.get("futures") or {}).get("enabled"):
        try:
            out["futures_margin"] = get_futures_margins(mode)
        except Exception as e:  # noqa: BLE001
            _status("warn", f"期貨保證金更新失敗：{e}")
    out["status"] = list(STATUS)
    out["asof"] = datetime.now(TZ_TW)
    return out


def latest_date_str(df: pd.DataFrame | pd.Series | None) -> str:
    if df is None or len(df) == 0:
        return "—"
    return pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")


def dump_status_json(path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(STATUS, f, ensure_ascii=False, indent=1)
