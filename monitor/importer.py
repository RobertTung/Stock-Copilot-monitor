"""匯入自行下載的歷史日K（CSV）。

放在 data/import/ 的 CSV 會被視為「使用者提供的資料」，在它涵蓋的日期內 **優先於** 線上來源
（Yahoo / FinMind / 證交所），線上來源只負責補上更新的日期。

支援格式（自動辨識欄位名稱與編碼）：
  • Investing.com 中文：日期, 收市, 開市, 高, 低, 成交量, 升跌（%）
  • Investing.com 英文：Date, Price, Open, High, Low, Vol., Change %
  • Yahoo Finance     ：Date, Open, High, Low, Close, Adj Close, Volume
  • 證交所            ：日期(民國年), 開盤指數, 最高指數, 最低指數, 收盤指數
  • 本系統快取格式    ：Date, Open, High, Low, Close, Volume

代號判斷（檔名）：
  • 檔名開頭寫 [代號]，例如「[^TWII] 加權指數.csv」「[SOXL] 歷史.csv」→ 直接使用
  • 否則依關鍵字：加權 / TAIEX / TWII → ^TWII；費城半導體 / 費半 / SOX → ^SOX ……

用法：
  1) GitHub 網頁：把 CSV 上傳到 data/import/（Add file → Upload files），下一次 Actions 自動套用
  2) 電腦上：python -m monitor import 檔案.csv [檔案2.csv …] [--symbol ^TWII]
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, TZ_TW

log = logging.getLogger(__name__)

IMPORT_DIR = DATA_DIR / "import"
COLS = ["Open", "High", "Low", "Close", "Volume"]

# 欄位別名（比對前會轉小寫、去空白與引號）
ALIASES = {
    "Date": ["日期", "date", "交易日期", "資料日期", "時間", "datetime"],
    "Close": ["收市", "收盤", "收盤價", "收盤指數", "收市價", "close", "price", "價格", "最新價"],
    "Open": ["開市", "開盤", "開盤價", "開盤指數", "開市價", "open"],
    "High": ["高", "最高", "最高價", "最高指數", "high"],
    "Low": ["低", "最低", "最低價", "最低指數", "low"],
    "Volume": ["成交量", "成交股數", "volume", "vol.", "vol"],
}

# (關鍵字或正規式, 代號)；由上往下比對，先比對較長、較特定的代號
SYMBOL_HINTS: list[tuple[str, str]] = [
    (r"00685L", "00685L.TW"),
    (r"SOXL", "SOXL"),
    (r"(?<![A-Z])MUU(?![A-Z])", "MUU"),
    (r"加權|TAIEX|TWII|TSEC", "^TWII"),
    (r"費城半導體|費半|PHLX|(?<![A-Z])SOX(?![A-Z])", "^SOX"),
    (r"VIX3M", "^VIX3M"),
    (r"(?<![A-Z])VIX(?![A-Z])|恐慌指數", "^VIX"),
    (r"標普|S&P|SPX|GSPC", "^GSPC"),
    (r"那斯達克|NASDAQ|IXIC", "^IXIC"),
    (r"美光|(?<![A-Z])MU(?![A-Z])", "MU"),
]

MAX_MEDIAN_DIFF = 0.03  # 與既有資料重疊日期的收盤價中位數差異 > 3% → 可能不是同一個商品，拒絕套用


class ImportErrorCSV(ValueError):
    """CSV 無法辨識或與既有資料明顯不一致。"""


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def symbol_from_name(name: str) -> str | None:
    stem = Path(name).stem
    m = re.match(r"^\s*\[([^\]]+)\]", stem)
    if m:
        return m.group(1).strip()
    up = stem.upper()
    for pat, sym in SYMBOL_HINTS:
        if re.search(pat, up) or re.search(pat, stem):
            return sym
    return None


def _norm(s: str) -> str:
    return re.sub(r"[\s\"'\ufeff]", "", str(s)).lower()


def _to_num(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip().str.replace(",", "", regex=False).str.replace('"', "", regex=False)
    mult = pd.Series(1.0, index=t.index)
    for suf, k in (("K", 1e3), ("M", 1e6), ("B", 1e9)):
        hit = t.str.upper().str.endswith(suf)
        mult[hit] = k
        t = t.where(~hit, t.str[:-1])
    t = t.replace({"": np.nan, "-": np.nan, "--": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan})
    return pd.to_numeric(t, errors="coerce") * mult


def _to_dates(s: pd.Series) -> pd.DatetimeIndex:
    t = s.astype(str).str.strip()
    t = t.str.replace("年", "-", regex=False).str.replace("月", "-", regex=False).str.replace("日", "", regex=False)
    roc = t.str.match(r"^\d{2,3}[/-]\d{1,2}[/-]\d{1,2}$")
    if roc.any():  # 民國年 115/12/18 → 2026-12-18
        parts = t[roc].str.split(r"[/-]", expand=True)
        t = t.copy()
        t[roc] = (parts[0].astype(int) + 1911).astype(str) + "-" + parts[1] + "-" + parts[2]
    return pd.DatetimeIndex(pd.to_datetime(t, format="mixed", errors="coerce"))


def _read_text(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "cp950", "big5", "utf-16"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, skipinitialspace=True)
        except (UnicodeDecodeError, UnicodeError) as e:
            last = e
    raise ImportErrorCSV(f"無法讀取 {path.name}（編碼不明）：{last}")


def parse_price_csv(path: str | Path) -> pd.DataFrame:
    """讀取 CSV → 日K DataFrame（index=日期，欄位 Open/High/Low/Close/Volume，由舊到新）。"""
    path = Path(path)
    raw = _read_text(path)
    lookup = {_norm(c): c for c in raw.columns}
    colmap = {}
    for std, names in ALIASES.items():
        for n in names:
            if _norm(n) in lookup:
                colmap[std] = lookup[_norm(n)]
                break
    if "Date" not in colmap or "Close" not in colmap:
        raise ImportErrorCSV(f"{path.name}：找不到「日期」或「收盤」欄位（欄位：{list(raw.columns)}）")
    out = pd.DataFrame({k: _to_num(raw[colmap[k]]) for k in COLS if k in colmap and k != "Date"})
    for c in COLS:
        if c not in out:
            out[c] = np.nan
    out.index = _to_dates(raw[colmap["Date"]])
    out = out[out.index.notna() & out["Close"].notna() & (out["Close"] > 0)][COLS]
    if out.empty:
        raise ImportErrorCSV(f"{path.name}：沒有可用的資料列")
    out.index = out.index.normalize()
    out = out[~out.index.duplicated(keep="first")].sort_index()
    # 缺開高低 → 用收盤補；修正「最高 < 開收」「最低 > 開收」的少數錯誤列
    for c in ("Open", "High", "Low"):
        out[c] = out[c].fillna(out["Close"])
    out["High"] = out[["Open", "High", "Low", "Close"]].max(axis=1)
    out["Low"] = out[["Open", "High", "Low", "Close"]].min(axis=1)
    out.index.name = "Date"
    return out


# ---------------------------------------------------------------------------
# 品質檢查
# ---------------------------------------------------------------------------
def quality_report(df: pd.DataFrame, existing: pd.DataFrame | None = None) -> dict:
    r = df["Close"].pct_change()
    gaps = df.index.to_series().diff().dt.days
    rep = {
        "rows": int(len(df)),
        "start": df.index[0].strftime("%Y-%m-%d"),
        "end": df.index[-1].strftime("%Y-%m-%d"),
        "years": round((df.index[-1] - df.index[0]).days / 365.25, 2),
        "gaps_over_14d": [f"{(d - pd.Timedelta(days=int(g))).date()}→{d.date()}" for d, g in gaps[gaps > 14].items()],
        "big_moves_over_12pct": [f"{d.date()} {v:+.1%}" for d, v in r[r.abs() > 0.12].items()],
    }
    if existing is not None and not existing.empty:
        j = df.index.intersection(existing.index)
        rep["overlap_rows"] = int(len(j))
        if len(j):
            d = (df.loc[j, "Close"] / existing.loc[j, "Close"] - 1).abs()
            rep["overlap_median_diff"] = float(d.median())
            rep["overlap_max_diff"] = float(d.max())
            rep["overlap_rows_diff_over_0.5pct"] = int((d > 0.005).sum())
    return rep


def _check_consistent(name: str, rep: dict) -> None:
    if rep.get("overlap_rows", 0) >= 5 and rep.get("overlap_median_diff", 0) > MAX_MEDIAN_DIFF:
        raise ImportErrorCSV(
            f"{name}：與既有資料重疊的 {rep['overlap_rows']} 天，收盤價中位數差異 "
            f"{rep['overlap_median_diff']:.1%}，可能不是同一個商品（例如報酬指數 vs 價格指數）。"
            "確認無誤可加 --force 強制匯入")


# ---------------------------------------------------------------------------
# data/import/ 內的檔案：每次載入價格時優先套用
# ---------------------------------------------------------------------------
_PARSE_CACHE: dict[tuple, pd.DataFrame] = {}
_WARNED: set[str] = set()


def import_files(directory: Path | None = None) -> list[tuple[Path, str]]:
    d = directory or IMPORT_DIR
    if not d.exists():
        return []
    out = []
    for p in sorted(d.iterdir()):
        if not p.name.lower().endswith((".csv", ".csv.gz", ".txt")) or p.name.startswith("."):
            continue
        sym = symbol_from_name(p.name)
        if sym is None:
            if p.name not in _WARNED:
                _WARNED.add(p.name)
                log.warning("data/import/%s：無法從檔名判斷代號（檔名開頭加 [代號]，例如 [^TWII]）", p.name)
            continue
        out.append((p, sym))
    return out


def manual_prices(symbol: str, directory: Path | None = None) -> pd.DataFrame:
    """回傳 data/import/ 裡屬於 symbol 的所有 CSV 合併後的日K（沒有則回傳空表）。"""
    frames = []
    for p, sym in import_files(directory):
        if sym.upper() != symbol.upper():
            continue
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if key not in _PARSE_CACHE:
            try:
                _PARSE_CACHE[key] = parse_price_csv(p)
            except Exception as e:  # noqa: BLE001 — 單一檔案壞掉不影響其他資料
                if p.name not in _WARNED:
                    _WARNED.add(p.name)
                    log.warning("data/import/%s 無法解析，已略過：%s", p.name, e)
                _PARSE_CACHE[key] = pd.DataFrame(columns=COLS)
        if not _PARSE_CACHE[key].empty:
            frames.append(_PARSE_CACHE[key])
    if not frames:
        return pd.DataFrame(columns=COLS)
    frames.sort(key=lambda x: x.index[-1])  # 重疊日期以「結束日較新」的檔案為準
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="last")].sort_index()


# ---------------------------------------------------------------------------
# 命令列：python -m monitor import 檔案.csv
# ---------------------------------------------------------------------------
def import_csv(path: str | Path, symbol: str | None = None, force: bool = False, copy: bool = True) -> dict:
    """解析 → 檢查 → 複製到 data/import/ → 合併進價格快取。回傳檢查報告。"""
    from . import data as D  # 延遲載入，避免循環 import

    path = Path(path)
    sym = symbol or symbol_from_name(path.name)
    if not sym:
        raise ImportErrorCSV(f"{path.name}：無法從檔名判斷代號，請加 --symbol（例如 --symbol ^TWII）")
    df = parse_price_csv(path)
    cached = D._clean_ohlc(D.read_cache("px", sym))
    rep = quality_report(df, cached)
    if not force:
        _check_consistent(path.name, rep)
    dest = path
    if copy:
        IMPORT_DIR.mkdir(parents=True, exist_ok=True)
        name = path.name if symbol_from_name(path.name) == sym else f"[{sym}] {path.name}"
        dest = IMPORT_DIR / name
        if path.resolve() != dest.resolve():
            shutil.copyfile(path, dest)
    merged = D._merge(df, cached)  # 匯入的資料優先
    D.write_cache("px", sym, merged)
    D._meta_set(f"import:{sym}:{dest.name}", {
        "sha1": hashlib.sha1(dest.read_bytes()).hexdigest()[:12],
        "rows": rep["rows"], "start": rep["start"], "end": rep["end"],
        "imported_at": datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M"),
    })
    rep.update({"symbol": sym, "file": dest.name, "cache_rows": int(len(merged)),
                "cache_start": merged.index[0].strftime("%Y-%m-%d"),
                "cache_end": merged.index[-1].strftime("%Y-%m-%d")})
    return rep
