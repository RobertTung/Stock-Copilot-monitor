"""持股與交易紀錄：讀取 data/transactions.yaml → 計算持股、成本、損益、現金、RSU 自動歸屬、操作建議。

交易紀錄每筆一行：  - 日期, 代號, 動作, 數量, 價格, 手續費, 備註（舊的 CSV 格式也能讀）
  action：
    INIT      期初持股（只加股數與成本，不動用現金）
    BUY       買進（扣該標的資金池現金；現金不足時自動視為外部入金）
    SELL      賣出（所得存入該標的資金池；MU 存入 CASH_MU）
    DEPOSIT   現金存入（symbol 填 CASH_TW / CASH_US，shares 填金額，price 填 1）
    WITHDRAW  現金提出
    VEST      RSU 歸屬 / ESPP 入帳（加股數，price 為成本，可填 0）
    DIV       現金股利（shares 填金額，price 填 1，存入該標的資金池）
    SPLIT     分割／合併（shares 填比例，例如 1 拆 2 填 2；10 合 1 填 0.1）
    SHORT     期貨空單建倉（symbol 填 TMF 微台／MTX 小台，shares 填口數，price 填成交點數，
              fee 填手續費＋期交稅，note 填合約月份如 202701）
    COVER     期貨空單回補（同上；損益＝(建倉均價 − 回補點數) × 口數 × 每點價值，計入 CASH_TW）
  數量欄可寫 50000、50,000、50張（自動 ×1000）、11口、590股。
"""
from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from .config import LEGACY_TRANSACTIONS_FILE, ROOT, TRANSACTIONS_FILE

ACTIONS = ["BUY", "SELL", "INIT", "DEPOSIT", "WITHDRAW", "VEST", "DIV", "SPLIT", "SHORT", "COVER"]
FUT_ACTIONS = ("SHORT", "COVER")
TX_COLS = ["date", "symbol", "action", "shares", "price", "fee", "note"]


def _qty(v) -> float:
    """數量欄：50000、50,000、50張（×1000）、11口、590股 都可以。"""
    s = str(v if v is not None else "").strip().replace(",", "").replace(" ", "").replace("\u3000", "")
    if s in ("", "nan", "None"):
        return 0.0
    mul = 1.0
    if s.endswith("張"):
        s, mul = s[:-1], 1000.0
    elif s.endswith(("股", "口")):
        s = s[:-1]
    try:
        return float(s) * mul
    except ValueError:
        return float("nan")


def _tx_rows(text: str) -> list[list[str]]:
    """交易紀錄文字 → 每筆 7 欄。支援 YAML 清單（- 日期, 代號, …）與舊的 CSV；# 開頭為說明。"""
    import csv

    rows = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            line = line[1:].strip()
        elif line.endswith(":") and "," not in line:  # 例如「trades:」
            continue
        if not line:
            continue
        row = [x.strip().strip('"').strip("'").strip() for x in next(csv.reader([line], skipinitialspace=True))]
        if row and row[0].lower() in ("date", "日期"):
            continue  # 標題列
        if len(row) > 7:  # 備註裡有逗號 → 併回備註
            row = row[:6] + [", ".join(row[6:])]
        if len(row) < 4:
            continue
        rows.append(row + [""] * (7 - len(row)))
    return rows


def _read_any(p) -> str:
    raw = open(p, "rb").read()
    for enc in ("utf-8-sig", "cp950", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_transactions(text_or_path) -> pd.DataFrame:
    if isinstance(text_or_path, str) and "\n" in text_or_path:
        text = text_or_path
    else:
        p = text_or_path or TRANSACTIONS_FILE
        if not os.path.exists(str(p)) and not text_or_path and LEGACY_TRANSACTIONS_FILE.exists():
            p = LEGACY_TRANSACTIONS_FILE
        text = _read_any(p) if os.path.exists(str(p)) else ""
    df = pd.DataFrame(_tx_rows(text), columns=TX_COLS) if text else pd.DataFrame(columns=TX_COLS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["symbol"] = df["symbol"].fillna("").astype(str).str.strip().str.upper()
    df["action"] = df["action"].fillna("").astype(str).str.strip().str.upper()
    df["shares"] = df["shares"].map(_qty).fillna(0.0)
    for c in ("price", "fee"):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0.0)
    df["note"] = df["note"].fillna("").astype(str)
    df = df[df["date"].notna() & (df["symbol"] != "") & df["action"].isin(ACTIONS)]
    return df.reset_index(drop=True)


def _fmt_num(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    if v != v:
        return ""
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def to_csv_text(df: pd.DataFrame) -> str:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    for c in ("shares", "price", "fee"):
        out[c] = out[c].map(_fmt_num)
    return out[TX_COLS].to_csv(index=False, lineterminator="\n")


def load_vest_schedule(settings: dict) -> pd.DataFrame:
    """RSU 歸屬時程：settings.yaml → rsu.schedule（歸屬日: 股數）；也相容舊的 CSV 檔。"""
    r = settings.get("rsu", {}) or {}
    sym = r.get("symbol", "MU")
    cols = ["vest_date", "symbol", "shares", "note"]
    rows = []
    sch = r.get("schedule")
    if isinstance(sch, dict):
        rows = [{"vest_date": str(d), "symbol": sym, "shares": q, "note": "RSU"} for d, q in sch.items()]
    elif isinstance(sch, list):
        for x in sch:
            if isinstance(x, dict):
                rows += [{"vest_date": str(d), "symbol": sym, "shares": q, "note": "RSU"} for d, q in x.items()]
            else:
                parts = [t.strip() for t in str(x).split(",")]
                if len(parts) >= 2:
                    rows.append({"vest_date": parts[0], "symbol": sym, "shares": parts[1], "note": "RSU"})
    elif r.get("schedule_file") and (ROOT / r["schedule_file"]).exists():
        rows = pd.read_csv(ROOT / r["schedule_file"]).to_dict("records")
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    df["vest_date"] = pd.to_datetime(df["vest_date"], errors="coerce")
    df["symbol"] = df["symbol"].fillna(sym)
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0)
    return df[df["vest_date"].notna()].sort_values("vest_date").reset_index(drop=True)


@dataclass
class Position:
    code: str
    shares: float = 0.0
    cost: float = 0.0          # 剩餘持股的總成本
    realized: float = 0.0
    vested_auto: float = 0.0

    @property
    def avg_cost(self) -> float:
        return self.cost / self.shares if self.shares > 0 else 0.0


@dataclass
class FutPos:
    """期貨空單部位（只做空）。"""
    symbol: str
    contracts: float = 0.0     # 未平倉空單口數
    avg_price: float = 0.0     # 建倉均價（點）
    realized: float = 0.0      # 已實現損益（元，已扣手續費＋稅）
    fees: float = 0.0
    month: str = ""            # 最近一次建倉的合約月份（備註欄）
    trades: int = 0


@dataclass
class Book:
    positions: dict = field(default_factory=dict)
    cash: dict = field(default_factory=dict)
    external_in: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    futures: dict = field(default_factory=dict)


def fut_specs(settings: dict) -> dict:
    from .hedge import fut_cfg

    return fut_cfg(settings)["specs"]


def _month_of(note) -> str:
    import re

    m = re.search(r"(20\d{2})[/-]?(0[1-9]|1[0-2])", str(note or ""))
    return f"{m.group(1)}{m.group(2)}" if m else ""


def build_book(tx: pd.DataFrame, settings: dict, asof: date | None = None) -> Book:
    holdings = settings["holdings"]
    book = Book()
    for code in holdings:
        book.positions[code] = Position(code)
    for acct in settings.get("cash_accounts", {}):
        book.cash[acct] = 0.0
        book.external_in[acct] = 0.0
    asof_ts = pd.Timestamp(asof or date.today())

    rows = tx[tx["date"] <= asof_ts].copy()
    # RSU 自動歸屬
    if settings.get("rsu", {}).get("auto_vest", True):
        vs = load_vest_schedule(settings)
        manual = set(zip(rows.loc[rows["action"] == "VEST", "date"], rows.loc[rows["action"] == "VEST", "symbol"]))
        add = []
        for _, v in vs[vs["vest_date"] <= asof_ts].iterrows():
            if (v["vest_date"], v["symbol"]) not in manual:
                add.append({"date": v["vest_date"], "symbol": v["symbol"], "action": "VEST", "shares": v["shares"],
                            "price": 0.0, "fee": 0.0, "note": "RSU 自動歸屬"})
        if add:
            rows = pd.concat([rows, pd.DataFrame(add)], ignore_index=True)
    order = {"INIT": 0, "DEPOSIT": 1, "VEST": 2, "SPLIT": 3, "BUY": 4, "SELL": 5, "DIV": 6, "WITHDRAW": 7,
             "SHORT": 8, "COVER": 8}
    specs = fut_specs(settings)
    fut_acct = (settings.get("futures") or {}).get("cash_account", "CASH_TW")
    rows["_o"] = rows["action"].map(order).fillna(9)
    rows = rows.sort_values(["date", "_o"], kind="stable")

    for _, r in rows.iterrows():
        sym, act, q, p, fee = r["symbol"], r["action"], float(r["shares"]), float(r["price"]), float(r["fee"])
        if act in ("DEPOSIT", "WITHDRAW"):
            acct = sym if sym in book.cash else None
            if acct is None:
                book.notes.append(f"未知的現金帳戶 {sym}（請用 {', '.join(book.cash)}）")
                continue
            amt = q * (p if p else 1.0)
            book.cash[acct] += amt if act == "DEPOSIT" else -amt
            continue
        if act in FUT_ACTIONS or str(sym).upper() in specs:
            sym = str(sym).upper()
            if sym not in specs or act not in FUT_ACTIONS:
                book.notes.append(f"期貨請用 SHORT／COVER，商品代碼 {'/'.join(specs)}（收到 {sym} {act}）")
                continue
            fp = book.futures.setdefault(sym, FutPos(sym))
            mult = float(specs[sym]["mult"])
            if act == "SHORT":
                fp.avg_price = (fp.avg_price * fp.contracts + p * q) / (fp.contracts + q) if fp.contracts + q > 0 else p
                fp.contracts += q
                fp.fees += fee
                fp.realized -= fee
                fp.trades += 1
                fp.month = _month_of(r.get("note")) or fp.month
                if fut_acct in book.cash:
                    book.cash[fut_acct] -= fee
            else:
                if q > fp.contracts + 1e-9:
                    book.notes.append(f"{sym} 回補 {q:g} 口超過持有 {fp.contracts:g} 口，以持有口數計算")
                    q = fp.contracts
                pnl = (fp.avg_price - p) * q * mult - fee
                fp.realized += pnl
                fp.fees += fee
                fp.contracts -= q
                fp.trades += 1
                if fp.contracts <= 1e-9:
                    fp.contracts, fp.avg_price = 0.0, 0.0
                if fut_acct in book.cash:
                    book.cash[fut_acct] += pnl  # 價差損益（已扣手續費＋稅）入帳
            continue
        if sym not in book.positions:
            book.positions[sym] = Position(sym)
            book.notes.append(f"{sym} 不在 settings.yaml 的 holdings 中（仍會計算持股，但不會給操作建議）")
        pos = book.positions[sym]
        acct = holdings.get(sym, {}).get("cash_account")
        if act == "INIT":
            pos.shares += q
            pos.cost += q * p + fee
        elif act == "VEST":
            pos.shares += q
            pos.cost += q * p
            if r.get("note") == "RSU 自動歸屬":
                pos.vested_auto += q
        elif act == "BUY":
            pos.shares += q
            pos.cost += q * p + fee
            if acct:
                book.cash[acct] -= q * p + fee
                if book.cash[acct] < -1e-6:
                    book.external_in[acct] += -book.cash[acct]
                    book.cash[acct] = 0.0
        elif act == "SELL":
            q = min(q, pos.shares) if pos.shares > 0 else q
            avg = pos.avg_cost
            pos.realized += q * (p - avg) - fee
            pos.cost -= q * avg
            pos.shares -= q
            if acct:
                book.cash[acct] += q * p - fee
        elif act == "DIV":
            if acct:
                book.cash[acct] += q * (p if p else 1.0)
        elif act == "SPLIT" and q > 0:
            pos.shares *= q
    return book


def futures_valuation(book: Book, settings: dict, mark: float) -> dict:
    """期貨空單未實現損益（以加權指數收盤估算；實際期貨價有正／逆價差，約差 0～1%）。"""
    specs = fut_specs(settings)
    rows, unreal = [], 0.0
    for sym, fp in book.futures.items():
        mult = float(specs.get(sym, {}).get("mult", 10))
        u = (fp.avg_price - mark) * fp.contracts * mult if fp.contracts > 0 and mark == mark else 0.0
        unreal += u
        rows.append({"symbol": sym, "name": specs.get(sym, {}).get("name", sym), "contracts": fp.contracts,
                     "avg_price": fp.avg_price, "mark": mark, "unrealized": u, "realized": fp.realized,
                     "month": fp.month, "notional": fp.contracts * mult * mark if mark == mark else float("nan"),
                     "margin": fp.contracts * float(specs.get(sym, {}).get("margin", 0))})
    return {"rows": rows, "unrealized": unreal,
            "open": {r["symbol"]: {"contracts": r["contracts"], "month": r["month"]} for r in rows if r["contracts"] > 0}}


def last_price(df: pd.DataFrame | None) -> tuple[float, str]:
    if df is None or len(df) == 0:
        return float("nan"), "—"
    return float(df["Close"].iloc[-1]), pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")


def valuation(book: Book, settings: dict, prices: dict, fx: float) -> pd.DataFrame:
    rows = []
    for code, pos in book.positions.items():
        h = settings["holdings"].get(code, {})
        px, d = prices.get(code, (float("nan"), "—"))
        cur = h.get("currency", "USD")
        value = pos.shares * px if px == px else float("nan")
        upl = value - pos.cost if value == value else float("nan")
        rows.append({
            "code": code, "name": h.get("name", code), "market": h.get("market", ""), "currency": cur,
            "shares": pos.shares, "lots": pos.shares / h.get("lot", 1) if h.get("lot", 1) > 1 else None,
            "avg_cost": pos.avg_cost, "price": px, "price_date": d, "value": value, "cost": pos.cost,
            "upl": upl, "upl_pct": (upl / pos.cost) if pos.cost > 0 else (float("nan") if pos.shares == 0 else None),
            "realized": pos.realized,
            "value_twd": value * (fx if cur == "USD" else 1.0) if value == value else float("nan"),
        })
    return pd.DataFrame(rows)


def suggestions(book: Book, settings: dict, prices: dict, market_state: dict, extra_cash: dict | None = None) -> list[dict]:
    """依各市場模型目標部位，算出每檔要買/賣多少。extra_cash＝各資金池額外權益（例如期貨空單未實現損益）。"""
    min_reb = float(settings.get("action", {}).get("min_rebalance_pct", 0.04))
    out = []
    sleeves: dict = {}
    for code, h in settings["holdings"].items():
        if h.get("sell_only"):
            continue
        sleeves.setdefault((h["market"], h.get("cash_account")), []).append(code)
    for (mk, acct), codes in sleeves.items():
        ms = market_state.get(mk)
        if not ms:
            continue
        tgt = float(ms["target"])
        vals = {c: book.positions[c].shares * prices.get(c, (np.nan,))[0] for c in codes}
        cash = book.cash.get(acct, 0.0) + float((extra_cash or {}).get(acct, 0.0))
        invested = sum(v for v in vals.values() if v == v)
        sleeve = invested + cash
        wsum = sum(settings["holdings"][c].get("sleeve_weight", 1.0) for c in codes) or 1.0
        actual = invested / sleeve if sleeve > 0 else 0.0
        for c in codes:
            h = settings["holdings"][c]
            px = prices.get(c, (np.nan,))[0]
            lot = int(h.get("lot", 1))
            shares = book.positions[c].shares
            w = h.get("sleeve_weight", 1.0) / wsum
            tv = tgt * sleeve * w
            tshares = math.floor(tv / px / lot) * lot if px == px and px > 0 else shares
            delta = tshares - shares
            gap = (delta * px) / sleeve if sleeve > 0 and px == px else 0.0
            if abs(gap) < min_reb or delta == 0:
                act, qty = "HOLD", 0
            elif delta < 0 and h.get("can_sell", True):
                act, qty = "SELL", -delta
            elif delta > 0 and h.get("can_buy", True):
                act, qty = "BUY", delta
            else:
                act, qty = "HOLD", 0
            unit = h.get("unit", "股")
            qty_txt = f"{qty / lot:,.0f} {unit}" if lot > 1 else f"{qty:,.0f} {unit}"
            out.append({
                "code": c, "market": mk, "action": act, "qty": qty, "qty_text": qty_txt,
                "price": px, "amount": qty * px if px == px else np.nan, "currency": h.get("currency"),
                "target_pct": tgt, "actual_pct": actual, "sleeve_value": sleeve, "cash": cash,
                "asset_actual_pct": (vals[c] / sleeve) if sleeve > 0 else 0.0, "asset_target_pct": tgt * w,
            })
    # 只賣不買（MU）
    for code, h in settings["holdings"].items():
        if not h.get("sell_only"):
            continue
        ms = market_state.get(h["market"], {})
        sh = book.positions.get(code, Position(code)).shares
        px = prices.get(code, (np.nan,))[0]
        defensive = ms.get("mode") == "DEF"
        exit_today = any(e["kind"] in ("crash_exit", "bear_exit") for e in ms.get("today_events", []))
        if sh > 0 and (defensive or exit_today):
            act, qty = "SELL", sh
        else:
            act, qty = "HOLD", 0
        out.append({"code": code, "market": h["market"], "action": act, "qty": qty,
                    "qty_text": f"{qty:,.0f} 股", "price": px, "amount": qty * px if px == px else np.nan,
                    "currency": h.get("currency"), "target_pct": None, "actual_pct": None,
                    "sell_only": True, "defensive": defensive})
    return out


def upcoming_vests(settings: dict, asof: date | None = None, n: int = 6) -> pd.DataFrame:
    vs = load_vest_schedule(settings)
    t = pd.Timestamp(asof or date.today())
    return vs[vs["vest_date"] > t].head(n)
