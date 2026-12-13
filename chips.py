# -*- coding: utf-8 -*-
"""
每日籌碼資料（只顯示在畫面上，不參與進出場訊號——這些資料沒有足夠長的免費歷史可以回測）。
來源都是官方公開資料，不需要帳號或金鑰：
- 證交所：三大法人買賣金額（BFI82U）、信用交易統計／融資餘額（MI_MARGN）
- 期交所 OpenAPI：三大法人期貨未平倉（臺股期貨／外資及陸資）、臺指選擇權 Put/Call 比
抓不到時（網站維護、假日、海外連線被限制）只會在畫面上註明，不影響其他功能。
"""

from __future__ import annotations

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (personal stock monitor)", "Accept": "application/json"}
TIMEOUT = 8
URL_INST = "https://" + "https://twse.com.tw/rwd/zh/fund/BFI82U"
URL_MARGIN = "https://" + "https://twse.com.tw/rwd/zh/marginTrading/MI_MARGN"
URL_FUT = "https://" + "https://taifex.com.tw/v1/MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheContract"
URL_PCR = "https://" + "https://taifex.com.tw/v1/PutCallRatio"


def _num(x) -> float:
    try:
        return float(str(x).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return float("nan")


def _date(s) -> str:
    s = str(s or "").replace("/", "").replace("-", "").strip()
    return f"{s[4:6]}/{s[6:8]}" if len(s) == 8 and s.isdigit() else str(s)


def _get(url, params=None):
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


# 解析（與網路分開，方便測試）
def parse_institutional(j: dict) -> dict:
    """證交所三大法人買賣金額（單位：元 → 億元）。"""
    if not isinstance(j, dict) or j.get("stat") != "OK" or not j.get("data"):
        raise ValueError(f"三大法人資料異常：{(j or {}).get('stat') if isinstance(j, dict) else j}")
    rows = [(str(r[0]).replace(" ", ""), _num(r[-1]) / 1e8) for r in j["data"]]
    foreign = sum(v for k, v in rows if k.startswith("外資及陸資"))
    trust = sum(v for k, v in rows if k.startswith("投信"))
    dealer = sum(v for k, v in rows if k.startswith("自營商"))
    total = next((v for k, v in rows if k.startswith("合計")), foreign + trust + dealer)
    return {"date": _date(j.get("date")), "foreign": foreign, "trust": trust, "dealer": dealer, "total": total}


def parse_margin(j: dict) -> dict:
    """證交所信用交易統計：融資金額（仟元 → 億元）。前日餘額為正式數字，今日餘額為初值。"""
    if not isinstance(j, dict) or j.get("stat") != "OK":
        raise ValueError(f"融資資料異常：{(j or {}).get('stat') if isinstance(j, dict) else j}")
    tables = list(j.get("tables") or [])
    if j.get("creditList"):
        tables.append({"data": j["creditList"]})
    for t in tables:
        for r in (t or {}).get("data") or []:
            if r and "融資金額" in str(r[0]).replace(" ", ""):
                prev, today = _num(r[-2]), _num(r[-1])
                return {"date": _date(j.get("date")), "balance": today / 1e5, "change": (today - prev) / 1e5}
    raise ValueError("找不到融資金額")


def _norm(d: dict) -> dict:
    return {str(k).replace(" ", ""): v for k, v in d.items()}


def parse_futures(j) -> dict:
    """期交所三大法人（各期貨契約）：臺股期貨 × 外資及陸資 的未平倉淨口數與當日淨交易口數。
    當日淨交易口數＝未平倉淨口數的變化（買進 +1、賣出 -1）。"""
    rows = j if isinstance(j, list) else (j or {}).get("data", [])
    for r in rows:
        r = _norm(r)
        name = str(r.get("ContractCode", "")).replace(" ", "")
        if name in ("臺股期貨", "台股期貨", "TX", "TXF") and "外資" in str(r.get("Item", "")):
            return {
                "date": _date(r.get("Date")),
                "net_oi": _num(r.get("OpenInterest(Net)")),
                "net_trade": _num(r.get("TradingVolume(Net)")),
            }
    raise ValueError("找不到外資台指期資料")


def parse_pcr(j) -> dict:
    rows = j if isinstance(j, list) else (j or {}).get("data", [])
    rows = [_norm(r) for r in rows if r]
    if not rows:
        raise ValueError("沒有 Put/Call 資料")
    r = max(rows, key=lambda x: str(x.get("Date", "")))
    return {
        "date": _date(r.get("Date")),
        "oi_ratio": _num(r.get("PutCallOIRatio%")),
        "vol_ratio": _num(r.get("PutCallVolumeRatio%")),
    }


# 抓取
def fetch_tw_chips(total_timeout: float = 15.0) -> tuple[dict, dict]:
    """回傳（籌碼 dict，錯誤 dict）。四項同時抓、各自獨立，任一項失敗或逾時都不影響其他項。"""
    from concurrent.futures import ThreadPoolExecutor, wait

    jobs = {
        "inst": lambda: parse_institutional(_get(URL_INST, {"type": "day", "response": "json"})),
        "margin": lambda: parse_margin(_get(URL_MARGIN, {"selectType": "MS", "response": "json"})),
        "fut": lambda: parse_futures(_get(URL_FUT)),
        "pcr": lambda: parse_pcr(_get(URL_PCR)),
    }
    names = {"inst": "三大法人", "margin": "融資餘額", "fut": "外資台指期", "pcr": "選擇權 P/C 比"}
    out, errors = {}, {}
    pool = ThreadPoolExecutor(max_workers=len(jobs))
    futs = {k: pool.submit(fn) for k, fn in jobs.items()}
    wait(list(futs.values()), timeout=total_timeout)
    for k, f in futs.items():
        if not f.done():
            errors[k] = f"{names[k]}：逾時"
            continue
        try:
            out[k] = f.result()
        except Exception as e:  # 網路、格式變動、假日沒資料
            errors[k] = f"{names[k]}：{type(e).__name__}"
    pool.shutdown(wait=False, cancel_futures=True)
    return out, errors
