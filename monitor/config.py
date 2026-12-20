"""設定檔與路徑。"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
STATE_DIR = DATA_DIR / "state"
RESULTS_DIR = ROOT / "backtest_results"
IMG_DIR = ROOT / "docs" / "img"
TRANSACTIONS_FILE = DATA_DIR / "transactions.yaml"
LEGACY_TRANSACTIONS_FILE = DATA_DIR / "transactions.csv"  # 舊格式（仍可讀）
SELECTED_FILE = CONFIG_DIR / "strategy_selected.json"

TZ_TW = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")

for _d in (CACHE_DIR, STATE_DIR, RESULTS_DIR, IMG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_settings(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_selected() -> dict:
    if SELECTED_FILE.exists():
        with open(SELECTED_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_selected(sel: dict) -> None:
    with open(SELECTED_FILE, "w", encoding="utf-8") as f:
        json.dump(sel, f, ensure_ascii=False, indent=2)


def now_tw() -> datetime:
    return datetime.now(TZ_TW)


def env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default

