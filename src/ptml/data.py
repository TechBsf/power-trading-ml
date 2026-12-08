"""Public market data for France (bidding zone FR).

Source: Energy-Charts API (Fraunhofer ISE, https://api.energy-charts.info), which republishes
EPEX SPOT day-ahead prices and ENTSO-E / RTE generation and load data (CC BY 4.0).

Since 1 Oct 2025 the SDAC day-ahead auction clears in 15-minute products. Everything is
aggregated to hourly averages so that the whole history lives on one grid.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://api.energy-charts.info"
TZ = "Europe/Paris"


def _get(endpoint: str, params: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        r = requests.get(f"{API}/{endpoint}", params=params, timeout=60)
        if r.status_code == 200:
            time.sleep(0.5)  # be polite with the public API
            return r.json()
        time.sleep(2**attempt)
    r.raise_for_status()
    return {}


def _months(start: str, end: str) -> list[tuple[str, str]]:
    edges = pd.date_range(pd.Timestamp(start).replace(day=1), pd.Timestamp(end), freq="MS")
    out = []
    for i, s in enumerate(edges):
        e = edges[i + 1] if i + 1 < len(edges) else pd.Timestamp(end)
        out.append((s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))  # overlap is de-duplicated
    return out


def _to_hourly(index_s: list[int], values: list) -> pd.Series:
    idx = pd.to_datetime(np.asarray(index_s, dtype="int64"), unit="s", utc=True)
    s = pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(), index=idx)
    return s.resample("1h").mean()


def fetch_prices(start: str, end: str) -> pd.Series:
    parts = []
    for s, e in _months(start, end):
        js = _get("price", {"bzn": "FR", "start": s, "end": e})
        parts.append(_to_hourly(js["unix_seconds"], js["price"]))
    out = pd.concat(parts)
    return out[~out.index.duplicated()].rename("price")


def fetch_fundamentals(start: str, end: str) -> pd.DataFrame:
    """Hourly load, wind and solar production (MW) for France."""
    def key_of(name: str) -> str | None:
        n = name.lower().strip()
        if n == "load":
            return "load"
        if n.startswith("wind"):
            return "wind"
        if n.startswith("solar"):
            return "solar"
        if n == "nuclear":
            return "nuclear"
        return None

    frames = []
    for s, e in _months(start, end):
        js = _get("public_power", {"country": "fr", "start": s, "end": e})
        cols: dict[str, pd.Series] = {}
        for pt in js.get("production_types", []):
            key = key_of(pt["name"])
            if key is None:
                continue
            h = _to_hourly(js["unix_seconds"], pt["data"])
            cols[key] = h if key not in cols else cols[key].add(h, fill_value=0)
        frames.append(pd.DataFrame(cols))
    out = pd.concat(frames)
    return out[~out.index.duplicated()]


def load_dataset(start: str, end: str, cache: str | Path = "data/fr_hourly.parquet") -> pd.DataFrame:
    cache = Path(cache)
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.concat([fetch_prices(start, end), fetch_fundamentals(start, end)], axis=1)
    df.index = df.index.tz_convert(TZ)
    df = df.sort_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def synthetic_dataset(days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Realistic-looking synthetic market used by tests and the offline demo."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days * 24, freq="1h", tz=TZ)
    h = np.asarray(idx.hour)
    doy = np.asarray(idx.dayofyear)
    weekend = np.asarray(idx.dayofweek >= 5)
    season = np.cos(2 * np.pi * (doy - 15) / 365)
    load = 55000 + 12000 * season + 6000 * np.sin(np.pi * (h - 6) / 14)
    load -= 5000 * weekend
    daylight = np.clip(np.sin(np.pi * (h - 6) / 13), 0, None)
    solar = daylight * (6000 + 5000 * np.sin(2 * np.pi * (doy - 80) / 365))
    wind = np.clip(8000 + 5000 * np.cumsum(rng.normal(0, 0.05, len(idx))) % 1 * 2, 500, None)
    nuclear = 42000 + 4000 * np.cos(2 * np.pi * (doy - 15) / 365)
    residual = load - solar - wind - nuclear
    price = 60 + 0.004 * residual + rng.normal(0, 8, len(idx))
    price += 15 * np.sin(np.pi * (h - 6) / 14) * (h > 6) - 10 * weekend
    return pd.DataFrame(
        {"price": price, "load": load + rng.normal(0, 800, len(idx)), "wind": wind,
         "solar": solar, "nuclear": nuclear},
        index=idx,
    )
