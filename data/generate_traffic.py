"""
Synthetic website-traffic generator. Author: Avatar Putra Sigit.

Produces 90 days of realistic daily traffic, broken down by acquisition
source, and writes it to ``data/traffic_data.csv``. Characteristics:

- Gradual growth trend: ~1000 -> ~1500 visitors/day over the window.
- Weekly seasonality: weekends run lighter than weekdays.
- 3-5 random "viral" spike days.
- Four sources (organic, social, direct, referral), so the file has
  90 days x 4 sources = 360 rows.

Columns: date, visitors, page_views, bounce_rate, source.
Reproducible via numpy seed=42.

Run with: ``python data/generate_traffic.py``
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
OUT_PATH: str = os.path.join(BASE_DIR, "traffic_data.csv")

SOURCES: List[str] = ["organic", "social", "direct", "referral"]
# Share of daily visitors per source (sums to 1.0).
SOURCE_SHARE: Dict[str, float] = {
    "organic": 0.45,
    "social": 0.25,
    "direct": 0.20,
    "referral": 0.10,
}
N_DAYS: int = 90
SEED: int = 42


def generate_traffic() -> pd.DataFrame:
    """Generate the 90-day, per-source traffic DataFrame.

    Returns:
        Long-format DataFrame with columns date, visitors, page_views,
        bounce_rate, source (360 rows).
    """
    try:
        rng = np.random.default_rng(SEED)
        start = pd.Timestamp("2026-01-01")
        dates = pd.date_range(start, periods=N_DAYS, freq="D")

        # Linear growth trend 1000 -> 1500.
        trend = np.linspace(1000.0, 1500.0, N_DAYS)
        # Weekend dip (~25% lower on Sat/Sun).
        weekday = dates.weekday.to_numpy()
        weekend_factor = np.where(weekday >= 5, 0.75, 1.0)
        # Daily noise.
        noise = rng.normal(0.0, 40.0, N_DAYS)
        daily_total = trend * weekend_factor + noise

        # 3-5 viral spike days (1.5x - 2.5x).
        n_spikes = int(rng.integers(3, 6))
        spike_idx = rng.choice(np.arange(N_DAYS), size=n_spikes, replace=False)
        for idx in spike_idx:
            daily_total[idx] *= rng.uniform(1.5, 2.5)

        daily_total = np.clip(daily_total, 200.0, None)

        records: List[Dict[str, object]] = []
        for i, date in enumerate(dates):
            total = daily_total[i]
            for source in SOURCES:
                share = SOURCE_SHARE[source] * rng.uniform(0.85, 1.15)
                visitors = int(round(total * share))
                pages_per_visit = rng.uniform(2.0, 4.0)
                page_views = int(round(visitors * pages_per_visit))
                bounce_rate = round(float(np.clip(rng.normal(0.5, 0.1), 0.2, 0.85)), 3)
                records.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "visitors": visitors,
                        "page_views": page_views,
                        "bounce_rate": bounce_rate,
                        "source": source,
                    }
                )
        return pd.DataFrame(records)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[ERROR] Traffic generation failed: {exc}")
        return pd.DataFrame(columns=["date", "visitors", "page_views", "bounce_rate", "source"])


def main() -> None:
    """Generate and save the traffic dataset."""
    try:
        df = generate_traffic()
        if df.empty:
            raise SystemExit(1)
        os.makedirs(BASE_DIR, exist_ok=True)
        df.to_csv(OUT_PATH, index=False)
        print(f"[OK] Saved {len(df)} rows ({N_DAYS} days x {len(SOURCES)} sources) to {OUT_PATH}")
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[ERROR] Failed to write traffic data: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
