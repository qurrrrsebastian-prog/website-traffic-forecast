"""Generate 365 days of synthetic website traffic for ratukarmel.com.

The series embeds realistic structure for forecasting practice:
weekends run lower, the last 5 days of each month spike, and traffic
trends upward ~5% per month. Saved to ``data/traffic.csv`` in Prophet's
expected ``ds``/``y`` format plus supporting columns.
"""

from __future__ import annotations

import calendar
import os
import random
from datetime import date, timedelta
from typing import Dict, List

import pandas as pd

SEED: int = 42
N_DAYS: int = 365
START_DATE: date = date(2025, 1, 1)
BASE_VIEWS: float = 1200.0
MONTHLY_GROWTH: float = 0.05  # ~5% upward trend per month.

SOURCES: List[str] = ["organic", "direct", "social", "referral", "paid"]


def daily_views(day: date, day_index: int) -> float:
    """Compute expected page views for one day.

    Args:
        day: Calendar date.
        day_index: Days elapsed since the series start.

    Returns:
        Expected page views before random noise.
    """
    try:
        views = BASE_VIEWS * (1 + MONTHLY_GROWTH) ** (day_index / 30.44)

        # Weekends run 25-35% lower than weekdays.
        if day.weekday() >= 5:
            views *= random.uniform(0.65, 0.75)

        # Month-end (last 5 days) spikes 20-35% — payday browsing effect.
        days_in_month = calendar.monthrange(day.year, day.month)[1]
        if day.day > days_in_month - 5:
            views *= random.uniform(1.20, 1.35)

        return views
    except (ValueError, OverflowError) as exc:
        print(f"[WARN] Falling back to base views for {day}: {exc}")
        return BASE_VIEWS


def generate_row(day: date, day_index: int) -> Dict[str, object]:
    """Generate one daily traffic record.

    Args:
        day: Calendar date.
        day_index: Days elapsed since the series start.

    Returns:
        Dict with ds, y, unique_visitors, bounce_rate, and source.
    """
    try:
        expected = daily_views(day, day_index)
        page_views = max(50, int(random.gauss(expected, expected * 0.08)))
        unique_visitors = int(page_views * random.uniform(0.55, 0.75))
        bounce_rate = round(random.uniform(0.35, 0.65), 3)
        return {
            "ds": day.isoformat(),
            "y": page_views,
            "unique_visitors": unique_visitors,
            "bounce_rate": bounce_rate,
            "source": random.choices(SOURCES, weights=[45, 20, 18, 10, 7])[0],
        }
    except (ValueError, TypeError) as exc:
        print(f"[WARN] Failed to generate row for {day}: {exc}")
        return {
            "ds": day.isoformat(),
            "y": int(BASE_VIEWS),
            "unique_visitors": int(BASE_VIEWS * 0.65),
            "bounce_rate": 0.5,
            "source": "organic",
        }


def main() -> None:
    """Generate the traffic dataset and save it next to this script."""
    try:
        random.seed(SEED)
        rows = [
            generate_row(START_DATE + timedelta(days=i), i) for i in range(N_DAYS)
        ]
        df = pd.DataFrame(rows)

        out_dir = os.path.dirname(os.path.abspath(__file__))
        out_path = os.path.join(out_dir, "traffic.csv")
        df.to_csv(out_path, index=False)
        print(f"[OK] Generated {len(df)} days of traffic -> {out_path}")
        print(
            f"     Range: {df['y'].min()} - {df['y'].max()} views/day, "
            f"mean {df['y'].mean():.0f}"
        )
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
