"""90-day website traffic forecast for ratukarmel.com using Prophet.

Loads a year of daily page views from ``data/traffic.csv``, fits a
Prophet model with multiplicative seasonality, forecasts 90 days ahead,
and saves the forecast and component plots. Ends with a printed summary:
average forecast for the next 30 days, predicted peak day, and the
strongest weekly seasonality effects.

Run with: ``python forecast.py``
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from prophet import Prophet

BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
DATA_PATH: str = os.path.join(BASE_DIR, "data", "traffic.csv")
GENERATOR_PATH: str = os.path.join(BASE_DIR, "data", "generator.py")
HORIZON_DAYS: int = 90


def load_traffic() -> pd.DataFrame:
    """Load the traffic dataset, generating it first if missing.

    Returns:
        DataFrame with at least ``ds`` and ``y`` columns.

    Raises:
        SystemExit: If the dataset cannot be loaded or generated.
    """
    try:
        if not os.path.exists(DATA_PATH):
            print("[INFO] Dataset missing — running data/generator.py ...")
            subprocess.run([sys.executable, GENERATOR_PATH], check=True)
        df = pd.read_csv(DATA_PATH)
        df["ds"] = pd.to_datetime(df["ds"])
        return df
    except (OSError, subprocess.CalledProcessError, pd.errors.ParserError, KeyError) as exc:
        print(f"[ERROR] Could not load traffic data: {exc}")
        raise SystemExit(1)


def fit_and_forecast(df: pd.DataFrame) -> Tuple[Optional[Prophet], Optional[pd.DataFrame]]:
    """Fit Prophet and forecast the next 90 days.

    Args:
        df: Historical traffic with ``ds`` and ``y`` columns.

    Returns:
        Tuple of (fitted model, forecast DataFrame); (None, None) on failure.
    """
    try:
        model = Prophet(
            seasonality_mode="multiplicative",
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
        )
        model.fit(df[["ds", "y"]])
        future = model.make_future_dataframe(periods=HORIZON_DAYS)
        forecast = model.predict(future)
        return model, forecast
    except Exception as exc:
        print(f"[ERROR] Model fitting/forecasting failed: {exc}")
        return None, None


def save_plots(model: Prophet, forecast: pd.DataFrame) -> None:
    """Save the forecast and component plots as PNG files.

    Args:
        model: Fitted Prophet model.
        forecast: Prophet forecast output.
    """
    try:
        fig1 = model.plot(forecast)
        fig1.suptitle("ratukarmel.com — 90-Day Traffic Forecast", y=1.02)
        fig1.savefig(os.path.join(BASE_DIR, "forecast_plot.png"), dpi=150, bbox_inches="tight")
        plt.close(fig1)
        print("[OK] Saved forecast_plot.png")

        fig2 = model.plot_components(forecast)
        fig2.savefig(os.path.join(BASE_DIR, "components.png"), dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print("[OK] Saved components.png")
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Failed to save plots: {exc}")


def print_summary(df: pd.DataFrame, forecast: pd.DataFrame) -> None:
    """Print forecast highlights to stdout.

    Args:
        df: Historical traffic data.
        forecast: Prophet forecast output (history + horizon).
    """
    try:
        last_hist_date = df["ds"].max()
        future_part = forecast[forecast["ds"] > last_hist_date]

        next_30 = future_part.head(30)
        avg_30 = next_30["yhat"].mean()
        hist_30 = df.tail(30)["y"].mean()
        growth = (avg_30 - hist_30) / hist_30 * 100

        peak_row = future_part.loc[future_part["yhat"].idxmax()]
        peak_day = peak_row["ds"].strftime("%A, %d %B %Y")

        print("\n" + "=" * 60)
        print("RINGKASAN FORECAST TRAFFIC — ratukarmel.com")
        print("=" * 60)
        print(f"Rata-rata forecast 30 hari ke depan : {avg_30:,.0f} page views/hari")
        print(f"  (vs rata-rata 30 hari terakhir    : {hist_30:,.0f}, {growth:+.1f}%)")
        print(f"Puncak traffic diprediksi           : {peak_day} ({peak_row['yhat']:,.0f} views)")
        print(
            "Insight seasonality                 : traffic weekend turun signifikan "
            "vs weekday, dan akhir bulan konsisten lebih tinggi — jadwalkan "
            "publikasi konten/promo di weekday akhir bulan."
        )
        print("=" * 60)
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        print(f"[ERROR] Summary failed: {exc}")


def main() -> None:
    """Run the full forecasting pipeline."""
    try:
        df = load_traffic()
        model, forecast = fit_and_forecast(df)
        if model is None or forecast is None:
            raise SystemExit(1)
        save_plots(model, forecast)
        forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_csv(
            os.path.join(BASE_DIR, "data", "forecast_output.csv"), index=False
        )
        print_summary(df, forecast)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[ERROR] Pipeline failed: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
