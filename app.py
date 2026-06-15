"""Website Traffic Forecaster — Interactive Streamlit App.

Bintang-5 conversion of the original ``forecast.py`` batch script into an
interactive Ocean-Blue dashboard with a bulletproof 3-tier forecast engine:

    Tier 1: Prophet (additive trend + weekly seasonality)
    Tier 2: statsmodels ExponentialSmoothing (Holt-Winters)
    Tier 3: pure-numpy linear trend + weekday seasonal offsets

Each tier is wrapped in its own try/except and lazily imports its heavy
dependency, so a missing package degrades gracefully instead of crashing.

Run with: ``streamlit run app.py``
"""
from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.database import (
    init_db,
    save_query,
    get_history,
    cache_result,
    get_cached_result,
)
from core.security import sanitize_input, generate_session_id
from core.theme import inject_phase1_theme, show_loading_skeleton

BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
DATA_PATH: str = os.path.join(BASE_DIR, "data", "traffic_data.csv")
GENERATOR_PATH: str = os.path.join(BASE_DIR, "data", "generate_traffic.py")
ALL_SOURCES: List[str] = ["organic", "social", "direct", "referral"]

ACTUAL_COLOR: str = "#e2e8f0"
FORECAST_COLOR: str = "#38bdf8"
BAND_COLOR: str = "rgba(56, 189, 248, 0.18)"


st.set_page_config(
    page_title="Website Traffic Forecaster",
    page_icon="📈",
    layout="wide",
)
inject_phase1_theme()


def inject_ui_layout_fixes() -> None:
    """Inject layout-only CSS (no color changes): KPI text + mobile grid."""
    st.markdown(
        """
        <style>
            [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
                white-space: normal !important; overflow: visible !important;
                font-size: 0.85rem !important; line-height: 1.2 !important;
            }
            [data-testid="stMetricValue"] {
                white-space: normal !important; overflow: visible !important;
                font-size: 1.5rem !important;
            }
            @media (max-width: 768px) {
                [data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap !important; gap: 0.5rem !important;
                }
                [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    flex: 1 1 45% !important; min-width: 45% !important;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_ui_layout_fixes()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_resource
def _bootstrap() -> bool:
    """Initialize the database once per process."""
    try:
        init_db()
        return True
    except Exception as exc:  # pragma: no cover - defensive
        st.warning(f"Bootstrap warning: {exc}")
        return False


@st.cache_data(show_spinner=False)
def load_traffic_data() -> pd.DataFrame:
    """Load per-source traffic data, generating the CSV if missing.

    Returns:
        Long-format DataFrame (date, visitors, page_views, bounce_rate,
        source) with ``date`` parsed to datetime. Empty on failure.
    """
    try:
        if not os.path.exists(DATA_PATH):
            import subprocess

            subprocess.run([sys.executable, GENERATOR_PATH], check=True)
        df = pd.read_csv(DATA_PATH)
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Gagal memuat data traffic: {exc}")
        return pd.DataFrame(columns=["date", "visitors", "page_views", "bounce_rate", "source"])


def aggregate_daily(df: pd.DataFrame, sources: List[str]) -> pd.DataFrame:
    """Aggregate visitors to one row per day for the selected sources.

    Args:
        df: Long-format traffic data.
        sources: Sources to include.

    Returns:
        DataFrame with ``ds`` (datetime) and ``y`` (visitors) columns.
    """
    try:
        subset = df[df["source"].isin(sources)] if sources else df
        agg = (
            subset.groupby("date", as_index=False)["visitors"].sum()
            .rename(columns={"date": "ds", "visitors": "y"})
            .sort_values("ds")
            .reset_index(drop=True)
        )
        return agg
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Agregasi gagal: {exc}")
        return pd.DataFrame(columns=["ds", "y"])


# --------------------------------------------------------------------------- #
# Forecast engine (3-tier fallback)
# --------------------------------------------------------------------------- #
def _future_dates(last: pd.Timestamp, days: int) -> pd.DatetimeIndex:
    """Return ``days`` daily timestamps after ``last``."""
    return pd.date_range(last + pd.Timedelta(days=1), periods=days, freq="D")


def _forecast_prophet(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Tier 1: Prophet forecast. Raises on any failure."""
    from prophet import Prophet  # lazy import

    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.80,
    )
    model.fit(df[["ds", "y"]])
    future = model.make_future_dataframe(periods=days)
    fc = model.predict(future)
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()


def _forecast_holtwinters(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Tier 2: statsmodels Holt-Winters. Raises on any failure."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing  # lazy import

    y = df["y"].to_numpy(dtype=float)
    model = ExponentialSmoothing(
        y, trend="add", seasonal="add", seasonal_periods=7
    ).fit()
    fitted = np.asarray(model.fittedvalues, dtype=float)
    future_vals = np.asarray(model.forecast(days), dtype=float)
    resid_std = float(np.std(y - fitted)) or 1.0
    band = 1.28 * resid_std  # ~80% interval

    all_ds = list(df["ds"]) + list(_future_dates(df["ds"].max(), days))
    yhat = np.concatenate([fitted, future_vals])
    return pd.DataFrame(
        {
            "ds": all_ds,
            "yhat": yhat,
            "yhat_lower": yhat - band,
            "yhat_upper": yhat + band,
        }
    )


def _forecast_numpy(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Tier 3: pure-numpy linear trend + weekday seasonal offsets. Always works."""
    y = df["y"].to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    trend_hist = slope * x + intercept

    # Weekday seasonal offsets from detrended history.
    weekday = df["ds"].dt.weekday.to_numpy()
    detrended = y - trend_hist
    seasonal_by_wd = {wd: float(detrended[weekday == wd].mean()) for wd in range(7)}

    future_idx = np.arange(len(y), len(y) + days, dtype=float)
    future_ds = _future_dates(df["ds"].max(), days)
    future_wd = future_ds.weekday.to_numpy()

    yhat_hist = trend_hist + np.array([seasonal_by_wd[w] for w in weekday])
    yhat_future = (slope * future_idx + intercept) + np.array(
        [seasonal_by_wd[w] for w in future_wd]
    )
    resid_std = float(np.std(y - yhat_hist)) or 1.0
    band = 1.28 * resid_std

    all_ds = list(df["ds"]) + list(future_ds)
    yhat = np.concatenate([yhat_hist, yhat_future])
    return pd.DataFrame(
        {
            "ds": all_ds,
            "yhat": yhat,
            "yhat_lower": yhat - band,
            "yhat_upper": yhat + band,
        }
    )


def generate_forecast(df: pd.DataFrame, days: int) -> Tuple[pd.DataFrame, str]:
    """Forecast visitors ``days`` ahead using the first engine that succeeds.

    Tries Prophet, then Holt-Winters, then a numpy trend model. Emits an
    ``st.warning`` when falling back to a lower tier.

    Args:
        df: History with ``ds`` and ``y`` columns.
        days: Forecast horizon in days.

    Returns:
        (forecast DataFrame with ds/yhat/yhat_lower/yhat_upper, engine name).
    """
    if df is None or df.empty or len(df) < 10:
        return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper"]), "none"

    # Tier 1 — Prophet
    try:
        return _forecast_prophet(df, days), "Prophet"
    except Exception as exc:
        st.warning(f"⚠️ Prophet tidak tersedia ({type(exc).__name__}); beralih ke Holt-Winters.")

    # Tier 2 — Holt-Winters
    try:
        return _forecast_holtwinters(df, days), "Holt-Winters (statsmodels)"
    except Exception as exc:
        st.warning(f"⚠️ Holt-Winters gagal ({type(exc).__name__}); beralih ke model numpy.")

    # Tier 3 — numpy (last resort)
    try:
        return _forecast_numpy(df, days), "Numpy trend (fallback)"
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Semua engine forecast gagal: {exc}")
        return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper"]), "none"


def decompose(df: pd.DataFrame) -> pd.DataFrame:
    """Pure-pandas additive decomposition (trend / seasonal / residual).

    Args:
        df: History with ``ds`` and ``y``.

    Returns:
        DataFrame with ds, observed, trend, seasonal, residual columns.
    """
    try:
        s = df.set_index("ds")["y"].astype(float)
        trend = s.rolling(7, center=True, min_periods=1).mean()
        detrended = s - trend
        seasonal = detrended.groupby(s.index.weekday).transform("mean")
        residual = s - trend - seasonal
        return pd.DataFrame(
            {
                "ds": s.index,
                "observed": s.values,
                "trend": trend.values,
                "seasonal": seasonal.values,
                "residual": residual.values,
            }
        )
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Dekomposisi gagal: {exc}")
        return pd.DataFrame(columns=["ds", "observed", "trend", "seasonal", "residual"])


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def render_forecast_chart(history: pd.DataFrame, forecast: pd.DataFrame, split: pd.Timestamp) -> None:
    """Render actual vs forecast line chart with confidence band."""
    try:
        fig = go.Figure()
        # Confidence band.
        fig.add_trace(go.Scatter(
            x=list(forecast["ds"]) + list(forecast["ds"][::-1]),
            y=list(forecast["yhat_upper"]) + list(forecast["yhat_lower"][::-1]),
            fill="toself", fillcolor=BAND_COLOR, line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip", name="Confidence",
        ))
        # Forecast line.
        fig.add_trace(go.Scatter(
            x=forecast["ds"], y=forecast["yhat"], mode="lines",
            line=dict(color=FORECAST_COLOR, width=2), name="Forecast",
        ))
        # Actual.
        fig.add_trace(go.Scatter(
            x=history["ds"], y=history["y"], mode="lines",
            line=dict(color=ACTUAL_COLOR, width=2), name="Actual",
        ))
        fig.add_vline(x=split, line=dict(color="#64748b", dash="dash"))
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=430, margin=dict(t=50, l=20, r=20, b=30),
            xaxis_title="Tanggal", yaxis_title="Pengunjung / hari",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Grafik forecast gagal: {exc}")


def render_decomposition_chart(df: pd.DataFrame) -> None:
    """Render trend/seasonal/residual decomposition as stacked subplots."""
    try:
        dec = decompose(df)
        if dec.empty:
            st.info("Dekomposisi tidak tersedia.")
            return
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            subplot_titles=("Trend", "Seasonal (mingguan)", "Residual"),
            vertical_spacing=0.08,
        )
        fig.add_trace(go.Scatter(x=dec["ds"], y=dec["trend"], line=dict(color=FORECAST_COLOR)), row=1, col=1)
        fig.add_trace(go.Scatter(x=dec["ds"], y=dec["seasonal"], line=dict(color="#7dd3fc")), row=2, col=1)
        fig.add_trace(go.Scatter(x=dec["ds"], y=dec["residual"], mode="markers", marker=dict(color="#94a3b8", size=4)), row=3, col=1)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=520, margin=dict(t=50, l=20, r=20, b=30), showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Grafik dekomposisi gagal: {exc}")


def render_sources_chart(df: pd.DataFrame, sources: List[str]) -> None:
    """Render a stacked area chart of visitors by source over time."""
    try:
        subset = df[df["source"].isin(sources)] if sources else df
        fig = px.area(
            subset, x="date", y="visitors", color="source",
            title="Pengunjung per Sumber (stacked)",
            color_discrete_sequence=px.colors.sequential.Blues[2:],
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=430, margin=dict(t=50, l=20, r=20, b=30),
            xaxis_title="Tanggal", yaxis_title="Pengunjung",
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Grafik sumber gagal: {exc}")


def render_sidebar_history() -> None:
    """Render the recent-forecast-history expander in the sidebar."""
    try:
        with st.sidebar.expander("🕒 Recent History", expanded=False):
            history = get_history(limit=5)
            if not history:
                st.caption("Belum ada riwayat forecast.")
                return
            for row in history:
                st.markdown(
                    f"**{row.get('timestamp', '')[:16]}**  \n"
                    f"{row.get('query', '')}  \n"
                    f"<span style='color:#94a3b8'>{row.get('result_summary', '')}</span>",
                    unsafe_allow_html=True,
                )
    except Exception as exc:  # pragma: no cover - defensive
        st.sidebar.caption(f"History error: {exc}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Render the full interactive forecasting dashboard."""
    _bootstrap()

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = generate_session_id()
    session_id: str = st.session_state["session_id"]

    df = load_traffic_data()
    if df.empty:
        st.error("Dataset tidak tersedia. Jalankan data/generate_traffic.py.")
        return

    # ---- Sidebar controls ------------------------------------------------
    st.sidebar.header("🎛️ Controls")
    forecast_days = st.sidebar.slider("Forecast Horizon (days)", 30, 180, 90)
    source_filter = st.sidebar.multiselect(
        "Traffic Source", ALL_SOURCES, default=["organic"]
    )
    # Defensive: sanitize selections and never run on an empty set.
    sources = [sanitize_input(s, max_length=20) for s in source_filter] or ALL_SOURCES
    run_clicked = st.sidebar.button("🚀 Generate Forecast", type="primary")
    render_sidebar_history()

    history = aggregate_daily(df, sources)
    if history.empty:
        st.warning("Tidak ada data untuk sumber yang dipilih.")
        return

    # ---- Compute forecast (button OR first-load auto) --------------------
    params_key = f"{sorted(sources)}|{forecast_days}"
    need_compute = run_clicked or st.session_state.get("fc_key") != params_key

    if need_compute:
        if run_clicked:
            progress = st.progress(0)
            status = st.info("⏳ Training forecast model...")
            progress.progress(30)
            forecast, engine = generate_forecast(history, forecast_days)
            progress.progress(100)
            status.success(f"Forecast ready! (engine: {engine})")
            progress.empty()
        else:
            placeholder = st.empty()
            with placeholder.container():
                show_loading_skeleton("Menyiapkan forecast awal...")
            forecast, engine = generate_forecast(history, forecast_days)
            placeholder.empty()
        st.session_state["forecast"] = forecast
        st.session_state["engine"] = engine
        st.session_state["fc_key"] = params_key

    forecast = st.session_state.get("forecast", pd.DataFrame())
    engine = st.session_state.get("engine", "none")

    st.title("📈 Website Traffic Forecaster")
    st.caption("AI-powered traffic prediction with Prophet + confidence intervals")

    if forecast.empty:
        st.warning("Forecast belum tersedia. Klik 🚀 Generate Forecast.")
        return

    # ---- Split history vs future ----------------------------------------
    split = history["ds"].max()
    future = forecast[forecast["ds"] > split]

    actual_avg = float(history["y"].mean())
    forecast_avg = float(future["yhat"].mean()) if not future.empty else float("nan")
    recent_avg = float(history.tail(min(30, len(history)))["y"].mean())
    growth = (forecast_avg - recent_avg) / recent_avg * 100 if recent_avg else 0.0
    conf_range = float((future["yhat_upper"] - future["yhat_lower"]).mean() / 2) if not future.empty else 0.0

    # ---- History log (sanitized) ----------------------------------------
    query_desc = sanitize_input(
        f"sources={sorted(sources)}, horizon={forecast_days}d, engine={engine}", max_length=120
    )
    result_desc = f"actual avg {actual_avg:,.0f} → forecast {forecast_avg:,.0f} ({growth:+.1f}%)"
    cache_key = hashlib.sha256(params_key.encode("utf-8")).hexdigest()
    if get_cached_result(cache_key) is None:
        cache_result(cache_key, {"engine": engine, "forecast_avg": forecast_avg})
    save_query(query_desc, result_desc, session_id)

    if engine != "Prophet":
        st.info(f"ℹ️ Engine aktif: **{engine}**")

    # ---- KPI cards -------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Daily Visitors", f"{actual_avg:,.0f}")
    c2.metric("Forecasted Avg", f"{forecast_avg:,.0f}")
    c3.metric("Growth", f"{growth:+.1f}%", f"{forecast_avg - recent_avg:,.0f} vs 30d")
    c4.metric("Confidence", f"± {conf_range:,.0f}")

    # ---- Charts ----------------------------------------------------------
    st.divider()
    st.subheader("📈 Analisis Visual")
    tab_fc, tab_trend, tab_src = st.tabs(["📈 Forecast", "📊 Trend", "📉 Sources"])
    with tab_fc:
        render_forecast_chart(history, forecast, split)
    with tab_trend:
        render_decomposition_chart(history)
    with tab_src:
        render_sources_chart(df, sources)

    # ---- Forecast detail table ------------------------------------------
    st.divider()
    st.subheader("📋 Forecast Details")
    table = forecast.copy()
    table["ds"] = pd.to_datetime(table["ds"]).dt.strftime("%Y-%m-%d")
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        table[col] = table[col].round(0).astype(int)
    st.dataframe(table.reset_index(drop=True), width="stretch", height=400)

    st.caption(f"Session: {session_id} • Engine: {engine} • Horizon: {forecast_days} hari")


if __name__ == "__main__":
    main()
