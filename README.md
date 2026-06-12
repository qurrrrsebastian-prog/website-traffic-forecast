# 📈 Website Traffic Forecast — ratukarmel.com

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-1.1.5-0467DF?logo=meta&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.1-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8-11557C)

Time-series forecasting of daily website traffic using **Meta's Prophet**. Trains on 365 days of page view history (with weekly seasonality, month-end spikes, and a steady growth trend) and forecasts the next **90 days** with uncertainty intervals — the analysis a content/marketing team needs for capacity planning and publishing schedules.

## ✨ Features

- 🔮 **90-day forecast** with multiplicative seasonality and upper/lower confidence bounds
- 📅 **Seasonality decomposition** — trend, weekly, and yearly components plotted separately
- 📉 **Realistic training data** — weekend dips, month-end (payday) spikes, ~5% monthly growth
- 📋 **Actionable summary** — next-30-day average, predicted peak day, and a scheduling recommendation
- 💾 **Forecast export** — `data/forecast_output.csv` for use in dashboards

## 🛠️ Tech Stack

Python · Prophet · Pandas · Matplotlib

## 🚀 How to Run

```bash
cd website-traffic-forecast
pip install -r requirements.txt
python data/generator.py
python forecast.py
```

Outputs: `forecast_plot.png`, `components.png`, `data/forecast_output.csv`, plus a console summary.

## 🔑 Key Insights

1. **The next-30-day average is forecast at ~2,636 page views/day, +30.7% versus the trailing 30 days** (~2,017/day), with the predicted peak on a month-end Friday at ~2,930 views.
2. **Weekend traffic runs 25–35% below weekdays** — weekly seasonality is the single largest short-term effect, so weekday publishing maximizes reach.
3. **The last 5 days of each month spike 20–35%** (payday browsing effect) — month-end weekdays are the highest-leverage slots for promos and product launches.

## 👤 Author

**Avatar Putra Sigit**
🔗 [linkedin.com/in/avatarputrasigit](https://linkedin.com/in/avatarputrasigit) · 🐙 [github.com/qurrrrsebastian-prog](https://github.com/qurrrrsebastian-prog)
