# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/02-toolbox-and-python-setup/02_benchmarks_and_scoring.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Deep_Forecasting_2027-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Deep Forecasting 2027"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # Benchmarks and scoring with StatsForecast
#
# The code for the video **"Forecasting Benchmarks in Python: Naive, Seasonal Naive, Drift, Cross-Validation"**
# (Advanced Time Series Forecasting, Module 2, part 7). The ideas are drawn in Module 1, part 2: the four benchmarks,
# and the difference between one step ahead and multi-step.
#
# A benchmark is a forecast that costs nothing. Every model in this course has to beat one before it is worth
# anything, so this notebook builds the workflow the later modules reuse:
#
# 1. **the data**, split by time
# 2. **the benchmarks**: mean, naive, drift, seasonal naive
# 3. **multi-step**: the whole test year from its last training month, `forecast(h=12)`
# 4. **one step ahead**: every test month from the real months before it, `cross_validation(h=1)`
# 5. **the score**, in real units and in percent, `evaluate`
# 6. **more than one test year**: `cross_validation` again
#
# The forecast horizons, with Ty (values out): one step ahead is Ty = 1 on real data; multi-step is Ty = 1 fed its own
# forecasts. These four benchmarks have no Tx (values in) to choose: each one is a fixed rule. Multi-output (Ty = 12
# in one shot) arrives with the models that can learn it, in the machine learning and deep learning modules.
#
# Setup is not covered here: it changes every year. Watch the setup video for the current year, and see the
# "Tested with" table in the README.

# %% [markdown]
# **Running on Google Colab?** The next cell installs the two Nixtla packages this notebook needs. It does nothing
# anywhere else.

# %%
import sys

if "google.colab" in sys.modules:   # Colab only: the Nixtla packages are not preinstalled there
    get_ipython().run_line_magic("pip", "install -q statsforecast utilsforecast")
else:
    print("Not on Colab: nothing to install here.")

# %%
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)   # utilsforecast 0.2.17: a harmless typo in a docstring that newer Pythons point out

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import HistoricAverage, Naive, RandomWalkWithDrift, SeasonalNaive, AutoETS
from utilsforecast.preprocessing import fill_gaps
from utilsforecast.plotting import plot_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, rmse, mape

import statsforecast, utilsforecast
print("statsforecast", statsforecast.__version__, "| utilsforecast", utilsforecast.__version__)

# %% [markdown]
# ## 1. The data, split by time
#
# Airline passengers per month, in thousands, in Nixtla's long table (`unique_id`, `ds`, `y`). Training: the 132 months
# up to December 1959. Test: the 12 months of 1960. Never shuffle a time series before splitting it.

# %%
def read_data(name):
    try:
        return pd.read_csv(f"../data/{name}")
    except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
        return pd.read_csv(f"https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/{name}")

air = read_data("airline_passengers.csv").rename(columns={"Month": "ds", "Passengers": "y"})
air["ds"] = pd.to_datetime(air["ds"])
air.insert(0, "unique_id", "airline")

train = air[air["ds"] < "1960-01-01"]        # 1949 to 1959: 132 months
test = air[air["ds"] >= "1960-01-01"]        # the 12 months of 1960
print(len(train), "training months,", len(test), "test months")

# %% [markdown]
# ## 2. The four benchmarks
#
# | Benchmark | The rule | In StatsForecast |
# |---|---|---|
# | mean | the average of everything so far | `HistoricAverage()` |
# | naive | the last value, repeated | `Naive()` |
# | drift | a straight line from the first value through the last, extended | `RandomWalkWithDrift()`, shown as `RWD` |
# | seasonal naive | each month repeats the same month one year earlier | `SeasonalNaive(season_length=12)` |
#
# They go into one list. Any model added to this list later is trained, forecast and scored by the same lines below.

# %%
benchmarks = [HistoricAverage(), Naive(), RandomWalkWithDrift(), SeasonalNaive(season_length=12)]
sf = StatsForecast(models=benchmarks, freq="MS")      # "MS": one row per month

# %% [markdown]
# ## 3. Multi-step: the whole year from December 1959
#
# `forecast(df=train, h=12)` fits every model on the training months and forecasts the next 12. Nothing from 1960 is
# used: this is the forecast you could really have made in December 1959.

# %%
multi_step = sf.forecast(df=train, h=12)
multi_step.round(1).head(3)

# %%
plot_series(air, multi_step, max_insample_length=48)      # the last four years, with the four forecasts of 1960

# %% [markdown]
# ## 4. The score: `evaluate`
#
# Put the forecasts next to the actual values of 1960 and hand the table to `evaluate` with a list of error measures:
#
# - **MAE**, the mean absolute error: on average, how many thousand passengers the forecast is off
# - **RMSE**, the root mean squared error: the same idea, but large misses count more
# - **MAPE**, the mean absolute percentage error. `evaluate` returns it as a fraction: 0.10 is 10 percent
#
# MAE and RMSE are in the units of the data, so they mean something to the people who use the forecast.

# %%
def score(forecasts, actual, decimals=1):
    """One row per error measure, one column per model. MAPE is turned into percent."""
    table = evaluate(forecasts.merge(actual, on=["unique_id", "ds"]), metrics=[mae, rmse, mape])
    table = table.drop(columns="unique_id").set_index("metric")
    table.loc["mape"] *= 100
    return table.round(decimals)

score(multi_step, test)

# %% [markdown]
# Seasonal naive wins the year: 10.0 percent, 48 thousand passengers a month. The mean is far off (43.6 percent)
# because the series has grown: its average sits years in the past.
#
# One of these by hand. Drift's line runs from the first value, 112, to the last, 405, over 131 steps: a slope of
# (405 - 112) / 131 = 2.24 passengers a month. January 1960 is one step past the last value: 405 + 2.24 = **407.2**.

# %%
slope = (train["y"].iloc[-1] - train["y"].iloc[0]) / (len(train) - 1)
print(f"slope {slope:.2f}   January 1960 by hand: {train['y'].iloc[-1] + slope:.1f}   StatsForecast: {multi_step['RWD'].iloc[0]:.1f}")

# %% [markdown]
# ## 5. One step ahead: `cross_validation` with `h=1`
#
# Now every month of 1960 is forecast from the **real** months before it: January from December, February from the
# real January, and so on. That is 12 forecasts made at 12 different moments, and it is what `cross_validation` does:
#
# - `h=1`: each forecast looks one month ahead
# - `n_windows=12`: twelve of them, ending at the last month of the data
# - `step_size=1`: each one starts a month after the one before
#
# The `cutoff` column of the result is the last month each forecast was allowed to see.

# %%
one_step = sf.cross_validation(df=air, h=1, n_windows=12, step_size=1)
one_step.round(1).head(3)

# %%
score(one_step.drop(columns=["cutoff", "y"]), test)

# %% [markdown]
# Naive drops from 14.3 percent to 9.5 and drift from 12.4 to 9.4: with last month's real value in hand, "no change"
# is hard to beat. Seasonal naive stays at 10.0, because it never looked at last month in the first place.
#
# **So an error always comes with its horizon.** A model that reports 9 percent one step ahead has not beaten a
# benchmark that scores 10 percent over the whole year. Compare like with like.
#
# A detail: by default `cross_validation` fits every model again at every window (`refit=True`). For these benchmarks
# that is what you want: the mean and the drift's slope are updated with each new month.

# %% [markdown]
# ## 6. More than one test year
#
# One test year is one draw. The same function gives five: `h=12` with `n_windows=5` and `step_size=12` forecasts each
# of the last five years from the December before it. Hand the result to `evaluate` with its `cutoff` column and it
# scores every window separately.

# %%
five_years = sf.cross_validation(df=air, h=12, n_windows=5, step_size=12)
per_year = evaluate(five_years, metrics=[mape]).drop(columns=["unique_id", "metric"])
per_year.insert(0, "test year", per_year.pop("cutoff").dt.year + 1)
per_year = per_year.set_index("test year") * 100
per_year.loc["average"] = per_year.mean()
per_year.round(1)

# %% [markdown]
# Seasonal naive wins four years out of five, and in 1956 drift wins. In 1958 seasonal naive is only 3.1 percent off:
# traffic barely grew that year, so last year's numbers were nearly right. One test year can flatter a model or
# punish it; several show how stable the ranking is. This is **time-series cross-validation**, and the later modules
# use it to compare real models.

# %% [markdown]
# ## 7. The same workflow on a stock price
#
# Apple's adjusted closing price, 2018 to 2023, one file in this repository. The market is closed on holidays, so the
# table is put on a business-day calendar first (`fill_gaps`) and each holiday carries the last price forward, as in
# the first notebook. A stock has no season, so seasonal naive is left out. Test year: 2023.

# %%
apple = read_data("apple_stock.csv").rename(columns={"date": "ds", "close": "y"})
apple["ds"] = pd.to_datetime(apple["ds"])
apple.insert(0, "unique_id", "apple")
trading_days = apple["ds"]                   # kept for the last check of this section
apple = fill_gaps(apple, freq="B")           # every Monday to Friday
apple["y"] = apple["y"].ffill()              # a closed market: the last price still stands

apple_train = apple[apple["ds"] < "2023-01-01"]
apple_test = apple[apple["ds"] >= "2023-01-01"]
print(len(apple_train), "training days,", len(apple_test), "test days")

sf_apple = StatsForecast(models=[HistoricAverage(), Naive(), RandomWalkWithDrift()], freq="B")

# %%
apple_multi_step = sf_apple.forecast(df=apple_train, h=len(apple_test))      # all of 2023 from the last day of 2022
score(apple_multi_step, apple_test)

# %%
apple_one_step = sf_apple.cross_validation(df=apple, h=1, n_windows=len(apple_test), step_size=1)
score(apple_one_step.drop(columns=["cutoff", "y"]), apple_test, decimals=2)

# %% [markdown]
# A whole year ahead, the best benchmark is 19 percent off (about 34 dollars). One day ahead, "tomorrow equals today"
# is 0.94 percent off, about 1.59 dollars, and no model in this course beats that by much: a price is close to a
# random walk (Module 1, part 4).
#
# **What the forward fill did:** 2023 has 250 trading days and 260 weekdays. The 10 filled holidays each have a
# naive error of exactly zero, so they pull the average down. On trading days only, the one-day naive error is 0.98
# percent, the number in the Module 1 video. A small difference here; know that it is there.

# %%
traded = apple_one_step[apple_one_step["ds"].isin(trading_days)]              # leave out the 10 filled holidays
print(len(traded), "days; naive, one day ahead, on trading days only:",
      round(100 * ((traded["y"] - traded["Naive"]).abs() / traded["y"]).mean(), 2), "percent")

# %% [markdown]
# ## 8. Adding a model
#
# This is the whole reason for the workflow. A model joins the list, and the same lines forecast and score it next to
# the benchmarks. Exponential smoothing (`AutoETS`) is the subject of Module 3; here it is only a guest.

# %%
sf = StatsForecast(models=benchmarks + [AutoETS(season_length=12)], freq="MS")
score(sf.forecast(df=train, h=12), test)

# %% [markdown]
# AutoETS: 7.2 percent for the whole year, against 10.0 for seasonal naive. It beats the benchmark, so it has earned
# a closer look.
#
# ## What to keep
#
# - Four benchmarks in one list: `HistoricAverage`, `Naive`, `RandomWalkWithDrift`, `SeasonalNaive`.
# - Multi-step: `forecast(df=train, h=12)`. One step ahead: `cross_validation(df=all_of_it, h=1, n_windows=12, step_size=1)`.
# - Score with `evaluate`, in real units (MAE, RMSE) and in percent (MAPE times 100).
# - More windows, more trust: `cross_validation(h=12, n_windows=5, step_size=12)`.
# - Always say the horizon, and always show the benchmark.
