# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/03-exponential-smoothing/01_exponential_smoothing_methods.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # Exponential smoothing in Python with StatsForecast: SES, Holt, Holt-Winters
#
# The code for the video **"Exponential Smoothing in Python with StatsForecast: SES, Holt, Holt-Winters"**
# (Advanced Time Series Forecasting, Module 3, part 5). The ideas are drawn in Module 3, parts 1 and 2: the level,
# the trend, the season, and how each one is smoothed.
#
# The steps:
#
# 1. **the data**, in Nixtla's long table
# 2. **the split** by time: 132 training months, 1960 held back
# 3. **a benchmark** before any model: seasonal naive, from Module 2
# 4. **simple exponential smoothing (SES) by hand**, then the same with the library
# 5. **Holt's method**: a level and a trend
# 6. **Holt-Winters**: a level, a trend and a season
# 7. **the score**, in real units and in percent
# 8. **the horizons**: multi-step, one step ahead, and five test years
#
# **Forecast horizons, with Tx (values in) and Ty (values out).** One step ahead is Ty = 1 on real data. Multi-step
# runs the model's own equations forward from the last month: each forecast builds on the one before. Multi-output
# (Ty = 12 in one shot, from a window of Tx past values) is for the machine learning and deep learning modules: these
# methods have no input window. Their level, trend and season carry the whole history, so there is no Tx or Ty to
# choose.
#
# Setup is not covered here: it changes every year. Watch the setup video for the current year (Module 2).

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
warnings.filterwarnings("ignore", category=SyntaxWarning)   # utilsforecast: a harmless typo in a docstring that newer Pythons point out

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (SimpleExponentialSmoothing, SimpleExponentialSmoothingOptimized, Holt, HoltWinters,
                                  Naive, RandomWalkWithDrift, SeasonalNaive)
from utilsforecast.plotting import plot_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mape

import statsforecast, utilsforecast
print("statsforecast", statsforecast.__version__, "| utilsforecast", utilsforecast.__version__)

# %% [markdown]
# ## 1. The data
#
# Airline passengers, every month from 1949 to 1960, in thousands: 144 months. Nixtla wants a long table with three
# columns: `unique_id` (the name of the series), `ds` (the date) and `y` (the value), one row per month.

# %%
def read_data(name):
    try:
        return pd.read_csv(f"../data/{name}")
    except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
        return pd.read_csv(f"https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/{name}")

air = read_data("airline_passengers.csv").rename(columns={"Month": "ds", "Passengers": "y"})
air["ds"] = pd.to_datetime(air["ds"])
air.insert(0, "unique_id", "airline")
print(len(air), "months")
air.head(3)

# %% [markdown]
# ## 2. The split, by time
#
# The first 132 months are the training table. The last 12, all of 1960, are the test table. Nothing from 1960 is
# touched until we score.

# %%
train = air[air["ds"] < "1960-01-01"]        # 1949 to 1959: 132 months
test = air[air["ds"] >= "1960-01-01"]        # the 12 months of 1960
print(len(train), "training months,", len(test), "test months")

# %% [markdown]
# ## 3. A benchmark, before any model
#
# Seasonal naive: each month of 1960 copies the same month of 1959. In Module 2 it beat the other simple rules, so it
# is the number to beat. The helper `score` puts forecasts next to the real values and returns MAE (thousand
# passengers) and MAPE (percent). `evaluate` returns MAPE as a fraction, so it is multiplied by 100.

# %%
def score(forecasts, actual, decimals=1):
    """One row per error measure, one column per model. MAPE is turned into percent."""
    table = evaluate(forecasts.merge(actual, on=["unique_id", "ds"]), metrics=[mae, mape])
    table = table.drop(columns="unique_id").set_index("metric")
    table.loc["mape"] *= 100
    return table.round(decimals)

sf = StatsForecast(models=[SeasonalNaive(season_length=12)], freq="MS")      # "MS": one row per month
score(sf.forecast(df=train, h=12), test)

# %% [markdown]
# Seasonal naive is 10.0 percent off on 1960. That is today's number to beat.
#
# ## 4. Simple exponential smoothing, by hand
#
# The method keeps one number, the **level**. Each month the new level is alpha times the new observation, plus
# 1 minus alpha times the old level. Alpha, the **smoothing parameter**, is between 0 and 1. The forecast for every
# future month is the last level: a flat line.
#
# Here it is in four lines, with alpha = 0.3 and a starting level of 112 (the first month), the values of the
# website's SES tool and of the Module 3 part 1 video.

# %%
alpha = 0.3
level = 112.0                                      # the starting level
for y in train["y"]:
    level = alpha * y + (1 - alpha) * level        # the smoothing equation
print(round(level, 3))

# %% [markdown]
# Now the library. `SimpleExponentialSmoothing(alpha=0.3)` starts from the first observation too. It goes into a
# `StatsForecast` object with the monthly frequency, and `forecast` fits it on the training table and forecasts the
# next `h = 12` months.

# %%
sf = StatsForecast(models=[SimpleExponentialSmoothing(alpha=0.3)], freq="MS")
ses_03 = sf.forecast(df=train, h=12)
print(ses_03["SES"].round(3).unique())        # twelve months, one number
ses_03.head(3)

# %% [markdown]
# 421.787 both ways, to every digit: the class is that loop.
#
# ## 4b. Letting the library choose alpha
#
# `SimpleExponentialSmoothingOptimized()` takes no alpha. It tries values and keeps the one with the smallest sum of
# squared one-step errors inside the training data.

# %%
sf = StatsForecast(models=[SimpleExponentialSmoothingOptimized(alias="SES"), Naive()], freq="MS")
ses_opt = sf.forecast(df=train, h=12)
sf.fit(df=train)
print("alpha chosen:", round(sf.fitted_[0, 0].model_["alpha"], 2), "| December 1959:", train["y"].iloc[-1])
print("forecast for 1960:", ses_opt["SES"].round(1).unique())
score(ses_opt, test)

# %% [markdown]
# Alpha goes to its upper limit, practically 1, so all the weight sits on the last observation (December 1959: 405).
# That is the naive forecast, and the score says so: 14.3 percent for both. The series climbs, a level cannot climb,
# so the least bad thing SES can do is stick to the latest value.
#
# A detail: this class forecasts 404.6, and the ETS(A,N,N) model of the next notebook forecasts 405.0. The two handle
# the starting level a little differently. Same idea, two implementations.
#
# ## 5. Holt's method: a level and a trend
#
# Holt's method tracks the level and the trend, how much the series rises per month. Its forecast is a straight line.
# Drift, the Module 2 benchmark (a line from the first observation through the last), is next to it.

# %%
sf = StatsForecast(models=[Holt(season_length=12), RandomWalkWithDrift()], freq="MS")
holt = sf.forecast(df=train, h=12)
print("January 1960   Holt:", round(holt["Holt"].iloc[0], 1), "  drift:", round(holt["RWD"].iloc[0], 1))
print("slope per month   Holt:", round(holt["Holt"].diff().iloc[1], 2), "  drift:", round(holt["RWD"].diff().iloc[1], 2))
score(holt, test)

# %% [markdown]
# Holt, fitted to this series, is the drift forecast: 407.2 for January and 12.4 percent for the year. The optimizer
# puts the level on the last point and freezes the slope. Better than flat, still worse than seasonal naive: a straight
# line cannot follow a summer peak.
#
# ## 6. Holt-Winters: a level, a trend and a season
#
# Holt-Winters adds twelve seasonal numbers, one per month. `error_type="A"` gives the **additive** season (a wave of
# constant height); `error_type="M"` the **multiplicative** one (a wave that grows with the level).

# %%
hw_models = [HoltWinters(season_length=12, error_type="A", alias="HW_add"),
             HoltWinters(season_length=12, error_type="M", alias="HW_mul")]
sf = StatsForecast(models=hw_models, freq="MS")
hw = sf.forecast(df=train, h=12)
score(hw, test)

# %%
plot_series(air, hw, max_insample_length=48)      # the last four years, with the two forecasts of 1960

# %% [markdown]
# For the first time the forecasts wave: a peak in July, a dip in November. Both beat seasonal naive (10.0) by far.
#
# **What did we fit?** Ask the fitted models for their names.

# %%
sf.fit(df=train)
for i, m in enumerate(hw_models):
    print(m.alias, "->", sf.fitted_[0, i].model_["method"])

# %% [markdown]
# Two things to see:
#
# - The additive one came back as **ETS(A,Ad,A)**: the library tried the trend with and without damping and kept the
#   damped one. Plain additive Holt-Winters, ETS(A,A,A), scores 6.3 on 1960; you ask for it by name in the next
#   notebook.
# - In this library, Holt and Holt-Winters are **ETS models** underneath. The next notebook opens that box.
#
# ## 7. The score, for everything at once
#
# One list of models, one `forecast`, one `evaluate`. MAE in thousand passengers a month, MAPE in percent.

# %%
models = [SimpleExponentialSmoothingOptimized(alias="SES"), Holt(season_length=12, alias="Holt"),
          SeasonalNaive(season_length=12), Naive(), RandomWalkWithDrift(),
          HoltWinters(season_length=12, error_type="A", alias="HW_add"),
          HoltWinters(season_length=12, error_type="M", alias="HW_mul")]
sf = StatsForecast(models=models, freq="MS")
multi_step = sf.forecast(df=train, h=12)
score(multi_step, test)

# %% [markdown]
# Read it one column at a time. SES: 76 thousand passengers a month off, 14.3 percent. Holt: 66 thousand, 12.4
# percent. Seasonal naive: 48 thousand, 10.0 percent. Holt-Winters additive (the damped one): 24 thousand, 4.8 percent.
# Holt-Winters multiplicative: 20 thousand, 4.0 percent.
#
# The error fell from 76 thousand to 20 thousand by giving the method the pieces the series has. Real units on purpose:
# 20 thousand passengers a month means something to the people who use the forecast.
#
# R squared is left out. In time series it misleads: a bad forecast can have a high R squared inside the training data
# and a negative one on the test year.
#
# ## 8. The horizons
#
# That table is **multi-step**: all twelve months of 1960 from December 1959.
#
# **One step ahead**: each month of 1960 forecast from the real months before it. `cross_validation` with `h=1`,
# 12 windows, a step of 1 (each model is fitted again at every window).

# %%
one_step = sf.cross_validation(df=air, h=1, n_windows=12, step_size=1)
score(one_step.drop(columns=["cutoff", "y"]), test)

# %% [markdown]
# One step ahead, Holt-Winters additive is off by 2.9 percent and multiplicative by 4.1; SES and Holt by about 9.5,
# like the naive forecast. An error always comes with its horizon: compare like with like.
#
# **Five test years.** One test year is one draw. `h=12`, 5 windows, a step of 12: each of the years 1956 to 1960 is
# forecast from the December before it.

# %%
five_years = sf.cross_validation(df=air, h=12, n_windows=5, step_size=12)
per_year = evaluate(five_years, metrics=[mape]).drop(columns=["unique_id", "metric"])
per_year.insert(0, "test year", per_year.pop("cutoff").dt.year + 1)
per_year = per_year.set_index("test year") * 100
per_year.loc["average"] = per_year.mean()
per_year.round(1)

# %% [markdown]
# The averages: multiplicative 5.7 percent, additive 6.2, seasonal naive 9.7. The same order as the single test year,
# so the ranking holds up.
#
# ## What to keep
#
# - SES is a loop with one line in it; `SimpleExponentialSmoothing(alpha=...)` gives the same number.
# - Left to choose its own parameters on this series, SES became the naive forecast and Holt the drift forecast.
#   Holt-Winters, with the season, cut the error to about 4 percent.
# - `HoltWinters(error_type="A")` may come back damped: check `model_["method"]`.
# - The same lines fit, forecast and score every model: put it in the list, `forecast`, `evaluate`,
#   `cross_validation`.
#
# **Working with an AI coding assistant:** ask it to swap in your own data or to add a model to the list. Then check
# three things yourself: the split is by time, the benchmark is in the table, and the test year was used once.
