# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/02-toolbox-and-python-setup/01_time_series_basics_nixtla.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # Time series basics in Python, with Nixtla
#
# The code for the video **"Time Series Analysis in Python: ACF, PACF, ADF Test, Box-Cox"** (Advanced
# Time Series Forecasting, Module 2, part 7). The ideas themselves (trend, seasonality, ACF, PACF, stationarity) are
# drawn in Module 1, part 1. This notebook does the same things in code, on the same two series: monthly airline
# passengers and Apple's daily price.
#
# | Step | What | The tool |
# |---|---|---|
# | 1 | the long table: `unique_id`, `ds`, `y` | pandas, `plot_series` (utilsforecast) |
# | 2 | frequency and gaps | `fill_gaps` (utilsforecast) |
# | 3 | log and Box-Cox | `boxcox_lambda`, `boxcox`, `inv_boxcox` (coreforecast) |
# | 4 | ACF and PACF | `plot_acf`, `plot_pacf` (statsmodels) |
# | 5 | the ADF test and differencing | `adfuller` (statsmodels), `diff`, `num_diffs`, `num_seas_diffs` (coreforecast) |
# | 6 | decomposition: trend, season, remainder | `MSTL` (StatsForecast) |
#
# **Why statsmodels in steps 4 and 5:** Nixtla has no ACF or PACF plot and no ADF test. Its own ARIMA tutorials import
# them from statsmodels, and so does this notebook. Everything else here is Nixtla.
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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utilsforecast.plotting import plot_series
from utilsforecast.preprocessing import fill_gaps
from coreforecast.scalers import boxcox, boxcox_lambda, inv_boxcox
from coreforecast.differences import diff, num_diffs, num_seas_diffs
from statsforecast import StatsForecast
from statsforecast.models import MSTL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf, adfuller

import statsforecast, utilsforecast, coreforecast, statsmodels
print("statsforecast", statsforecast.__version__, "| utilsforecast", utilsforecast.__version__,
      "| coreforecast", coreforecast.__version__, "| statsmodels", statsmodels.__version__)

BLUE, ORANGE, TEAL, PURPLE, GREY = "#1f3a68", "#e07b39", "#1b9e8f", "#7a5cc4", "#8a8f98"

# %% [markdown]
# ## 1. The long table: `unique_id`, `ds`, `y`
#
# Every Nixtla package reads the same table, with one row per series per date:
#
# - `unique_id`: which series the row belongs to
# - `ds`: the date
# - `y`: the value
#
# With one series, `unique_id` is the same word in every row. With a thousand stores it would be the store's name, and
# nothing else in the code would change. That is the reason for the format: the same three columns hold one series or a
# million.

# %%
def read_data(name):
    try:
        return pd.read_csv(f"../data/{name}")
    except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
        return pd.read_csv(f"https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/{name}")

air = read_data("airline_passengers.csv").rename(columns={"Month": "ds", "Passengers": "y"})
air["ds"] = pd.to_datetime(air["ds"])       # text to dates: "1949-01" becomes 1949-01-01
air.insert(0, "unique_id", "airline")
print(len(air), "rows, from", air["ds"].min().date(), "to", air["ds"].max().date())
air.head()

# %% [markdown]
# Apple's price is one file in this repository, so the notebook gives the same numbers on every run: the closing price,
# adjusted for splits and dividends, for every trading day from 2018 to 2023.

# %%
apple = read_data("apple_stock.csv").rename(columns={"date": "ds", "close": "y"})
apple["ds"] = pd.to_datetime(apple["ds"])
apple.insert(0, "unique_id", "apple")
print(len(apple), "rows, from", apple["ds"].min().date(), "to", apple["ds"].max().date())
apple.tail(3)

# %% [markdown]
# `plot_series` draws any table in this format, one panel per `unique_id`.

# %%
plot_series(air)

# %%
plot_series(apple)

# %% [markdown]
# ## 2. Frequency and gaps
#
# A date column alone is not enough. Every Nixtla model is also told the **frequency**: how far apart two rows are
# supposed to be. `"MS"` is month start, `"B"` is business day (Monday to Friday), `"D"` every day, `"h"` every hour.
#
# The frequency is how a gap is found. A missing row is silent: nothing in the table says "a month is missing here",
# and a model that looks one row back would be looking two months back. To see it, take two months out of the airline
# table and ask `fill_gaps` to put the calendar back.

# %%
holes = air.drop(index=[5, 77])             # pretend June 1949 and June 1955 were never recorded
print(len(holes), "rows")
restored = fill_gaps(holes, freq="MS")      # every month between the first and the last, whether it has a value or not
print(len(restored), "rows")
restored[restored["y"].isna()]

# %% [markdown]
# The rows are back, with an empty `y`. `fill_gaps` only finds the holes. What goes into them is your decision, and it
# depends on what the hole means.
#
# The airline table has no holes. Apple's does: the market is closed on holidays.

# %%
apple_grid = fill_gaps(apple, freq="B")     # every Monday to Friday between the first and the last date
closed = apple_grid[apple_grid["y"].isna()]
print(len(apple), "trading days,", len(apple_grid), "business days,", len(closed), "missing")
print("the last five:", closed["ds"].dt.strftime("%a %Y-%m-%d").tail(5).tolist())

# %% [markdown]
# 55 weekdays with no price: Thanksgiving, Christmas, Good Friday and so on. On those days nothing was traded, so the
# last price still stands. Carrying it forward (a forward fill) says exactly that.
#
# It is still a made-up row: 55 of 1,564, each with a daily change of exactly zero. That is harmless for the level
# of the price, and it makes "tomorrow equals today" look slightly better than it is (the next notebook measures by how
# much). Never fill a gap without knowing why it is there: a sensor that was broken for a week is a different story.

# %%
apple_grid["y"] = apple_grid["y"].ffill()
apple_grid[apple_grid["ds"].between("2023-12-21", "2023-12-27")]     # Monday the 25th carries Friday's price

# %% [markdown]
# ## 3. Log and Box-Cox: making the swings the same size
#
# The airline series grows, and its summer peak grows with it. Many models assume swings of a steady size, so the
# series is transformed first and the forecast is transformed back at the end.
#
# The **Box-Cox** transformation has one knob, lambda:
#
# $$w = \frac{y^{\lambda} - 1}{\lambda} \qquad \text{and, when } \lambda = 0: \quad w = \log(y)$$
#
# Lambda = 1 leaves the shape alone, lambda = 0.5 is close to a square root, and lambda = 0 is the log.
# `boxcox_lambda` chooses it for you, in two ways.

# %%
y = air["y"].to_numpy(float)

lam_loglik = boxcox_lambda(y, method="loglik")                           # the lambda that makes the values look most normal
lam_guerrero = boxcox_lambda(y, method="guerrero", season_length=12)     # the lambda that makes the yearly swings most equal
print(f"lambda by loglik: {lam_loglik:.3f}    lambda by guerrero: {lam_guerrero:.3f}")

# %% [markdown]
# Two methods, two answers, and zero sits between them. So the simple choice, a log, is a good one here, and it is the
# one this course uses: a difference of logs reads as a percentage change.
#
# One number by hand, with lambda = 0.148: January 1949 had 112 thousand passengers.
# 112 to the power 0.148 is 2.010; minus 1 is 1.010; divided by 0.148 is **6.83**.

# %%
w = boxcox(y, lam_loglik)
print("January 1949 by hand:", round((112 ** 0.148 - 1) / 0.148, 2), "   boxcox():", round(float(w[0]), 2))
print("and back:", inv_boxcox(w, lam_loglik)[:3])                        # inv_boxcox undoes it: 112, 118, 132

def swing(values):
    """The distance from the lowest month to the highest month, in the first year and in the last year."""
    return values[:12].max() - values[:12].min(), values[-12:].max() - values[-12:].min()

for name, values in (("passengers", y), ("log", np.log(y)), ("Box-Cox 0.148", w)):
    first, last = swing(values)
    print(f"{name:14s} swing in 1949: {first:7.2f}   in 1960: {last:7.2f}   that is {last / first:.1f} times as large")

fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, (name, values) in zip(axes, (("passengers (thousands)", y), ("log", np.log(y)), ("Box-Cox, lambda 0.148", w))):
    ax.plot(air["ds"], values, color=BLUE); ax.set_title(name)
plt.tight_layout(); plt.show()

# %% [markdown]
# In passengers, the summer swing of 1960 is 5.3 times the swing of 1949. After the log it is 1.3 times: nearly
# level. A forecast made on the log scale comes back with `np.exp`; one made on the Box-Cox scale with `inv_boxcox`.

# %% [markdown]
# ## 4. ACF and PACF
#
# The **ACF** at lag k is the correlation between the series and itself k steps earlier. The **PACF** at lag k is what
# is left of that correlation once the lags in between are accounted for. These are statsmodels functions.

# %%
r = acf(y, nlags=24)
p = pacf(y, nlags=24, method="ywm")
band = 1.96 / np.sqrt(len(y))               # bars inside plus or minus this are what pure noise would give
print(f"ACF   lag 1: {r[1]:.3f}   lag 2: {r[2]:.3f}   lag 12: {r[12]:.3f}")
print(f"PACF  lag 1: {p[1]:.3f}   lag 2: {p[2]:.3f}")
print(f"PACF lag 2 by hand: (r2 - r1 squared) / (1 - r1 squared) = {(r[2] - r[1] ** 2) / (1 - r[1] ** 2):.3f}")
print(f"the noise band: plus or minus {band:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 3))
plot_acf(y, lags=24, ax=axes[0], color=BLUE, vlines_kwargs={"colors": BLUE}, bartlett_confint=False, title="ACF, airline passengers")
plot_pacf(y, lags=24, ax=axes[1], method="ywm", color=BLUE, vlines_kwargs={"colors": BLUE}, title="PACF, airline passengers")
plt.tight_layout(); plt.show()

# %% [markdown]
# The ACF dies away slowly (that is the trend) with a bump every 12 lags (that is the season). The PACF says that
# once last month is known, the month before adds little: 0.95 at lag 1, then -0.23 at lag 2.

# %% [markdown]
# ## 5. Stationarity: the ADF test and differencing
#
# A stationary series has no trend to follow: the same level and the same swings, wherever you look. The
# **augmented Dickey-Fuller (ADF) test** asks one narrow question: does the series wander like a random walk (a "unit
# root")? Its starting assumption is **yes, it wanders**. A small p-value, under 0.05, is evidence against that.
#
# - large p-value: the test cannot rule out a wandering series: treat it as **not stationary**
# - small p-value: **stationary** (as far as this test can tell)
#
# The cure for a wandering series is a **difference**: replace every value by its change from the value before.
# `diff(y, 1)` is the change from last month, `diff(y, 12)` the change from the same month last year.

# %%
def adf_p(values):
    """The p-value of the ADF test. Empty values at the start (a difference has no first value) are dropped."""
    values = np.asarray(values, dtype=float)
    return adfuller(values[~np.isnan(values)], result_object=True).pvalue

log_y = np.log(y)
rows = [
    ("passengers", y),
    ("change from last month: diff(y, 1)", diff(y, 1)),
    ("change from last year: diff(y, 12)", diff(y, 12)),
    ("log, then diff 12, then diff 1", diff(diff(log_y, 12), 1)),
]
for name, values in rows:
    print(f"{name:36s} ADF p-value {adf_p(values):.4f}")

# %% [markdown]
# - The raw series: p = 0.99. Not stationary, as the picture already said.
# - One difference: p = 0.054, right on the line. The trend is gone but **the season is still in there**, and the test
#   hesitates.
# - The log, a seasonal difference and a regular difference, the recipe from Module 1: p = 0.0002. Stationary.
#
# **What the ADF test does not check:** swings that grow. A series can pass the test and still have a variance that
# changes over time. Growing swings are the job of the log in step 3, not of a difference.
#
# Nixtla has its own way to count the differences a series needs, and it is what its AutoARIMA runs inside:
# `num_diffs` uses the KPSS test, which starts from the opposite assumption (the series **is** stationary), and
# `num_seas_diffs` measures how strong the season is.

# %%
print("regular differences needed:", num_diffs(y, max_d=2))
print("seasonal differences needed:", num_seas_diffs(y, season_length=12, max_d=1))

# %% [markdown]
# One of each: the same recipe. And Apple's price:

# %%
price = apple_grid["y"].to_numpy(float)
print(f"Apple's price          ADF p-value {adf_p(price):.4f}")
print(f"Apple's daily change   ADF p-value {adf_p(diff(price, 1)):.4f}")
r_change = acf(diff(price, 1)[1:], nlags=5)
print(f"ACF of the daily change at lag 1: {r_change[1]:.3f}   (noise band: plus or minus {1.96 / np.sqrt(len(price) - 1):.3f})")

# %% [markdown]
# The price wanders (p = 0.90). Its daily change is stationary (p = 0.0000) and has almost no memory: the ACF at
# lag 1 is inside the noise band. That is a random walk, the subject of Module 1, part 4.

# %% [markdown]
# ## 6. Decomposition: trend, season, remainder
#
# `MSTL` is a StatsForecast model that splits a series into a **trend**, a **season** and a **remainder**, using
# smooth local curves (LOESS). Fit it like any other model; the pieces are in `fitted_`.

# %%
sf = StatsForecast(models=[MSTL(season_length=12)], freq="MS")
sf.fit(air)
parts = sf.fitted_[0, 0].model_             # row 0: the first series; column 0: the first model
parts.insert(0, "ds", air["ds"].values)
parts.round(1).head()

# %%
fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
for ax, column, color in zip(axes, ("data", "trend", "seasonal", "remainder"), (BLUE, TEAL, PURPLE, GREY)):
    ax.plot(parts["ds"], parts[column], color=color); ax.set_ylabel(column)
plt.tight_layout(); plt.show()

july = parts.loc[parts["ds"].dt.month == 7, "seasonal"].to_numpy()       # the 12 Julys, 1949 to 1960
print(f"July's seasonal effect: {july[0]:+.0f} thousand in 1949, {july[-1]:+.0f} thousand in 1960")
print("check, December 1960: trend + seasonal + remainder =", round(parts[["trend", "seasonal", "remainder"]].iloc[-1].sum(), 1), "and the data says", parts["data"].iloc[-1])

# %% [markdown]
# The three pieces add up to the data, row by row. And the season is **not the same every year**: July is 41 thousand
# above the trend in 1949 and 99 thousand above it in 1960. The classical decomposition in the Module 1 video gives one
# fixed season for all years (July: +64); MSTL lets the season change slowly, which fits this series better.
#
# Run it on the log and the pieces multiply instead of adding: the season becomes a percentage of the trend.

# %%
log_air = air.assign(y=np.log(air["y"]))
sf_log = StatsForecast(models=[MSTL(season_length=12)], freq="MS")
sf_log.fit(log_air)
log_parts = sf_log.fitted_[0, 0].model_
july_pct = 100 * (np.exp(log_parts["seasonal"][air["ds"].dt.month == 7].to_numpy()) - 1)
print(f"July, as a percentage above the trend: {july_pct[0]:+.0f}% in 1949, {july_pct[-1]:+.0f}% in 1960")

# %% [markdown]
# ## What to keep
#
# - One table shape for everything: `unique_id`, `ds`, `y`, plus a frequency.
# - Find gaps with `fill_gaps`, and fill them only when you know what they mean.
# - A log (or Box-Cox) for swings that grow; differences for a trend and a season.
# - The ADF test is about wandering, not about growing swings. On a seasonal series, read it together with the plot.
# - `MSTL` shows the trend, the season and what is left.
#
# Next: [`02_benchmarks_and_scoring.ipynb`](02_benchmarks_and_scoring.ipynb), the forecasts every model has to beat,
# and how to score them.
