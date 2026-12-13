# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/03-exponential-smoothing/02_ets_and_autoets.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # ETS and AutoETS in Python with StatsForecast: models, AICc, prediction intervals
#
# The code for the video **"ETS and AutoETS in Python with StatsForecast: Models, AICc, Prediction Intervals"**
# (Advanced Time Series Forecasting, Module 3, part 6). The ideas are drawn in Module 3, parts 3 and 4: an ETS model
# is an exponential smoothing method plus an assumption about its errors, which gives a prediction interval, a
# likelihood and a way to choose between models.
#
# The steps:
#
# 1. **three letters**: asking for one ETS model by name
# 2. **opening a fitted model**: parameters, sigma squared, AICc
# 3. **a forbidden model**: why ETS(A,A,M) is refused here
# 4. **a loop over candidates**, and what `AutoETS` picks on its own
# 5. **prediction intervals**
# 6. **residuals**: should we believe the band?
# 7. **the eye against the automatic pick**, settled on test data
# 8. **Apple**: a series with nothing to find
# 9. **the last step**: fit on everything and forecast the future
#
# **Forecast horizons, with Tx (values in) and Ty (values out).** One step ahead is Ty = 1 on real data; multi-step
# runs the model's equations forward from the last month. ETS models have no input window: their states (level,
# trend, season) carry the history, so there is no Tx to choose and no multi-output version (that is for the machine
# learning and deep learning modules).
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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, SeasonalNaive
from utilsforecast.preprocessing import fill_gaps
from utilsforecast.plotting import plot_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mape

import statsforecast, utilsforecast
print("statsforecast", statsforecast.__version__, "| utilsforecast", utilsforecast.__version__)

# %% [markdown]
# ## The data, as in every notebook of this course
#
# Airline passengers per month, in thousands. Training: the 132 months to December 1959. Test: the 12 months of 1960.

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

def score(forecasts, actual, decimals=1):
    """One row per error measure, one column per model. MAPE is turned into percent."""
    table = evaluate(forecasts.merge(actual, on=["unique_id", "ds"]), metrics=[mae, mape])
    table = table.drop(columns="unique_id").set_index("metric")
    table.loc["mape"] *= 100
    return table.round(decimals)

print(len(train), "training months,", len(test), "test months")

# %% [markdown]
# ## One line first: `AutoETS` with no settings
#
# It tries a whole family of models and hands back the one it likes best. What does it pick for a series that has
# climbed for eleven years?

# %%
auto = AutoETS(season_length=12).fit(train["y"].to_numpy())
auto.model_["method"]

# %% [markdown]
# ETS(M,N,M): no trend. The rest of this notebook opens that box.
#
# ## 1. Three letters
#
# An ETS model is named by three letters: **E**rror, **T**rend, **S**eason.
#
# | Letter | Choices |
# |---|---|
# | error | `A` additive, `M` multiplicative |
# | trend | `N` none, `A` additive (and it can be damped) |
# | season | `N` none, `A` additive, `M` multiplicative |
#
# In StatsForecast the three letters are one string, `model=`. `damped=True` or `False` forces the damping; left out,
# the library tries both and keeps the better one. `alias=` gives each model a short name for the tables.

# %%
candidates = [
    AutoETS(season_length=12, model="ANN", alias="ANN"),                 # simple exponential smoothing, as a model
    AutoETS(season_length=12, model="AAN", alias="AAN"),                 # Holt's method with additive errors
    AutoETS(season_length=12, model="AAA", damped=False, alias="AAA"),   # additive Holt-Winters, not damped
    AutoETS(season_length=12, model="MAM", alias="MAM"),                 # Holt-Winters, multiplicative season and error
]
sf = StatsForecast(models=candidates, freq="MS")
forecasts = sf.forecast(df=train, h=12)
score(forecasts, test)

# %% [markdown]
# ## 2. Opening a fitted model
#
# `fit` keeps the fitted models in `sf.fitted_`: one row per series, one column per model. `sf.fitted_[0, 0]` is the
# first model (ANN) for the first series, and its `model_` is a dictionary.

# %%
sf.fit(df=train)
ann = sf.fitted_[0, 0].model_
print("method:", ann["method"])
print("par (alpha, beta, gamma, phi):", np.round(ann["par"][:4], 4))
print("sigma2:", round(ann["sigma2"], 1), "  its square root:", round(np.sqrt(ann["sigma2"]), 1))
print("aicc:", round(ann["aicc"], 1))

# %% [markdown]
# - `method`: the name, ETS(A,N,N).
# - `par`: the parameters, in the order alpha, beta, gamma, phi, then the starting states. Alpha is 0.9999: on this
#   series simple smoothing turns into the naive forecast. The others are empty (`nan`): no trend, no season.
# - `sigma2`: the variance of the errors, the number the prediction interval is built from. Its root is about 32
#   thousand passengers. (StatsForecast divides the sum of squared errors by the number of months minus the number of
#   parameters, a small correction.)
# - `aicc`: the score used to compare models. Lower is better.
#
# Now the same for MAM, the fourth model in the list.

# %%
mam = sf.fitted_[0, 3].model_
print("method:", mam["method"])
print("par (alpha, beta, gamma, phi):", np.round(mam["par"][:4], 4))
print("sigma2:", round(mam["sigma2"], 4), "  its square root:", round(np.sqrt(mam["sigma2"]), 2))
print("aicc:", round(mam["aicc"], 1))

# %% [markdown]
# Alpha is 0.02: the level barely moves, because the trend and the season now explain the movement. With a
# multiplicative error, `sigma2` is a variance in relative terms: its root, about 0.06, is a typical error of 6 percent.
#
# One detail: the beta in `par` is the model's beta, which is alpha times the beta star of Holt's method. To get beta
# star, divide by alpha.

# %%
print("beta star of MAM:", round(mam["par"][1] / mam["par"][0], 3))

# %% [markdown]
# ## 3. A forbidden model: ETS(A,A,M)
#
# Additive error, additive trend, multiplicative season. It was the winner in my older video on this topic (made with
# another library). Ask for it:

# %%
try:
    AutoETS(season_length=12, model="AAM").fit(train["y"].to_numpy())
except Exception as error:
    print(type(error).__name__, ":", error)

# %% [markdown]
# **Why a library forbids a model.** In ETS(A,A,M) the season multiplies, but the error is added, in passengers. So
# in the equations that update the states, the error is divided by a state: in the level equation by the seasonal
# number, in the seasonal equation by the level plus the trend.
#
# $$\ell_t = \ell_{t-1} + b_{t-1} + \alpha\,\varepsilon_t / s_{t-m} \qquad s_t = s_{t-m} + \gamma\,\varepsilon_t / (\ell_{t-1} + b_{t-1})$$
#
# An additive error has no floor: it is a bell curve in passengers, the same width at any level. Nothing stops a
# simulated future from pushing the level toward zero or below it, and then those divisions blow up. For this
# combination the forecast variance is not finite, so an honest prediction interval cannot be written down. The
# textbook (Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*) normally leaves these models out, and
# R's `ets()`, which StatsForecast's ETS was ported from, blocks them by default. StatsForecast keeps that rule.
#
# The same rule explains the letters you can use: a multiplicative season wants a multiplicative error. That is why
# multiplicative Holt-Winters is ETS(M,A,M) here.
#
# **The other side.** On a series that stays far above zero, like this one, the forbidden model works fine as a point
# forecaster. statsmodels, the package under my older videos, allows it. The next cell is optional and the one place
# this course steps outside Nixtla for a classical model: it reproduces that number.

# %%
from statsmodels.tsa.exponential_smoothing.ets import ETSModel     # optional: statsmodels, for comparison only

aam = ETSModel(train["y"].reset_index(drop=True), error="add", trend="add", seasonal="mul",
               seasonal_periods=12).fit(disp=False, maxiter=5000)
aam_1960 = test[["unique_id", "ds"]].assign(AAM_statsmodels=np.asarray(aam.forecast(12)))
score(aam_1960, test)

# %% [markdown]
# 2.0 percent on 1960, against 4.0 for MAM in StatsForecast. So if you see a better number in an older video, this is
# why: different libraries, different rules. Know which rule you are under.
#
# ## 4. A loop over the candidates, then `AutoETS`
#
# Fit each model string, open `model_`, keep the name and the AICc.

# %%
rows = []
for code in ["ANN", "AAN", "AAA", "MAM", "MNM"]:
    fitted = AutoETS(season_length=12, model=code, damped=False).fit(train["y"].to_numpy()).model_
    rows.append({"model": fitted["method"], "aicc": round(fitted["aicc"], 1)})
pd.DataFrame(rows)

# %% [markdown]
# One row at a time: ANN 1,559. AAN 1,563, worse: a trend alone does not pay for its extra parameters. AAA 1,486: the
# season is in and the score drops. MAM 1,363. MNM 1,297.5, the lowest.
#
# `AutoETS` with no model string uses `model="ZZZ"`, where `Z` means "choose for me". It fits the candidates and keeps
# the lowest AICc (StatsForecast selects by AICc by default):

# %%
print(auto.model_["method"], "  aicc:", round(auto.model_["aicc"], 1))

# %% [markdown]
# ETS(M,N,M), the bottom row of our table. `AutoETS` is not magic: it is this loop, over more candidates.
#
# A note for the careful: the automatic pick depends on the optimizer. ETS(M,A,M) contains ETS(M,N,M) (a trend of zero),
# yet StatsForecast's search stops with a worse fit for it; statsmodels, on the same data, would rank the model with
# the trend first by AICc. An automatic pick is a starting point, and test data is the check (step 7).
#
# ## 5. Prediction intervals
#
# Add `level=[80, 95]` to `forecast`. Each model gets four more columns: `lo-80`, `hi-80`, `lo-95`, `hi-95`, the lower
# and upper ends of each interval.

# %%
forecasts = sf.forecast(df=train, h=12, level=[80, 95])
print(forecasts.columns.tolist())
for name in ["ANN", "MAM"]:
    lo, hi = forecasts[f"{name}-lo-95"].to_numpy(), forecasts[f"{name}-hi-95"].to_numpy()
    print(f"{name}: one month ahead {lo[0]:.0f} to {hi[0]:.0f}, twelve months ahead {lo[-1]:.0f} to {hi[-1]:.0f}")

# %%
plot_series(air, forecasts[["unique_id", "ds", "ANN", "ANN-lo-95", "ANN-hi-95", "MAM", "MAM-lo-95", "MAM-hi-95"]],
            level=[95], max_insample_length=48)

# %% [markdown]
# ANN: a flat line at 405 and a band that opens fast. It has no trend and no season, so all of that lands in its error.
# MAM: the forecast waves and the band hugs it.
#
# Did 1960 land inside? Count the test months between `lo-95` and `hi-95`.

# %%
actual = test["y"].to_numpy()
for name in ["ANN", "MAM"]:
    inside = (actual >= forecasts[f"{name}-lo-95"].to_numpy()) & (actual <= forecasts[f"{name}-hi-95"].to_numpy())
    print(name, ":", inside.sum(), "of 12 months inside the 95% band")

# %% [markdown]
# 10 of 12 for MAM. For a 95 percent band we would hope for 11 or 12, so it is a little too confident. The band rests on
# the assumption that the errors are normal, independent, with one fixed spread: it is only as good as that assumption.
#
# ## 6. Residuals: check the assumption
#
# If a model has captured everything, what is left over should look like **white noise**: no trend, no wave, no
# pattern. `fitted=True` keeps the fitted values; `forecast_fitted_values()` returns the training table with a fitted
# value next to every real value.

# %%
sf.forecast(df=train, h=12, fitted=True)
fitted_values = sf.forecast_fitted_values()
residuals = pd.DataFrame({
    "ANN": fitted_values["y"] - fitted_values["ANN"],                              # additive error: real minus fitted
    "MAM": (fitted_values["y"] - fitted_values["MAM"]) / fitted_values["MAM"],     # multiplicative error: in percent of the fitted value
}).set_index(fitted_values["ds"])

fig, axes = plt.subplots(1, 2, figsize=(12, 3))
for ax, name in zip(axes, residuals.columns):
    residuals[name].plot(ax=ax, title=f"{name} residuals"); ax.axhline(0, color="grey", lw=0.8)
plt.tight_layout()

# %% [markdown]
# ANN's residuals carry a wave every twelve months that grows over time. Put a number on it: the correlation of the
# residuals with themselves twelve months apart. For white noise it should stay inside plus or minus 1.96 / √132 = 0.17.
#
# MAM's error is multiplicative, so its residual is the relative one, (real − fitted) / fitted, as its model defines it.

# %%
def autocorrelation(r, lag):
    r = np.asarray(r) - np.mean(r)
    return np.sum(r[lag:] * r[:-lag]) / np.sum(r * r)

print("limit for white noise: ±", round(1.96 / np.sqrt(len(train)), 2))
for name in residuals.columns:
    print(name, ": correlation twelve months apart", round(autocorrelation(residuals[name], 12), 2))

# %% [markdown]
# ANN: 0.82. The residuals are screaming that this is not a good model: the season is still in there. MAM: 0.10,
# inside the limits, much closer to noise. Before you believe a forecast or its band, plot the residuals.
#
# ## 7. The eye against the automatic pick
#
# `AutoETS` picked MNM, no trend. The chart says trend and a growing season: MAM. Let data the models have not seen
# decide, at three horizons, with seasonal naive as the benchmark.

# %%
judges = [AutoETS(season_length=12, alias="AutoETS"), AutoETS(season_length=12, model="MAM", alias="MAM"),
          SeasonalNaive(season_length=12)]
sf_judge = StatsForecast(models=judges, freq="MS")

multi_step = sf_judge.forecast(df=train, h=12)                                       # all of 1960 from December 1959
one_step = sf_judge.cross_validation(df=air, h=1, n_windows=12, step_size=1)         # each month from the real months before it
five_years = sf_judge.cross_validation(df=air, h=12, n_windows=5, step_size=12)      # 1956 to 1960

per_year = evaluate(five_years, metrics=[mape]).drop(columns=["unique_id", "metric", "cutoff"]) * 100   # one row per test year
pd.DataFrame({"multi-step 1960": score(multi_step, test).loc["mape"],
              "one step ahead 1960": score(one_step.drop(columns=["cutoff", "y"]), test).loc["mape"],
              "five test years, average": per_year.mean().round(1)})

# %% [markdown]
# Multi-step 1960: the automatic pick 7.2 percent, MAM 4.0. One step ahead: 4.6 against 4.1. Five test years: 7.7
# against 5.7, and seasonal naive 9.7. Both beat the benchmark, and the model chosen by looking at the chart beats the
# automatic one.
#
# Before running anything, look at the series and form a belief about what it contains. Use `AutoETS` as a fast first
# answer, then check it against that belief with cross-validation.
#
# (For anyone coming from my older video: its best 1960 score was about 2 percent, from ETS(A,A,M) in statsmodels.
# StatsForecast refuses that model and damps or fits the others a little differently, so its best here is about 4.)
#
# ## 8. Apple: a series with no season to find
#
# Apple's daily closing price, on a business-day calendar (holidays carry the last price forward, as in Module 2).
# Training: 2018 to the end of 2022. Test: all of 2023. A stock has no season: `season_length=1`.

# %%
apple = read_data("apple_stock.csv").rename(columns={"date": "ds", "close": "y"})
apple["ds"] = pd.to_datetime(apple["ds"])
apple.insert(0, "unique_id", "apple")
apple = fill_gaps(apple, freq="B")           # every Monday to Friday
apple["y"] = apple["y"].ffill()              # a closed market: the last price still stands
apple_train = apple[apple["ds"] < "2023-01-01"]
apple_test = apple[apple["ds"] >= "2023-01-01"]

sf_apple = StatsForecast(models=[AutoETS(season_length=1, alias="AutoETS")], freq="B")
apple_fc = sf_apple.forecast(df=apple_train, h=len(apple_test), level=[95])
sf_apple.fit(df=apple_train)
print("pick:", sf_apple.fitted_[0, 0].model_["method"])
print(f"last training price {apple_train['y'].iloc[-1]:.1f}; forecast for the last day of 2023 {apple_fc['AutoETS'].iloc[-1]:.1f}; "
      f"real {apple_test['y'].iloc[-1]:.1f}")
print(f"95% band one day ahead {apple_fc['AutoETS-lo-95'].iloc[0]:.0f} to {apple_fc['AutoETS-hi-95'].iloc[0]:.0f}; "
      f"a year ahead {apple_fc['AutoETS-lo-95'].iloc[-1]:.0f} to {apple_fc['AutoETS-hi-95'].iloc[-1]:.0f}")
score(apple_fc[["unique_id", "ds", "AutoETS"]], apple_test)

# %%
plot_series(apple, apple_fc, level=[95], max_insample_length=500)

# %% [markdown]
# ETS(M,A,N): an error in percent, a small trend, no season. The forecast rises slowly from 129.2 to 148 dollars; the
# real price at the end of 2023 was 192.5, and over the year the forecast is 18.9 percent off. The band: 124 to 134 one
# day ahead, 66 to 230 a year ahead. On the airline series the band stayed narrow for a year because the pattern
# repeats; here it opens almost at once. That is the model telling the truth: a model can only find what is there.
#
# ## 9. The last step: fit on everything, forecast the future
#
# Once a model is chosen, 1960 is no longer needed as a test. Fit on all 144 months and forecast the 24 months nobody
# has seen, with the band.

# %%
sf_final = StatsForecast(models=[AutoETS(season_length=12, model="MAM", alias="MAM")], freq="MS")
future = sf_final.forecast(df=air, h=24, level=[95])
future.iloc[[0, 6, 18]].round(0)

# %%
plot_series(air, future, level=[95])

# %% [markdown]
# January 1961: 448 thousand passengers. July 1961: 627 thousand, with a band from 575 to 679. July 1962: 674. This is
# the forecast you would hand to someone.
#
# To use it tomorrow without fitting again, save the fitted object and load it back:

# %%
sf_final.fit(df=air)
sf_final.save("airline_mam.pkl")
loaded = StatsForecast.load("airline_mam.pkl")
loaded.predict(h=1)

# %% [markdown]
# These bands rest on the normal assumption of the theory videos. StatsForecast can also build intervals from a model's
# own past errors, with no bell curve at all: **conformal prediction**, which gets its own video.
#
# ## What to keep
#
# - An ETS model is three letters, one string in `AutoETS(model=...)`. Holt and Holt-Winters are ETS models.
# - `sf.fitted_[i, j].model_` has `method`, `par` (alpha, beta, gamma, phi), `sigma2` and `aicc`.
# - Some combinations are refused because their bands cannot be trusted; another library may allow them.
# - `AutoETS()` keeps the lowest AICc. Treat it as a first answer: your eyes and cross-validation have the last word.
# - `level=[80, 95]` gives the prediction intervals; the residuals tell you whether to believe them.
#
# **Working with an AI coding assistant:** ask it to run this on your own series or to add candidates to the loop. Then
# check for yourself: the split is by time, the benchmark is in the table, and the residuals look like noise.
