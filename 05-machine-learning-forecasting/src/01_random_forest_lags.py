# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/05-machine-learning-forecasting/01_random_forest_lags.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://youtu.be/C_mw76NR15I"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # A random forest on a table of lags, at three forecasting horizons
#
# The code behind the random forest in the video **"ARIMA vs Machine Learning vs Deep Learning for Time Series"**
# (Advanced Time Series Forecasting, Module 1, part 3). It is the starting point for Module 5 (machine learning forecasting).
#
# The same six steps as every forecasting project in this repository, and three forecasting horizons:
#
# 1. the data, split by time
# 2. prepare it, using the training part only
# 3. cut it into windows (Tx values in, Ty values out)
# 4. a baseline to beat
# 5. build and train a model
# 6. score it in real units, more than once
#
# Setup is not covered here: it changes every year. Watch the setup video for the current year.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.ensemble import RandomForestRegressor

print("scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. The data, split by time
#
# Airline passengers per month, in thousands, 1949 to 1960: 144 months. The last 12 months (1960) are the **test**
# year. Everything before is for **training**. A time series is never shuffled before it is split.

# %%
try:
    df = pd.read_csv("../data/airline_passengers.csv")
except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
    df = pd.read_csv("https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/airline_passengers.csv")

passengers = df["Passengers"].to_numpy(float)
N_TEST = 12
train, test = passengers[:-N_TEST], passengers[-N_TEST:]
print(len(train), "training months,", len(test), "test months")

# %% [markdown]
# ## 2. Prepare it
#
# First try: nothing. A tree does not care about the scale of its inputs, so the raw passenger numbers go in.
# (Section 7 shows why that is not good enough for a series that keeps growing.)

# %% [markdown]
# ## 3. Cut it into windows
#
# A machine learning model does not read a series. It reads a table: rows of features and a target.
# `Tx` is how many past values go in (the lags). `Ty` is how many future values come out.

# %%
def make_windows(series, Tx, Ty):
    """Rows of Tx values in a row (the features) and the Ty values that follow them (the target)."""
    rows = len(series) - Tx - Ty + 1
    X = np.array([series[i:i + Tx] for i in range(rows)])
    Y = np.array([series[i + Tx:i + Tx + Ty] for i in range(rows)])
    return X, Y

X, Y = make_windows(passengers[:10], Tx=4, Ty=1)        # the first 10 months, as in the video
print(pd.DataFrame(np.c_[X, Y], columns=["lag 4", "lag 3", "lag 2", "lag 1", "target"]).astype(int))

# %% [markdown]
# ## 4. A baseline to beat
#
# Seasonal naive: every month of 1960 repeats the same month of 1959. The error measure is the mean absolute
# percentage error: on average, how many percent a forecast is away from the truth.

# %%
def mape(forecast, truth):
    return float(100 * np.mean(np.abs(np.asarray(forecast) - np.asarray(truth)) / np.asarray(truth)))

seasonal_naive = train[-12:]
print(f"seasonal naive: {mape(seasonal_naive, test):.1f}%")

# %% [markdown]
# ## 5. Build and train a model, at three horizons
#
# - **One step ahead**: each month of 1960 is forecast from the 12 real months before it.
# - **Multi-step**: only data up to December 1959 is used. The model forecasts January, that forecast is fed back in
#   as if it were data, and so on for 12 steps.
# - **Multi-output**: a second model is trained to answer all 12 months at once (Ty = 12). Nothing is fed back in.
#
# A forest draws random samples, so every horizon is run with 10 seeds and the middle result is reported.

# %%
def three_horizons(make_model, series, Tx, to_passengers=lambda forecast: forecast, seeds=10):
    """One step, multi-step and multi-output forecasts of the last 12 values of `series`.
    `to_passengers` turns forecasts of `series` back into passengers when the series was transformed."""
    train_part = series[:-N_TEST]
    X1, Y1 = make_windows(train_part, Tx, 1)
    X12, Y12 = make_windows(train_part, Tx, N_TEST)
    errors, forecasts = {"one step": [], "multi-step": [], "multi-output": []}, {"one step": [], "multi-step": [], "multi-output": []}
    for seed in range(seeds):
        one_model = make_model(seed).fit(X1, Y1[:, 0])
        all_model = make_model(seed).fit(X12, Y12)
        # one step ahead: the real past every time
        one = one_model.predict(np.array([series[len(series) - N_TEST + i - Tx:len(series) - N_TEST + i] for i in range(N_TEST)]))
        # multi-step: feed each forecast back in
        history, multi = list(train_part[-Tx:]), []
        for _ in range(N_TEST):
            multi.append(float(one_model.predict(np.array(history[-Tx:])[None])[0]))
            history.append(multi[-1])
        # multi-output: the whole year in one shot
        direct = all_model.predict(train_part[-Tx:][None])[0]
        for name, f in (("one step", one), ("multi-step", np.array(multi)), ("multi-output", direct)):
            f = to_passengers(np.asarray(f))
            errors[name].append(mape(f, test)); forecasts[name].append(f)
    middle = {name: forecasts[name][int(np.argsort(e)[len(e) // 2])] for name, e in errors.items()}
    return {name: float(np.median(e)) for name, e in errors.items()}, {name: (min(e), max(e)) for name, e in errors.items()}, middle

forest = lambda seed: RandomForestRegressor(n_estimators=300, random_state=seed)
score, spread, forecast = three_horizons(forest, passengers, Tx=12)

# %% [markdown]
# ## 6. Score it

# %%
for name in score:
    print(f"{name:13s} {score[name]:5.1f}%   (10 runs: {spread[name][0]:.1f} to {spread[name][1]:.1f})")
print(f"seasonal naive {mape(seasonal_naive, test):.1f}%")

# %% [markdown]
# It beats the baseline one step ahead and multi-step, not multi-output, and it is well behind a seasonal ARIMA
# (about 3 percent on this year).
#
# ## 7. Why it falls short: a tree cannot answer above what it has seen
#
# A tree answers with an average of training targets. So no forecast can be higher than the highest value in the
# training data, and this series keeps growing.

# %%
highest = max(f.max() for f in forecast.values())
print(f"highest forecast: {highest:.0f}   highest training value: {train.max():.0f}   July 1960: {test[6]:.0f}")

months = pd.date_range("1960-01", periods=12, freq="MS")
plt.figure(figsize=(10, 3.5))
plt.plot(months, test, color="#1f3a68", lw=2.5, label="the truth")
plt.plot(months, forecast["multi-step"], color="#b8860b", lw=2, label="random forest, multi-step")
plt.axhline(train.max(), color="gray", ls=":", label="the most it saw in training")
plt.title("1960: the forest never gets to the summer peak"); plt.legend(); plt.show()

# %% [markdown]
# ## 8. The fix: show the trees the growth, not the level
#
# Feature engineering again. Instead of the number of passengers, give the model the growth on the same month one
# year earlier (a difference of logarithms). A forecast of the growth is then turned back into passengers by
# multiplying with the same month of 1959.

# %%
growth = np.log(passengers[12:]) - np.log(passengers[:-12])           # 132 values
to_passengers = lambda forecast: np.exp(forecast) * passengers[-24:-12]
score_g, spread_g, forecast_g = three_horizons(forest, growth, Tx=12, to_passengers=to_passengers)

for name in score_g:
    print(f"{name:13s} raw {score[name]:5.1f}%   on growth {score_g[name]:5.1f}%")

# %% [markdown]
# One step ahead the error drops from about 5.3 to about 3.6 percent, and the multi-output forecast from about 14 to
# under 6. The multi-step forecast gets a little worse (5.6 to 7.0): errors in the growth are fed back in and add up.
# The hand work did not go away with machine learning. It moved into the features.
