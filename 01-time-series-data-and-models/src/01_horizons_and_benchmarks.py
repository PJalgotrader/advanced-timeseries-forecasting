# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/01-time-series-data-and-models/01_horizons_and_benchmarks.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://youtu.be/VVd1EK2X7Kc"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # Forecasting horizons and the simple benchmarks
#
# The code behind the video **"Forecasting Strategies: One-Step, Multi-Step, Multi-Output"** (Advanced Time Series Forecasting,
# Module 1, part 2).
#
# Two things every forecasting project settles before any model is built:
#
# - **how far ahead, and how**: Tx values in, Ty values out, and h steps ahead; one step, multi-step or multi-output
# - **compared with what**: the benchmarks that cost nothing (mean, naive, drift, seasonal naive)
#
# Setup is not covered here: it changes every year. Watch the setup video for the current year.

# %%
import numpy as np
import pandas as pd

# %% [markdown]
# ## The data
#
# Airline passengers per month, in thousands, 1949 to 1960. The last 12 months (1960) are the test year, and every
# forecast below is scored on them.

# %%
try:
    df = pd.read_csv("../data/airline_passengers.csv")
except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
    df = pd.read_csv("https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/airline_passengers.csv")

passengers = df["Passengers"].to_numpy(float)
N_TEST = 12
train, test = passengers[:-N_TEST], passengers[-N_TEST:]

def mape(forecast, truth):
    """Mean absolute percentage error: on average, how many percent the forecast is away from the truth."""
    return float(100 * np.mean(np.abs(np.asarray(forecast) - np.asarray(truth)) / np.asarray(truth)))

# %% [markdown]
# ## The four benchmarks, for the whole of 1960, made in December 1959
#
# - **mean**: the average of everything so far
# - **naive**: the last value, repeated
# - **drift**: a line from the first value to the last, extended
# - **seasonal naive**: each month repeats the same month one year earlier
#
# And one more, from the opening of part 1: seasonal naive scaled by last year's growth.

# %%
steps = np.arange(1, N_TEST + 1)
slope = (train[-1] - train[0]) / (len(train) - 1)                 # the drift per month
growth = train[-12:].sum() / train[-24:-12].sum()                 # 1959 against 1958

whole_year = {
    "mean": np.full(N_TEST, train.mean()),
    "naive": np.full(N_TEST, train[-1]),
    "drift": train[-1] + slope * steps,
    "seasonal naive": train[-12:],
    "seasonal naive x growth": train[-12:] * growth,
}
for name, forecast in whole_year.items():
    print(f"{name:24s} {mape(forecast, test):5.1f}%")

# %% [markdown]
# ## The same benchmarks one step ahead
#
# Now every month of 1960 is forecast from the real value of the month before it.

# %%
one_step = {
    "naive": passengers[-N_TEST - 1:-1],
    "drift": passengers[-N_TEST - 1:-1] + slope,
    "seasonal naive": passengers[-N_TEST - 12:-12],
}
for name, forecast in one_step.items():
    print(f"{name:24s} {mape(forecast, test):5.1f}%")

# %% [markdown]
# ## One model, three horizons
#
# A linear model on the last Tx values, fitted by least squares. Windows are cut with a few lines of NumPy.

# %%
def make_windows(series, Tx, Ty):
    """Rows of Tx values in a row (the features) and the Ty values that follow them (the target)."""
    rows = len(series) - Tx - Ty + 1
    X = np.array([series[i:i + Tx] for i in range(rows)])
    Y = np.array([series[i + Tx:i + Tx + Ty] for i in range(rows)])
    return X, Y

def fit(X, Y):
    """Least squares with an intercept. Returns the weights: the intercept first, then the oldest lag to the newest."""
    weights, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)
    return weights

def predict(weights, window):
    return np.r_[1.0, window] @ weights

def three_horizons(Tx):
    X1, Y1 = make_windows(train, Tx, 1)
    w1 = fit(X1, Y1[:, 0])
    # one step ahead: each month of 1960 from the Tx real months before it
    one = np.array([predict(w1, passengers[len(passengers) - N_TEST + i - Tx:len(passengers) - N_TEST + i]) for i in range(N_TEST)])
    # multi-step: only data up to December 1959, each forecast fed back in
    history, multi = list(train[-Tx:]), []
    for _ in range(N_TEST):
        multi.append(float(predict(w1, np.array(history[-Tx:]))))
        history.append(multi[-1])
    # multi-output: 12 equations on the same features, one for each month ahead (Ty = 12)
    X12, Y12 = make_windows(train, Tx, N_TEST)
    direct = predict(fit(X12, Y12), train[-Tx:])
    return w1, {"one step": one, "multi-step": np.array(multi), "multi-output": direct}

for Tx in (2, 12):
    w1, forecasts = three_horizons(Tx)
    print(f"Tx = {Tx}: " + ",  ".join(f"{name} {mape(f, test):.1f}%" for name, f in forecasts.items()))
    if Tx == 2:
        print(f"   the rule: next month = {w1[0]:.0f} + {w1[2]:.2f} x this month {w1[1]:+.2f} x last month")
        # the video works this rule by hand with the rounded numbers on screen: 17, 1.26 and -0.32
        history, by_hand = list(train[-2:]), []
        for _ in range(N_TEST):
            by_hand.append(17 + 1.26 * history[-1] - 0.32 * history[-2])
            history.append(by_hand[-1])
        print(f"   by hand: January {by_hand[0]:.1f} (the truth: {test[0]:.0f}), February from that forecast {by_hand[1]:.1f} "
              f"(the truth: {test[1]:.0f}), December {by_hand[-1]:.0f} (the truth: {test[-1]:.0f}); the whole year {mape(by_hand, test):.1f}%")

# %% [markdown]
# With 2 lags the model beats the one-step benchmarks (8.4 percent against 9.4 to 10) and for the
# whole year it loses to every benchmark but the mean (20 to 21 percent, depending on how far the weights are rounded,
# against 10 for seasonal naive). Nothing about the model changed, only the horizon.
# With 12 lags, a full year of history in its window, it is good at every horizon.
#
# **So an error always comes with its horizon, and with the benchmark it was compared to.**
