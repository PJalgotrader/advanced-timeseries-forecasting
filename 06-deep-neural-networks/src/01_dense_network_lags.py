# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/06-deep-neural-networks/01_dense_network_lags.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://youtu.be/C_mw76NR15I"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # A small dense network with 2 lags and with 12 lags, at three forecasting horizons
#
# The code behind the neural network in the video **"ARIMA vs Machine Learning vs Deep Learning for Time Series"**
# (Advanced Time Series Forecasting, Module 1, part 3). It is the starting point for Module 6 (deep neural networks).
#
# **This first version uses scikit-learn's small network**, because that is what the Module 1 video's numbers were
# measured with: it trains in seconds without a graphics card. A Keras version belongs to Module 6, later in the series.
#
# The six steps: the data split by time, prepare it with the training part only, cut it into windows (Tx values in,
# Ty values out), a baseline to beat, build and train a model, score it in real units more than once.

# %%
import warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")
print("scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. The data, split by time
#
# Airline passengers per month, in thousands, 1949 to 1960. The last 12 months (1960) are the test year.

# %%
try:
    df = pd.read_csv("../data/airline_passengers.csv")
except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
    df = pd.read_csv("https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/airline_passengers.csv")

passengers = df["Passengers"].to_numpy(float)
N_TEST = 12
train, test = passengers[:-N_TEST], passengers[-N_TEST:]

# %% [markdown]
# ## 2. Prepare it
#
# A network learns best from numbers around zero. So every value is standardized: subtract the mean and divide by
# the standard deviation, both taken **from the training part only**.

# %%
mean, std = train.mean(), train.std()
scaled = (passengers - mean) / std
scaled_train = scaled[:-N_TEST]
print(f"training mean {mean:.1f}, standard deviation {std:.1f}")

# %% [markdown]
# ## 3. Cut it into windows

# %%
def make_windows(series, Tx, Ty):
    """Rows of Tx values in a row (the features) and the Ty values that follow them (the target)."""
    rows = len(series) - Tx - Ty + 1
    X = np.array([series[i:i + Tx] for i in range(rows)])
    Y = np.array([series[i + Tx:i + Tx + Ty] for i in range(rows)])
    return X, Y

# %% [markdown]
# ## 4. A baseline to beat

# %%
def mape(forecast, truth):
    return float(100 * np.mean(np.abs(np.asarray(forecast) - np.asarray(truth)) / np.asarray(truth)))

print(f"seasonal naive (copy 1959): {mape(train[-12:], test):.1f}%")

# %% [markdown]
# ## 5. Build and train a model
#
# Two hidden layers, with 24 and 8 units. With 12 lags and one output that is 12 x 24 + 24, plus 24 x 8 + 8, plus
# 8 + 1 = 521 weights. For multi-output the last layer gets 12 units instead of 1.
#
# - **One step ahead**: each month of 1960 from the real months before it.
# - **Multi-step**: from December 1959 only, each forecast fed back in.
# - **Multi-output**: a second network that answers the 12 months at once.

# %%
def network(seed):
    return MLPRegressor(hidden_layer_sizes=(24, 8), activation="relu", solver="adam", learning_rate_init=0.003,
                        max_iter=4000, tol=1e-6, n_iter_no_change=200, random_state=seed)

def three_horizons(Tx, seeds=10):
    X1, Y1 = make_windows(scaled_train, Tx, 1)
    X12, Y12 = make_windows(scaled_train, Tx, N_TEST)
    errors = {"one step": [], "multi-step": [], "multi-output": []}
    for seed in range(seeds):
        one_model = network(seed).fit(X1, Y1[:, 0])
        all_model = network(seed).fit(X12, Y12)
        one = one_model.predict(np.array([scaled[len(scaled) - N_TEST + i - Tx:len(scaled) - N_TEST + i] for i in range(N_TEST)]))
        history, multi = list(scaled_train[-Tx:]), []
        for _ in range(N_TEST):
            multi.append(float(one_model.predict(np.array(history[-Tx:])[None])[0]))
            history.append(multi[-1])
        direct = all_model.predict(scaled_train[-Tx:][None])[0]
        for name, f in (("one step", one), ("multi-step", np.array(multi)), ("multi-output", direct)):
            errors[name].append(mape(np.asarray(f) * std + mean, test))            # back to passengers
    return errors

# %% [markdown]
# ## 6. Score it, 10 runs each
#
# First with only 2 lags, then with 12.

# %%
for Tx in (2, 12):
    errors = three_horizons(Tx)
    print(f"Tx = {Tx}")
    for name, e in errors.items():
        print(f"  {name:13s} middle of 10 runs {np.median(e):5.1f}%   from {min(e):.1f} to {max(e):.1f}")

# %% [markdown]
# With 2 lags the network cannot see a season: it has never been shown the same month a year earlier. With 12 lags
# it is much better, but look at the spread across the 10 runs: same network, same data, a different random start.
# On this well-behaved series a plain linear regression on the same 12 lags scores 3.8, 3.1 and 3.2 percent, and a
# seasonal ARIMA about 3.
