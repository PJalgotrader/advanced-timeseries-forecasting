# %% [markdown]
# <!-- notebook-header -->
# <a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>
#
# <a href="https://colab.research.google.com/github/PJalgotrader/advanced-timeseries-forecasting/blob/main/nixtla/01_nixtla_three_horizons.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> &nbsp; Run it in Colab. To keep your changes, choose **File → Save a copy in Drive** first.
#
# <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Watch_the_video-D0A63C?style=for-the-badge&logo=youtube&logoColor=0A1020" alt="Watch the video"></a> <a href="https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8"><img src="https://img.shields.io/badge/Advanced_Time_Series_Forecasting-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="Advanced Time Series Forecasting"></a> <a href="https://pedramjahangiry.com"><img src="https://img.shields.io/badge/pedramjahangiry.com-0A1020?style=for-the-badge&logo=googlechrome&logoColor=E8C468" alt="pedramjahangiry.com"></a> <a href="https://pedramjahangiry.com/newsletter.html"><img src="https://img.shields.io/badge/Newsletter-0A1020?style=for-the-badge&logo=substack&logoColor=E8C468" alt="Newsletter"></a> <a href="https://www.youtube.com/@pedramjahangiry"><img src="https://img.shields.io/badge/YouTube-0A1020?style=for-the-badge&logo=youtube&logoColor=E8C468" alt="YouTube"></a> <a href="https://www.linkedin.com/in/pedram-jahangiry-cfa-5778015a"><img src="https://img.shields.io/badge/LinkedIn-0A1020?style=for-the-badge&logo=linkedin&logoColor=E8C468" alt="LinkedIn"></a> <a href="https://x.com/pjalgo"><img src="https://img.shields.io/badge/%40pjalgo-0A1020?style=for-the-badge&logo=x&logoColor=E8C468" alt="@pjalgo"></a> <a href="https://github.com/PJalgotrader"><img src="https://img.shields.io/badge/GitHub-0A1020?style=for-the-badge&logo=github&logoColor=E8C468" alt="GitHub"></a>
#
# ---

# %% [markdown]
# # Nixtla in Python: one step, multi-step and multi-output, with every family
#
# One library, four packages: **StatsForecast** (classical econometrics), **MLForecast** (machine learning),
# **NeuralForecast** (deep learning) and **utilsforecast** (the scorer and plots the other three share).
#
# The data: monthly airline passengers, 1949 to 1960. Training: 132 months, up to December 1959. Test: the 12 months
# of 1960, hidden until the end. Every model is scored the same way: the mean absolute percentage error (MAPE) and the
# mean absolute error (MAE) on 1960.
#
# **Three horizons, with Tx (values in) and Ty (values out):**
#
# | Horizon | What it means | In Nixtla |
# |---|---|---|
# | one step ahead | each month of 1960 forecast from the real months before it; the model is trained once | `cross_validation(h=1, n_windows=12, step_size=1, refit=False)` |
# | multi-step | a Ty = 1 model fed its own forecasts, 12 times | `forecast(h=12)`, `predict(h=12)`, `recurrent=True` (RNN, GRU, LSTM) or a loop |
# | multi-output | a Ty = 12 model: the whole year in one shot | MLForecast `fit(max_horizon=12)`; NeuralForecast `h=12` |

# %% [markdown]
# **Running on Google Colab?** The next cell installs the four Nixtla packages there, and does nothing anywhere
# else. On Colab, restart the session when it finishes (**Runtime → Restart session**), then carry on from the
# cell after it. Anywhere else, set up the environment once (see the installation video) and skip it.

# %%
import subprocess, sys

if "google.colab" in sys.modules:   # Colab only: the Nixtla packages are not preinstalled there
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "statsforecast", "mlforecast", "neuralforecast", "utilsforecast"], check=True)
    print("Installed. Now restart the session (Runtime > Restart session) and run the next cell.")
else:
    print("Not on Colab: nothing to install here.")

# %%
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, AutoARIMA, AutoETS
from mlforecast import MLForecast
from mlforecast.target_transforms import Differences
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from neuralforecast import NeuralForecast
from neuralforecast.models import MLP, LSTM
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mape, mae

import statsforecast, mlforecast, neuralforecast, utilsforecast
print("statsforecast", statsforecast.__version__, "| mlforecast", mlforecast.__version__,
      "| neuralforecast", neuralforecast.__version__, "| utilsforecast", utilsforecast.__version__)

# On a Mac only (Colab, Windows and Linux are unchanged), two lines keep the LSTM from crashing:
import sys, torch
ON_MAC = sys.platform == "darwin"
if ON_MAC:
    torch.set_num_threads(1)                     # PyTorch and scikit-learn each bring their own OpenMP: one thread avoids the clash
LSTM_DEVICE = "cpu" if ON_MAC else "auto"        # LSTM(recurrent=True) does not run on a Mac's GPU (MPS)

# %% [markdown]
# ## 1. The data: one long table, three columns
#
# Every Nixtla package reads the same table: `unique_id` (which series), `ds` (the date) and `y` (the value).
# With one series, `unique_id` is the same word in every row. With a thousand stores, it would be the store's name,
# and nothing else in the code would change.

# %%
try:
    df = pd.read_csv("../data/airline_passengers.csv")
except FileNotFoundError:   # running somewhere without the repository, for example in a hosted notebook
    df = pd.read_csv("https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/data/airline_passengers.csv")
df = df.rename(columns={"Month": "ds", "Passengers": "y"})
df["ds"] = pd.to_datetime(df["ds"])
df["unique_id"] = "airline"

train = df[df["ds"] < "1960-01-01"]          # 1949 to 1959: 132 months
test = df[df["ds"] >= "1960-01-01"]          # the 12 months of 1960
print(len(train), "training months,", len(test), "test months")
df.head()

# %% [markdown]
# ## The scorer, from utilsforecast
#
# One function for every package: it puts the forecasts next to the actual values of 1960 and returns MAPE (as a
# fraction: 0.035 is 3.5 percent) and MAE (in passengers, thousands) for each model.

# %%
def score(forecasts):
    scored = forecasts.drop(columns=["y", "cutoff"], errors="ignore").merge(test, on=["unique_id", "ds"])
    return evaluate(scored, metrics=[mape, mae])

# %% [markdown]
# ## 2. StatsForecast: classical econometrics
#
# Seasonal naive is the benchmark: every month copies the same month a year earlier. The Auto models choose their own
# form. A classical model has no Tx: its equations decide how much of the past matters.

# %%
sf = StatsForecast(
    models=[SeasonalNaive(season_length=12), AutoARIMA(season_length=12), AutoETS(season_length=12)],
    freq="MS",
)

# one step ahead: trained once on the data up to December 1959, then 12 windows of 1 month, 1 month apart
one_step = sf.cross_validation(df=df, h=1, n_windows=12, step_size=1, refit=False)
score(one_step)

# %%
# multi-step: the whole year from December. Classical models are recursive by nature.
multi_step = sf.forecast(df=train, h=12)
score(multi_step)

# %% [markdown]
# Multi-output is not available in StatsForecast: ARIMA and exponential smoothing are built the multi-step way.

# %% [markdown]
# ## 3. MLForecast: machine learning
#
# `lags=list(range(1, 13))` is Tx = 12: the 12 previous months become 12 feature columns.
# `Differences([1, 12])` takes away the trend and the season before the models learn, and adds them back at the end.

# %%
def make_mlf():
    return MLForecast(
        models=[LinearRegression(), RandomForestRegressor(n_estimators=200, random_state=0)],
        freq="MS",
        lags=list(range(1, 13)),                  # Tx = 12
        target_transforms=[Differences([1, 12])],
    )

make_mlf().preprocess(train).head()               # the feature table it builds: 107 rows, lag1 to lag12

# %%
one_step = make_mlf().cross_validation(df=df, n_windows=12, h=1, step_size=1, refit=False)
score(one_step)

# %%
multi_step = make_mlf().fit(train).predict(h=12)                       # recursive: the default
score(multi_step)

# %%
multi_output = make_mlf().fit(train, max_horizon=12).predict(h=12)     # direct: 12 models, one per month ahead
score(multi_output)

# %% [markdown]
# ## 4. NeuralForecast: deep learning
#
# `input_size` is Tx (12 months in) and `h` is Ty: how many months the network forecasts at once. The MLP has `h` units
# in its last layer. By default the LSTM has 1 unit there, used at each of the last `h` time steps. A network starts from random
# weights, so change `random_seed` and run again: the video reports the middle of 10 runs.

# %%
def mlp(h):
    return MLP(h=h, input_size=12, hidden_size=64, num_layers=2, max_steps=500, scaler_type="robust", random_seed=0)

def lstm(h, recurrent=False):
    return LSTM(h=h, input_size=12, encoder_hidden_size=64, recurrent=recurrent, max_steps=500,
                scaler_type="robust", random_seed=0, accelerator=LSTM_DEVICE)

# one step ahead: both networks with h = 1, and the same cross validation call
nf = NeuralForecast(models=[mlp(1), lstm(1)], freq="MS")
one_step = nf.cross_validation(df=df, n_windows=12, step_size=1, refit=False)
score(one_step)

# %%
# multi-step, the LSTM: recurrent=True (RNN and GRU have it too) trains it on 1 month ahead and feeds each forecast back in, 12 times
nf = NeuralForecast(models=[lstm(12, recurrent=True)], freq="MS")
nf.fit(df=train)
score(nf.predict())

# %%
# multi-step, the MLP: no switch, so a loop. Each forecast is added to the history as if it were real.
nf = NeuralForecast(models=[mlp(1)], freq="MS")
nf.fit(df=train)
history = train.copy()
for month in range(12):
    nxt = nf.predict(df=history)      # 1 month ahead
    nxt = nxt.rename(columns={"MLP": "y"})
    history = pd.concat([history, nxt], ignore_index=True)
score(history.tail(12).rename(columns={"y": "MLP"}))

# %%
# multi-output: h = 12, one network with 12 outputs, the whole year in one shot
nf = NeuralForecast(models=[mlp(12), lstm(12)], freq="MS")
nf.fit(df=train)
score(nf.predict())

# %% [markdown]
# ## When a recursive network goes flat: detrend and deseasonalize
#
# The recursive LSTM above forecasts a nearly flat year: with a memory length of 12 months (`input_size`, Tx), fed its
# own forecasts, it loses the season. A longer memory helps (24 months scored 8.2 percent in the video, over 10 runs),
# but every extra month of memory costs a training window, and this series has only 132 months.
#
# So take away the trend and the season, let the network learn the change, and add them back afterwards. One
# condition: `scaler_type="identity"`. NeuralForecast rescales every input window on its own, and a detrended,
# deseasonalized series hovers around zero, so that rescaling breaks it.

# %%
d = df.copy()
d["y"] = d["y"].diff(1).diff(12)                 # this month's change, minus the same change a year ago
d = d.dropna()
nf = NeuralForecast(models=[LSTM(h=12, input_size=12, encoder_hidden_size=64, recurrent=True, max_steps=500,
                                 scaler_type="identity", random_seed=0, accelerator=LSTM_DEVICE)], freq="MS")
nf.fit(df=d[d["ds"] < "1960-01-01"])
change = nf.predict()["LSTM"].to_numpy()
level = train["y"].tolist()                      # add the trend and the season back, month by month
for c in change:
    level.append(c + level[-1] + level[-12] - level[-13])
detrended = test[["unique_id", "ds"]].assign(LSTM=level[-12:])
score(detrended)

# %% [markdown]
# Honest note: on this same series, forecasting no change at all (each month's change equals the same change a year
# ago) scores 4.8 percent for the year. The networks only just beat it, or not at all, and the linear regression with
# 12 lags still wins.

# %% [markdown]
# ## Things to try (with an AI coding assistant, if you like)
#
# - Add `LGBMRegressor` from LightGBM to the MLForecast models.
# - Use 24 months of input instead of 12 (`lags`, `input_size`).
# - Swap in your own data: three columns, the right `freq`.
# - Whatever comes back, check four things: the table, the split (by time), the benchmark (still beaten) and the
#   horizon you are reporting.
