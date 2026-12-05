<a href="https://pedramjahangiry.com"><img src="https://raw.githubusercontent.com/PJalgotrader/advanced-timeseries-forecasting/main/assets/header/banner.png?v=2" alt="Dr. Pedram Jahangiry: ML, deep learning and time series, explained visually" width="100%"></a>

# Advanced Time Series Forecasting

The code and slides behind my video series on forecasting with machine learning and deep learning:
**ML, deep learning & time series, explained visually.**

Each notebook goes with one video. The videos explain the ideas with pictures; the notebooks are the same thing in
code, short enough to read from top to bottom. More models are added as the series grows.

- The course, module by module (videos, slides, notebooks, tools): https://pedramjahangiry.com/courses/advanced-time-series-forecasting.html
- The playlist: https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8
- Videos: https://www.youtube.com/@pedramjahangiry
- Interactive tools and 3D books: https://pedramjahangiry.com

## What is here

| Folder | Notebook | Video |
|---|---|---|
| `01-time-series-data-and-models/` | `01_horizons_and_benchmarks.ipynb`: the simple benchmarks (mean, naive, drift, seasonal naive) and one linear model on lags, at three horizons | [Forecasting Strategies: One-Step, Multi-Step, Multi-Output, Explained Visually](https://youtu.be/VVd1EK2X7Kc) (Module 1, part 2) |
| `02-toolbox-and-python-setup/` | `01_time_series_basics_nixtla.ipynb`: the long table, frequency and gaps, log and Box-Cox, ACF and PACF, the ADF test and differencing, and a decomposition with MSTL, on airline passengers and Apple's price ([README](02-toolbox-and-python-setup/README.md)) | Time Series Analysis in Python: ACF, PACF, ADF Test, Box-Cox, Explained Visually (Module 2, part 7) |
| `02-toolbox-and-python-setup/` | `02_benchmarks_and_scoring.ipynb`: the four benchmarks in StatsForecast, multi-step with `forecast`, one step ahead and five test years with `cross_validation`, the score with `evaluate` | Naive Forecast and Time Series Cross-Validation in Python, Explained Visually (Module 2, part 8) |
| `05-machine-learning-forecasting/` | `01_random_forest_lags.ipynb`: a random forest on a table of lags, at three horizons, and why it falls short until it sees the growth instead of the level | [ARIMA vs Machine Learning vs Deep Learning for Time Series, Explained Visually](https://youtu.be/C_mw76NR15I) (Module 1, part 3) |
| `06-deep-neural-networks/` | `01_dense_network_lags.ipynb`: a small dense network with 2 and with 12 lags, at three horizons, 10 runs each | the same video (Module 1, part 3) |
| `07-deep-sequence-models/` | `01_rnn_lstm_one_series.ipynb`: RNN and LSTM on one monthly series (airline passengers), at three horizons: one step ahead, multi-step, multi-output | [RNN and LSTM in Python: Forecasting a Time Series with Keras, Step by Step](https://youtu.be/X6PwdT5-V_Q) (Module 7, part 4) |
| `07-deep-sequence-models/` | `02_rnn_lstm_weather.ipynb`: dense, convolution, RNN, LSTM, GRU and bidirectional models on weather data with 14 features | [RNN vs LSTM vs GRU in Python: 7 Models on Real Weather Data in Keras](https://youtu.be/0fZhslU5JZQ) (Module 7, part 5) |
| `nixtla/` | `01_nixtla_three_horizons.ipynb`: Nixtla's four packages (StatsForecast, MLForecast, NeuralForecast, utilsforecast) on the airline series: ARIMA, ETS, linear regression, random forest, MLP and LSTM, each at one step ahead, multi-step and multi-output ([README](nixtla/README.md), [install with uv or conda](nixtla/INSTALL.md)) | [Nixtla in Python: StatsForecast, MLForecast, NeuralForecast at Three Horizons](https://youtu.be/TisaPDvNDG0) (Module 2, part 5), with the cheat sheet, explained (part 6, a new cut is coming) and [the installation](https://youtu.be/TaEf7fobYAQ) |

The theory for the two Module 7 notebooks is in three videos: dense network vs RNN, the RNN, the LSTM.

## Slides

Every video except the Shorts has its slides as a PDF, in the `slides/` folder of its module: one page per picture, in the order
the video draws it, and every page links to its moment in the video. Each module folder also has a README that lists
its videos, slides and notebooks together ([Module 1](01-time-series-data-and-models/README.md),
[Module 2](02-toolbox-and-python-setup/README.md), [Module 7](07-deep-sequence-models/README.md), [Nixtla](nixtla/README.md)).

| Module | Part | Slides | Video |
|---|---|---|---|
| 1 | 1 | [Time series basics](01-time-series-data-and-models/slides/module-01-part-1-time-series-basics.pdf) | [Time Series Basics: Seasonality, ACF, PACF, Stationarity, Explained Visually](https://youtu.be/W0-jVcG94ws) |
| 1 | 2 | [Forecasting strategies](01-time-series-data-and-models/slides/module-01-part-2-forecasting-strategies.pdf) | [Forecasting Strategies: One-Step, Multi-Step, Multi-Output, Explained Visually](https://youtu.be/VVd1EK2X7Kc) |
| 1 | 3 | [ARIMA vs ML vs DL](01-time-series-data-and-models/slides/module-01-part-3-arima-vs-ml-vs-dl.pdf) | [ARIMA vs Machine Learning vs Deep Learning for Time Series, Explained Visually](https://youtu.be/C_mw76NR15I) |
| 1 | 4 | [The random walk](01-time-series-data-and-models/slides/module-01-part-4-random-walk.pdf) | [Can a Model Predict Stock Prices? The Random Walk, Explained Visually](https://youtu.be/tA652W1Y84o) |
| 7 | 1 | [Dense network vs RNN](07-deep-sequence-models/slides/module-07-part-1-dense-vs-rnn.pdf) | [Dense Network vs RNN for Time Series, Explained Visually](https://youtu.be/_yhw1uck6vc) |
| 7 | 2 | [The RNN](07-deep-sequence-models/slides/module-07-part-2-rnn.pdf) | [RNN Explained Visually: Backpropagation Through Time and the Vanishing Gradient](https://youtu.be/TK9to_EfO3s) |
| 7 | 3 | [The LSTM](07-deep-sequence-models/slides/module-07-part-3-lstm.pdf) | [LSTM Explained Visually: Gates, Cell State and the Vanishing Gradient](https://youtu.be/OackVDsytG4) |
| 7 | 4 | [RNN and LSTM in Python](07-deep-sequence-models/slides/module-07-part-4-rnn-lstm-python.pdf) | [RNN and LSTM in Python: Forecasting a Time Series with Keras, Step by Step](https://youtu.be/X6PwdT5-V_Q) |
| 7 | 5 | [RNN, LSTM and GRU on weather data](07-deep-sequence-models/slides/module-07-part-5-rnn-lstm-gru-weather.pdf) | [RNN vs LSTM vs GRU in Python: 7 Models on Real Weather Data in Keras](https://youtu.be/0fZhslU5JZQ) |

## Every notebook follows the same six steps

1. **The data**, split by time: train, validation, test.
2. **Prepare** it, using the training part only.
3. **Windows**: cut the series into samples with a few lines of NumPy.
4. **A baseline** that needs no training.
5. **Build and train** a model, with early stopping.
6. **Score** it in real units, over several runs, and at three horizons where the data allows: **one step ahead**,
   **multi-step** (a model fed its own forecasts) and **multi-output** (the whole horizon at once). Windows are cut with
   **Tx** values in and **Ty** values out.

The models change from notebook to notebook. The steps do not. (The Module 1 notebook stops earlier on purpose: it is about the
horizons and the benchmarks, with one small linear model.)

## Running the notebooks

Setup changes every year, so it is not written into the notebooks. It lives next to them instead. **One environment
runs every notebook here** (Python 3.13; the packages are listed in `pyproject.toml`, their exact versions in `uv.lock`
and `requirements.txt`):

| Route | Guide |
|---|---|
| **uv** (the main one): install uv, get this folder, `uv sync` | [`02-toolbox-and-python-setup/INSTALL-uv.md`](02-toolbox-and-python-setup/INSTALL-uv.md) |
| **conda**: three lines, the same versions | [`02-toolbox-and-python-setup/INSTALL-conda.md`](02-toolbox-and-python-setup/INSTALL-conda.md) |
| **Keras** on your own computer, for `07-deep-sequence-models/` (on the PyTorch backend) | [`02-toolbox-and-python-setup/INSTALL-keras.md`](02-toolbox-and-python-setup/INSTALL-keras.md) |
| **Nixtla** in a project of your own | [`nixtla/INSTALL.md`](nixtla/INSTALL.md): uv first, then conda step by step for Mac and Windows (NVIDIA GPU too) |

A smaller install also works for some folders: `01-time-series-data-and-models/`, `05-machine-learning-forecasting/`
and `06-deep-neural-networks/` need only `numpy`, `pandas`, `matplotlib` and `scikit-learn`.

No install at all: open a notebook on GitHub and click its **Open in Colab** badge. In short, a Module 7 notebook needs Python with `keras` and one of its backends (TensorFlow, PyTorch or JAX),
`numpy`, `pandas` and `matplotlib`. Its second notebook is much faster with a GPU. The Nixtla notebook needs `statsforecast`, `mlforecast`, `neuralforecast`, `utilsforecast`, `scikit-learn` and PyTorch instead; on Colab, its install cell runs only there (restart the session after it). The folder's [README](nixtla/README.md) explains the three horizons, the Nixtla docs behind each, and the results.

Every Module 7 notebook prints its Keras version and backend in the first cell (the Nixtla notebook prints its four package versions, the Module 5 and 6 notebooks their scikit-learn version). Compare it with this table:

| Last run | Python | Keras | Backend | Notes |
|---|---|---|---|---|
| 2026-11-20 | 3.12 | 3.15.1 | TensorFlow 2.21 | `07`, notebooks 01 and 02; Linux (WSL), NVIDIA RTX 4070. Notebook 01 takes about 20 minutes on a CPU; notebook 02 about 4 hours on the GPU (10 runs per fast model, and its two slow models) |
| 2026-11-30 | 3.12 | (not used) | PyTorch 2.15, CPU | `nixtla/01`: statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast 3.4.0, utilsforecast 0.2.17, scikit-learn 1.9.1; Windows, CPU, about 2 minutes |
| 2026-12-01 | 3.12 | (not used) | PyTorch 2.15, CPU | `nixtla/01`: the same versions; Mac (Apple Silicon), CPU, about 1 minute (the saved outputs are from this run) |
| 2026-12-02 | 3.12 | (not used) | (not used) | `01`, `05` and `06`: scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5; Linux (WSL), CPU, under half a minute each |
| 2026-12-04 | 3.13 | (not used) | (not used) | `02`, notebooks 01 and 02, in the uv environment: statsforecast 2.1.1, utilsforecast 0.2.17, coreforecast 0.0.20, statsmodels 0.15.0, pandas 2.3.3, numpy 2.5.5; Windows, CPU, under a minute each (the saved outputs are from this run) |
| 2026-12-04 | 3.13 | (not used) | PyTorch 2.15, CPU | `nixtla/01` in the uv environment: runs from top to bottom unchanged; Windows, CPU, under 2 minutes (a check run: the saved outputs are still the Mac ones above) |
| 2026-12-04 | 3.13 | 3.16.0 | PyTorch 2.15 (CUDA 13.2) | `07`, notebook 01, in the uv environment with `--extra gpu` and `KERAS_BACKEND=torch`: runs from top to bottom unchanged; Windows, NVIDIA RTX 4070, about 15 minutes. Its numbers were not compared with the TensorFlow run above, whose outputs are the saved ones |
| 2026-12-05 | 3.13 | (not used) | (not used) | `02`, notebooks 01 and 02, in the uv environment on two Macs (Apple M4 and M1 Pro, macOS 27): the same versions, and the videos' numbers come out the same; CPU, under 10 seconds each (a check run: the saved outputs are still the Windows ones above) |

An earlier version of notebook 01 (before the three horizons) also ran unchanged on Keras 2.14 with TensorFlow 2.14
(Python 3.10).

## Working with a coding assistant

These notebooks are meant to be changed. Open one next to an AI coding assistant and ask for what you need:
"forecast 12 months ahead", "use my own data", "rewrite this for PyTorch", "update this for the current version of
Keras". Then check what comes back, every time:

- **the shapes**: samples, time steps, features
- **the split**: by time, never shuffled
- **the baseline**: still there, and beaten
- **the test data**: touched once, at the very end

## For maintainers

The notebooks are built from plain Python files in each folder's `src/`:

```
python tools/build_notebook.py 07-deep-sequence-models/src/01_rnn_lstm_one_series.py
bash tools/run_notebook.sh 07-deep-sequence-models/01_rnn_lstm_one_series.ipynb <python> <kernel>
```

Edit the `src` file, build, run, and commit both, so that the saved outputs always belong to the code.

Every notebook opens with the same header cell (banner, Colab button, the video, links):
`python tools/notebook_header.py <notebook.ipynb> <video link>` adds or replaces it in the notebook and its `src` file
without touching the saved outputs. The banner is `assets/header/banner.html`, rendered to `banner.png` with
`node tools/render_banner.js`.

## Data

- `data/airline_passengers.csv`: monthly international airline passengers, 1949 to 1960 (Box and Jenkins).
- `data/apple_stock.csv`: Apple's daily closing price, adjusted for splits and dividends, 2018-01-02 to 2023-12-29
  (1,509 trading days), downloaded from Yahoo Finance in September 2026 and kept as one fixed file.
- Jena climate, 2009 to 2016 (Max Planck Institute for Biogeochemistry): downloaded by the weather notebook.

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)): use it, change it, share it, with credit. The data sets keep
their own terms (see Data).
