# Module 2: The Toolbox and Python Setup

Which Python libraries this course uses and why, how to set them up on your own computer or run everything on Google
Colab, and the first two notebooks in Nixtla: the basics of Module 1 in code, and the benchmark workflow every later
module reuses.

| Part | Video | Slides | Notebook or guide |
|---|---|---|---|
| 1 | [Python Libraries for Time Series Forecasting: Nixtla & Keras, Explained Visually](https://youtu.be/2-WtfeNgTV0) | [PDF](slides/module-02-part-1-toolbox.pdf) |  |
| 2 | [Python Setup for Forecasting: uv, conda, VS Code and Jupyter (2027 Setup)](https://youtu.be/sC9De8IzuVU) | [PDF](slides/module-02-part-2-python-setup.pdf) | [`INSTALL-uv.md`](INSTALL-uv.md), [`INSTALL-conda.md`](INSTALL-conda.md) |
| 3 | [Install Nixtla with uv: StatsForecast, MLForecast, NeuralForecast (2027 Setup)](https://youtu.be/OGGG62atn_4) | [PDF](slides/module-02-part-3-install-nixtla.pdf) | [`nixtla/INSTALL.md`](../nixtla/INSTALL.md) |
| 4 | [Keras on Google Colab: GPU Runtime and Backend (2027 Setup)](https://youtu.be/WrWQkIySxSg) | [PDF](slides/module-02-part-4-keras-on-colab.pdf) | [`INSTALL-keras.md`](INSTALL-keras.md) |
| 5 | [Nixtla in Python: StatsForecast, MLForecast, NeuralForecast at Three Horizons](https://youtu.be/TisaPDvNDG0) | [PDF](slides/module-02-part-5-nixtla-walkthrough.pdf) | [`01_nixtla_three_horizons.ipynb`](../nixtla/01_nixtla_three_horizons.ipynb) ([README](../nixtla/README.md)) |
| 6 | [StatsForecast vs MLForecast vs NeuralForecast: Horizons Explained Visually](https://youtu.be/mArRpPLPaz8) | [PDF](slides/module-02-part-6-nixtla-cheat-sheet.pdf) | [the cheat sheet](../nixtla/README.md#the-cheat-sheet-same-word-different-model) |
| 7 | [Time Series Analysis in Python: ACF, PACF, ADF Test, Box-Cox, Explained Visually](https://youtu.be/wc0hSW5wao4) | [PDF](slides/module-02-part-7-time-series-basics-python.pdf) | [`01_time_series_basics_nixtla.ipynb`](01_time_series_basics_nixtla.ipynb) |
| 8 | [Naive Forecast and Time Series Cross-Validation in Python, Explained Visually](https://youtu.be/w9d9c7GiCCw) | [PDF](slides/module-02-part-8-benchmarks.pdf) | [`02_benchmarks_and_scoring.ipynb`](02_benchmarks_and_scoring.ipynb) |
| Short | [Python setup for forecasting in 2027: one command](https://youtube.com/shorts/rveuZ5fMQe0) | | |

**The slides** have one page per picture, in the order the video draws it, and every page links to its moment in the
video. The videos are in the [Advanced Time Series Forecasting playlist](https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8).
**Each notebook** opens in Google Colab from the button at its top.

## The toolbox, in one table

| Family | Package | Used in |
|---|---|---|
| Classical models (benchmarks, exponential smoothing, ARIMA) | **StatsForecast** (Nixtla) | from Module 2 on |
| Machine learning on lags | **MLForecast** (Nixtla), with scikit-learn and LightGBM | the machine learning module |
| Deep learning | **NeuralForecast** (Nixtla) and **Keras 3**, side by side | the deep learning modules |
| Plots, scoring, gap filling | **utilsforecast** (Nixtla) | everywhere |
| ACF, PACF, the ADF test | **statsmodels** (Nixtla has none of the three) | this module |
| Prophet and NeuralProphet | their own packages, installed with their module | the Prophet module |

One table shape runs through all of it: `unique_id`, `ds`, `y`, plus a frequency.

## Setting up

| Route | Guide |
|---|---|
| **uv** (the main one): install uv, get this folder, `uv sync` | [`INSTALL-uv.md`](INSTALL-uv.md) |
| **conda**: three lines, the same exact versions | [`INSTALL-conda.md`](INSTALL-conda.md) |
| **Keras** on your own computer (on the PyTorch backend) | [`INSTALL-keras.md`](INSTALL-keras.md) |
| **Nixtla** in a project of your own | [`nixtla/INSTALL.md`](../nixtla/INSTALL.md) |
| **Nothing to install** | the **Open in Colab** badge at the top of every notebook |

The environment is described by three files at the top of this repository: `pyproject.toml` (the short list of
packages), `uv.lock` (the exact versions, for uv) and `requirements.txt` (the same versions, for pip and conda).

## The two notebooks

**[`01_time_series_basics_nixtla.ipynb`](01_time_series_basics_nixtla.ipynb)**: the ideas of Module 1, part 1, in
code. The long table, frequency and gaps (`fill_gaps`), log and Box-Cox, ACF and PACF, the ADF test and
differencing, and a decomposition with `MSTL`. On monthly airline passengers and Apple's daily price.

**[`02_benchmarks_and_scoring.ipynb`](02_benchmarks_and_scoring.ipynb)**: the four benchmarks (mean, naive, drift,
seasonal naive) in one list, a multi-step forecast with `forecast`, one step ahead and five test years with
`cross_validation`, and the score with `evaluate`, in real units and in percent. For 1960, seasonal naive is 10.0
percent off over the whole year; naive is 9.5 percent off one step ahead. Then the same workflow on Apple, and one
guest model (AutoETS) joining the list.

Both run in well under a minute, with no GPU.

## Data

- `data/airline_passengers.csv`: monthly international airline passengers, 1949 to 1960 (Box and Jenkins).
- `data/apple_stock.csv`: Apple's daily closing price, adjusted for splits and dividends, for the 1,509 trading
  days from 2018-01-02 to 2023-12-29. Downloaded from Yahoo Finance (with the `yfinance` package) in September 2026
  and kept as one fixed file, so the notebooks give the same numbers on every run. Adjusted prices are revised when a
  new dividend is paid, so a fresh download will differ slightly.

## Try it

Interactive tools for these topics, in the browser, nothing to install:

- [One table, every horizon](https://pedramjahangiry.com/Interactive_tools/nixtla/one-table-every-horizon.html) (Nixtla)
- [Beat the Benchmark](https://pedramjahangiry.com/Interactive_tools/m1_basics/forecast-benchmarks.html)
- [ACF and PACF, Bar by Bar](https://pedramjahangiry.com/Interactive_tools/m1_basics/acf-pacf-visualization.html)
- [Stationary or Not?](https://pedramjahangiry.com/Interactive_tools/stationarity-visualizer.html)
- [Take a Series Apart: Decomposition](https://pedramjahangiry.com/Interactive_tools/m1_basics/time-series-decomposition.html)

All modules, with videos, slides, notebooks and tools on one page:
[pedramjahangiry.com/courses/advanced-time-series-forecasting.html](https://pedramjahangiry.com/courses/advanced-time-series-forecasting.html)
