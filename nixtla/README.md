# Nixtla in Python: one step, multi-step and multi-output

**Nixtla documentation:** [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io) · [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast) · [MLForecast](https://nixtlaverse.nixtla.io/mlforecast) · [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast) · [utilsforecast](https://nixtlaverse.nixtla.io/utilsforecast)

One notebook, [`01_nixtla_three_horizons.ipynb`](01_nixtla_three_horizons.ipynb), runs Nixtla's forecasting
libraries on one monthly series (airline passengers, 1949 to 1960) at the three forecast horizons of the series.
Train on 132 months, up to December 1959; forecast the 12 months of 1960; score every model the same way (MAPE and
MAE).

| Package | Family | Models in the notebook |
|---|---|---|
| **StatsForecast** | classical econometrics | seasonal naive, AutoARIMA, AutoETS |
| **MLForecast** | machine learning | linear regression, random forest |
| **NeuralForecast** | deep learning | MLP (a dense network), LSTM |
| **utilsforecast** | the scorer and plots the other three share | |

- **The videos:** [the walkthrough](https://youtu.be/TisaPDvNDG0) (every family at every horizon on the airline
  series), [the installation with uv](https://youtu.be/OGGG62atn_4) and [the cheat sheet, explained](https://youtu.be/mArRpPLPaz8)
  (Module 2, Parts 5, 3 and 6), in the [Advanced Time Series Forecasting playlist](https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8).
- **Try it in your browser:** [One table, every horizon](https://pedramjahangiry.com/Interactive_tools/nixtla/one-table-every-horizon.html),
  the interactive tool on pedramjahangiry.com.
- **Run it:** open the notebook and click its **Open in Colab** badge.

## The cheat sheet: same word, different model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/nixtla-cheat-sheet-navy.jpg">
  <img src="img/nixtla-cheat-sheet-light.jpg" width="720" alt="Cheat sheet: one step ahead, multi-step and multi-output in StatsForecast, MLForecast and NeuralForecast, each drawn as the model it builds, with the word each package's docs use for it">
</picture>

MLForecast and NeuralForecast both call multi-output "direct", but one trains a separate model per step and the
other trains one network with several outputs. And `h` lands in a different row depending on the package. The
cheat sheet uses a 6-month horizon (h = 6) so it does not get mixed up with the 12-month input window (Tx = 12); the
notebook forecasts the full year (h = 12). Sections 1 and 2 below explain every cell, with the Nixtla docs behind it.

---

## 1. The three horizons (Tx in, Ty out)

| Horizon | What it means | Error feedback | In Nixtla |
|---|---|---|---|
| **One step ahead** | each month of 1960 forecast from the **real** months before it | none | `cross_validation(h=1, n_windows=12, step_size=1, refit=False)` |
| **Multi-step (recursive)** | a Ty = 1 model fed its **own forecasts**, 12 times | errors compound | StatsForecast `forecast(h=12)` (or `fit` then `predict(h=12)`), MLForecast `predict(h=12)`, `recurrent=True` (RNN, GRU, LSTM) or a loop (MLP) |
| **Multi-output** | a Ty = 12 model: the whole year at once, from real data only | none | MLForecast `fit(max_horizon=12)`; NeuralForecast `h=12` |

One step ahead is the easiest test: the model always sees the real past. You cannot deploy it for a whole year,
because next month's actual value is not there yet. Multi-step and multi-output are the two honest ways to forecast
a horizon you cannot see.

### What each library supports

| | One step | Multi-step (recursive) | Multi-output |
|---|---|---|---|
| StatsForecast | ✅ `cross_validation` | ✅ the default: `forecast(h)`, or `fit()` then `predict(h)` (same numbers) | ❌ no option (ARIMA and ETS step one model forward) |
| MLForecast | ✅ `cross_validation` | ✅ the default: `fit()` then `predict(h)` | ✅ `fit(max_horizon=h)`: **h separate models** |
| NeuralForecast | ✅ `cross_validation` | ✅ `recurrent=True` (RNN, GRU, LSTM); a loop for the MLP | ✅ `h=h`: **one network, h outputs** |

### Careful: "direct" means two different things

Both libraries call multi-output "direct", but they build it differently:

| Library | "Direct" means | How many models |
|---|---|---|
| MLForecast (`max_horizon=12`) | one model per step: model 1 predicts next month, model 12 predicts a year out | 12 |
| NeuralForecast (`h=12`, `recurrent=False`) | one network with 12 outputs, trained on all 12 together (the MLP has 12 units in its last layer; the LSTM has 1 unit there, used at each of the last 12 time steps) | 1 |

Both are multi-output (Ty = 12): neither feeds a forecast back in.

### How many models get trained

With one series:

| | StatsForecast | MLForecast | NeuralForecast |
|---|---|---|---|
| **One step** | 1 model, fit once | 1 model, fit once | 1 network (`h=1`), fit once |
| **Multi-step** | 1 model, fit once | 1 model, fit once, its lags rolled forward | 1 network, fit once (`recurrent=True`, or an `h=1` MLP in a loop) |
| **Multi-output** | not available | **h models**, one per step ahead (or 1 tree-based model, outside MLForecast: see below) | **1 network, h outputs** |

- **One step trains once because of `refit=False`.** The model slides through the test set on the real values;
  `refit=True` would retrain it at every window.
- **Multi-step and multi-output differ in what the model learned to output, not in how often it is trained:** Ty = 1
  reused h times with its own forecasts fed back, or Ty = h at once.
- **StatsForecast: `forecast(df=df, h=6)` is `fit(df)` then `predict(h=6)` in one call**, with the same numbers.
  `fit` + `predict` keeps the fitted models (`sf.fitted_`) so you can predict again without refitting; `forecast`
  does not keep them, so it uses less memory on many series.
- **The MLP has no `recurrent` switch, so multi-step is a loop:** an `h=1` MLP is fit once, predicts one month, that
  forecast is appended to the history, and it predicts again (`multi_step_forecast` in `df_neuralforecast.py`).
  `MLP(h=6)` is a different thing: multi-output, one network with 6 outputs.
- **One tree-based model for all h steps is possible, just not in MLForecast:** a decision tree (and so a random
  forest or boosted trees) can take a target with h columns, choose each split by the error summed over all h, and
  store h values in each leaf, so the h steps share one set of trees. MLForecast always passes each model a single
  target column, so `max_horizon` trains h models. Build the lag features yourself and fit the h-column y directly:
  scikit-learn's `DecisionTreeRegressor`, `RandomForestRegressor` and `ExtraTreesRegressor` accept it as is, XGBoost
  with `multi_strategy="multi_output_tree"`, CatBoost with `loss_function="MultiRMSE"`; LightGBM does not. (No
  MLForecast issue or roadmap item asks for it, checked 2026-12-09, mlforecast 1.1.0.)
- **MLForecast's h models are per algorithm:** `max_horizon=6` with LinearRegression and XGBoost trains 12 models.
- **Many series** (several `unique_id`s): StatsForecast fits one model per series; MLForecast and NeuralForecast
  train one global model across all of them (h of them for MLForecast multi-output).

---

## 2. Where this is in the Nixtla docs

**One step ahead: `cross_validation` with `h=1`.** The docs call it temporal cross-validation; `h=1` with
`step_size=1` is what makes it one step ahead.

- StatsForecast: [`StatsForecast.cross_validation`](https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html#statsforecast-cross_validation).
  `refit=False` fits once and then "uses the forward method": the fitted model is moved forward with the real
  values, without re-estimating it. The default is `refit=True`.
- MLForecast: [`MLForecast.cross_validation`](https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-cross_validation).
  With `refit=False` "the models are trained at the beginning and then used to predict each window". The default is `True`.
- NeuralForecast: [`NeuralForecast.cross_validation`](https://nixtlaverse.nixtla.io/neuralforecast/core.html#neuralforecast-cross_validation).
  Same wording; here the default is already `refit=False`. The horizon comes from the model's `h`.

`refit=False` trains every model once, on the data up to December 1959, so every family is compared on the same
footing. `refit=True` re-trains before every forecast on a growing window: still one step ahead, but a different
(and slower) experiment.

**Multi-step (recursive).**

- MLForecast: [One model per step](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/one_model_per_horizon.html)
  says recursive is the default: one model predicts the next value, its prediction becomes the new target, the
  features are recomputed, and it predicts again. So `fit()` then
  [`predict(h)`](https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-predict) is recursive.
- NeuralForecast: [LSTM](https://nixtlaverse.nixtla.io/neuralforecast/models.lstm.html), `recurrent`: "whether to
  produce forecasts recursively (True) or direct (False)". The default is `False`. RNN and GRU have the same switch.
  With `recurrent=True` the model trains on one step ahead (`h_train=1`, the default) and feeds each forecast back
  in. The [MLP](https://nixtlaverse.nixtla.io/neuralforecast/models.mlp.html) has no such switch, so the notebook
  runs its recursion as a loop.
- StatsForecast: [`forecast(h)`](https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html#statsforecast-forecast)
  does not say "recursive"; it is recursive because of the models. ARIMA puts its own forecasts in place of the
  future values it does not know, and ETS steps its level, trend and season forward one period at a time. See
  Hyndman and Athanasopoulos, [ARIMA forecasting](https://otexts.com/fpp3/arima-forecasting.html) and
  [ETS forecasting](https://otexts.com/fpp3/ets-forecasting.html).

**Multi-output.**

- MLForecast: the same [One model per step](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/one_model_per_horizon.html)
  page, and [`MLForecast.fit`](https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-fit): `max_horizon`,
  "Train this many models, where each model will predict a specific horizon."
- NeuralForecast: `recurrent=False` (the default) on RNN, LSTM and GRU; the MLP only works this way. The
  [introduction](https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/introduction.html) runs the same
  airline series with `h=12` and predicts the whole of 1960 in one call.

---

## 3. The results

Error on 1960 (MAPE, percent), as on the video's board. The networks are the middle of 10 runs (range in
brackets); everything else gives the same number on every run.

| Model | One step | Multi-step | Multi-output |
|---|---|---|---|
| Seasonal naive (the benchmark) | 10.0 | 10.0 | - |
| AutoARIMA | 3.5 | 4.2 | not available |
| AutoETS | 4.4 | 7.2 | not available |
| Linear regression, lags 1 to 12 | 3.4 | 3.7 | **2.6** |
| Random forest | 3.6 | 5.3 | 6.0 |
| MLP | 2.8 (2.4 to 3.7) | 4.5 (2.9 to 6.3), a loop | 4.9 (4.4 to 6.9) |
| LSTM | 3.8 (3.2 to 5.1) | 13.4 (13.2 to 13.7), `recurrent=True` | 3.7 (2.9 to 4.9) |
| LSTM, detrended + deseasonalized | 3.9 (3.3 to 4.6) | 4.2 (3.1 to 5.7) | 3.8 (3.5 to 5.8) |

The notebook trains each network once (seed 0), so its network numbers can differ a little from the middle of 10
runs; the classical and machine-learning numbers are the same. The best forecast of the whole year is the plain
linear regression, multi-output: 2.6 percent off. The ranking changes with the horizon.

## 4. A lesson: the flat LSTM

On a short series with a strong trend and season, the recursive LSTM learned almost nothing and forecast a flat
line (13.4 percent). Its memory (`input_size`, Tx = 12 months) was too short for the season; more data would allow
a longer memory, but there is no more data. The fix: detrend and deseasonalize first, `y.diff(1).diff(12)`, train on
that, then add the trend and season back, `y_t = d_t + y_{t-1} + y_{t-12} - y_{t-13}`. The season comes back from
the add-back, and the forecast is no longer flat (4.2 percent). MLForecast does the same thing for you with
`target_transforms=[Differences([1, 12])]`.

**Check the scaler when you difference.** NeuralForecast's `scaler_type` rescales every input window on its own. On
these differenced passenger counts the robust scaler wrecked the recursive LSTM, so the notebook turns it off
(`scaler_type="identity"`). On much smaller numbers, such as log differences, it can be the other way round: with no
scaler the network barely learns. It depends on the scale of what you feed in, so try both.

An honest note: on the differenced series the networks only just beat "no change" (4.8 percent for the year), and
the linear regression still wins.

## 5. Running it

Setup changes every year, so the notebook does not explain it: the step by step for Mac and Windows is in
[`INSTALL.md`](INSTALL.md), and the installation video for the current year is in the playlist above. In short, it needs Python with `statsforecast`, `mlforecast`, `neuralforecast`,
`utilsforecast` and `scikit-learn` (NeuralForecast brings PyTorch). On Google Colab, the notebook's install cell runs
only there; restart the session after it (**Runtime → Restart session**). The first code cell prints the four
package versions: compare them with the pinned versions in `uv.lock` (see [Running the notebooks](../README.md#running-the-notebooks)).

The notebook is built from [`src/01_nixtla_three_horizons.py`](src/01_nixtla_three_horizons.py); the main README
says how.
