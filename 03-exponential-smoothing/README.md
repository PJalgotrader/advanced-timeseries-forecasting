# Module 3: Exponential Smoothing and ETS Models

From a moving average to a forecasting method, and from a method to a model. Simple exponential smoothing, Holt's
trend, the damped trend and Holt-Winters' season; then ETS models, which add an assumption about the errors and with
it prediction intervals, a likelihood, and a way to choose between models (AICc). All in StatsForecast (Nixtla).

| Part | Video | Slides | Notebook |
|---|---|---|---|
| 1 | [Exponential Smoothing and SES, Explained Visually](https://youtu.be/z42VZprsP8A) | [PDF](slides/module-03-part-1-exponential-smoothing-ses.pdf) | |
| 2 | [Holt, Damped Trend and Holt-Winters, Explained Visually](https://youtu.be/xmf6tsXvQWI) | [PDF](slides/module-03-part-2-holt-winters.pdf) | |
| 3 | [ETS Models and Prediction Intervals, Explained Visually](https://youtu.be/oTK4FceQEqY) | [PDF](slides/module-03-part-3-ets-models.pdf) | |
| 4 | [Maximum Likelihood Estimation and AIC, Explained Visually](https://youtu.be/rWPVVo8tAE0) | [PDF](slides/module-03-part-4-mle-aic.pdf) | |
| 5 | [Exponential Smoothing in Python with StatsForecast: SES, Holt, Holt-Winters](https://youtu.be/TsqjqQHRkeg) | [PDF](slides/module-03-part-5-python-methods.pdf) | [`01_exponential_smoothing_methods.ipynb`](01_exponential_smoothing_methods.ipynb) |
| 6 | [ETS and AutoETS in Python with StatsForecast: AICc, Prediction Intervals](https://youtu.be/LBuIubA_FHk) | [PDF](slides/module-03-part-6-python-ets.pdf) | [`02_ets_and_autoets.ipynb`](02_ets_and_autoets.ipynb) |
| Short | [AutoETS picked "no trend". Was it wrong?](https://youtube.com/shorts/HKH_3DyF4ow) | | |

**The slides** have one page per picture, in the order the video draws it, and every page links to its moment in the
video. The videos are in the
[Advanced Time Series Forecasting playlist](https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8). **Each notebook**
opens in Google Colab from the button at its top; to run it on your own computer, see Module 2, parts 2 and 3, or
[Running the notebooks](../README.md#running-the-notebooks).

## The two notebooks

**[`01_exponential_smoothing_methods.ipynb`](01_exponential_smoothing_methods.ipynb)**: simple exponential smoothing
as a four-line loop, then the same number from `SimpleExponentialSmoothing`; the optimized SES, Holt and Holt-Winters
(additive and multiplicative), each scored against the Module 2 benchmarks: multi-step for 1960, one step ahead, and
five test years with `cross_validation`. On the airline series the optimized SES turns into the naive forecast and
Holt into the drift forecast; Holt-Winters is about 4 percent off on 1960, against 10.0 for seasonal naive.

**[`02_ets_and_autoets.ipynb`](02_ets_and_autoets.ipynb)**: ETS models by their three letters
(`AutoETS(model="MAM")`), what a fitted model holds (parameters, sigma squared, AICc), why ETS(A,A,M) is refused
here (with one optional statsmodels cell for comparison), a loop over candidates and what `AutoETS` picks on its own,
prediction intervals and how many test months they hold, a residual check, the automatic pick against the eye on test
data, Apple's daily price, and the last step: fit on all the data and forecast the next two years.

Both run in about a minute, with no GPU.

All modules, with videos, slides, notebooks and tools on one page:
[pedramjahangiry.com/courses/advanced-time-series-forecasting.html](https://pedramjahangiry.com/courses/advanced-time-series-forecasting.html)
