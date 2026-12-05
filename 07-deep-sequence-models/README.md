# Module 7: Deep Sequence Models

RNN, LSTM and GRU for forecasting: why a dense network reads a table while a recurrent network reads a sequence, how
an RNN learns (backpropagation through time) and why its gradient vanishes, how the gates of an LSTM keep a memory
alive, and then both in Python, on one monthly series and on real weather data.

| Part | Video | Slides | Notebook |
|---|---|---|---|
| 1 | [Dense Network vs RNN for Time Series, Explained Visually](https://youtu.be/_yhw1uck6vc) | [PDF](slides/module-07-part-1-dense-vs-rnn.pdf) | |
| 2 | [RNN Explained Visually: Backpropagation Through Time and the Vanishing Gradient](https://youtu.be/TK9to_EfO3s) | [PDF](slides/module-07-part-2-rnn.pdf) | |
| 3 | [LSTM Explained Visually: Gates, Cell State and the Vanishing Gradient](https://youtu.be/OackVDsytG4) | [PDF](slides/module-07-part-3-lstm.pdf) | |
| 4 | [RNN and LSTM in Python: Forecasting a Time Series with Keras, Step by Step](https://youtu.be/X6PwdT5-V_Q) | [PDF](slides/module-07-part-4-rnn-lstm-python.pdf) | [`01_rnn_lstm_one_series.ipynb`](01_rnn_lstm_one_series.ipynb) |
| 5 | [RNN vs LSTM vs GRU in Python: 7 Models on Real Weather Data in Keras](https://youtu.be/0fZhslU5JZQ) | [PDF](slides/module-07-part-5-rnn-lstm-gru-weather.pdf) | [`02_rnn_lstm_weather.ipynb`](02_rnn_lstm_weather.ipynb) |
| Short | [27,000 weights lost to 513. Here is why.](https://youtube.com/shorts/7P5Hx8HmDdw) | | |

**The slides** have one page per picture, in the order the video draws it, and every page links to its moment in the
video; for Parts 4 and 5 that includes the code, as it appears on screen. **Each notebook** opens in Google Colab
from the button at its top; what it needs to run is under "Running the notebooks" in the
[main README](../README.md#running-the-notebooks).

## Try it

Interactive tools made from these videos, in the browser, nothing to install:

- [Table or Sequence? Dense vs RNN](https://pedramjahangiry.com/Interactive_tools/m7_rnn/rnn-vs-dnn-timeseries-visualization.html)
- [Inside the Recurrent Cell](https://pedramjahangiry.com/Interactive_tools/m7_rnn/rnn-cell-step-by-step.html)
- [Vanishing and Exploding Gradients](https://pedramjahangiry.com/Interactive_tools/m7_rnn/vanishing-gradient-lab.html)
- [The LSTM Conveyor Belt](https://pedramjahangiry.com/Interactive_tools/m7_rnn/lstm-conveyor-belt.html)

All modules, with videos, slides, notebooks and tools on one page:
[pedramjahangiry.com/courses/advanced-time-series-forecasting.html](https://pedramjahangiry.com/courses/advanced-time-series-forecasting.html)
