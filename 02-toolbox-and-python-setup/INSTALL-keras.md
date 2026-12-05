# Keras on your own computer (the 2027 setup)

The Keras notebooks of this course (Module 7 so far) run on **Google Colab** with nothing to install: click the
**Open in Colab** badge at the top of a notebook, then **Runtime → Change runtime type → T4 GPU**. That is the video
[Keras on Google Colab: GPU Runtime and Backend (2027 Setup)](https://youtu.be/WrWQkIySxSg), in the
[Advanced Time Series Forecasting playlist](https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8).

This page is for running them on your own computer instead.

**Tested on 2026-12-04** on Windows 11 with an NVIDIA RTX 4070: Keras 3.16.0 on PyTorch 2.15.0 (`+cu132`), Python
3.13. On a Mac (Apple M4 and M1 Pro, 2026-12-05) Keras 3.16.0 imports on PyTorch and trains a small network; the
Module 7 notebooks themselves were not run there. If a step no longer works on your machine, give this file to an AI
coding assistant together with your operating system.

## What a backend is

Keras 3 is the part you write: layers, models, `fit`. The heavy math underneath is done by a **backend**, and Keras 3
can use three of them: TensorFlow, PyTorch or JAX. The notebooks only use `import keras`, so the same code runs on
any of the three. Their first cell prints which one is in use, for example `keras 3.16.0 on torch`.

## Why PyTorch here

- The course environment ([INSTALL-uv.md](INSTALL-uv.md) or [INSTALL-conda.md](INSTALL-conda.md)) already has
  PyTorch, because NeuralForecast needs it. So Keras gets a backend with no extra install.
- **On Windows, TensorFlow no longer uses an NVIDIA card directly.** TensorFlow 2.10 was the last release with GPU
  support on native Windows; since then it needs Linux, or WSL2 on Windows. PyTorch uses the card on Windows as it is.

So on your own computer, and on a Windows machine with an NVIDIA card in particular, this course runs Keras on PyTorch.

## Step 1: the environment

Follow [INSTALL-uv.md](INSTALL-uv.md) (or [INSTALL-conda.md](INSTALL-conda.md)). With an NVIDIA card, also do its
"NVIDIA graphics card" section.

## Step 2: tell Keras to use PyTorch

Keras 3 looks for TensorFlow unless told otherwise, and this environment has no TensorFlow. Without the setting,
`import keras` stops with `No module named 'tensorflow'`. The setting is one variable, `KERAS_BACKEND`, and it must
be set **before** Keras is imported. Pick one of three ways.

**In the notebook** (nothing to change on your computer): add a cell at the very top and run it first.

```python
import os
os.environ["KERAS_BACKEND"] = "torch"
```

**For one terminal session**, before you start Jupyter or VS Code from it:

```powershell
$env:KERAS_BACKEND = "torch"      # Windows PowerShell
```

```bash
export KERAS_BACKEND=torch        # Mac or Linux
```

**For good**, in Keras's own settings file. Keras reads `keras.json` in the `.keras` folder of your home folder
(`C:\Users\<you>\.keras\keras.json` on Windows, `~/.keras/keras.json` on Mac and Linux). Open it, or create it, and
set the backend:

```json
{
    "backend": "torch"
}
```

If the file already has other lines, keep them and change only `"backend"`. If `KERAS_BACKEND` is also set, the
variable wins.

## Step 3: check it

```bash
uv run python -c "import os; os.environ['KERAS_BACKEND']='torch'; import keras, torch; print('keras', keras.__version__, 'on', keras.backend.backend(), '| GPU:', torch.cuda.is_available())"
```

(With conda: the same line without `uv run`. With an NVIDIA card and uv: `uv run --extra gpu python ...`.)

`keras 3.16.0 on torch` is the answer you want. `GPU: True` means PyTorch sees an NVIDIA card; `False` is normal on a
laptop without one, and the notebooks still run.

Once Keras is imported, the backend is fixed. To change it in a notebook, restart the kernel and run the cells again
from the top.

## What to expect

- `07-deep-sequence-models/01_rnn_lstm_one_series.ipynb` ran from top to bottom on the PyTorch backend, unchanged
  (2026-12-04, RTX 4070, about 15 minutes).
- **Do not expect the video's numbers digit for digit.** The saved outputs and the videos were made on the
  TensorFlow backend. A different backend draws different random numbers, so a network trained on PyTorch lands a
  little differently. I have not compared the two runs number by number.
- Rather stay on TensorFlow with a GPU on Windows? Install WSL2 (Ubuntu) and set TensorFlow up there. That is
  outside this guide; Colab is the easy route.

## When something goes wrong

| What you see | Fix |
|---|---|
| `No module named 'tensorflow'` at `import keras` | The backend is not set: step 2 |
| The first cell says `on tensorflow` or `on jax` | `KERAS_BACKEND` was set after the import, or `keras.json` says something else: fix it, restart the kernel |
| Training is slow on a PC with an NVIDIA card | PyTorch is the CPU build: the "NVIDIA graphics card" section of the install guide |
