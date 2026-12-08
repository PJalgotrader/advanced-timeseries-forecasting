# Python setup with uv (the 2027 setup)

One environment runs every notebook in this repository. It takes three steps: install uv, get this folder, run one
command. Setup changes every year, so it lives here and not in the notebooks.

The same steps as a video: [Python Setup for Forecasting: uv, conda, VS Code and Jupyter (2027 Setup)](https://youtu.be/sC9De8IzuVU), in the
[Advanced Time Series Forecasting playlist](https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8).
Prefer conda? Use [INSTALL-conda.md](INSTALL-conda.md). Nothing to install at all? Every notebook has an
**Open in Colab** badge at its top.

**Tested on 2026-12-04** on Windows 11 with uv 0.12.15: Python 3.13.5, statsforecast 2.1.1, mlforecast 1.1.0,
neuralforecast 3.4.0, utilsforecast 0.2.17, scikit-learn 1.9.1, lightgbm 4.7.0, statsmodels 0.15.0, PyTorch 2.15.0,
Keras 3.16.0, pandas 2.3.3, numpy 2.5.5. **Also run on two Macs on 2026-12-05** (Apple M4 and M1 Pro, macOS 27,
uv 0.13.13 and 0.12.15): the same three steps, the same versions, and both Module 2 notebooks print the videos'
numbers. A Mac needs an Apple chip (M1 or newer) and macOS 14 or newer: that is what PyTorch 2.15 is built for. If
a step no longer works on your machine, give this file to an AI coding assistant together with your operating
system, and let it adapt the steps.

## Why uv

Setting up Python used to be three jobs: install Python, create an environment, install the packages.
[uv](https://docs.astral.sh/uv/) is one small program that does all three. It works from two files in this folder:

- `pyproject.toml`, the short list: the packages the notebooks need.
- `uv.lock`, the long one: the exact version of every package. You get the versions that were tested, not whatever
  is newest that day.

uv also brings Python 3.13: if the machine has none, it downloads its own. The Python (or Anaconda) you may already
have is not changed.

## Step 1: install uv

**Windows.** Open PowerShell and paste:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

or, with winget: `winget install --id=astral-sh.uv -e`

**Mac or Linux.** Open Terminal and paste:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

or, with Homebrew: `brew install uv`

Then open a **new** terminal and check:

```bash
uv --version
```

If it answers with a version number, uv is installed.

## Step 2: get this folder

On the [repository's page](https://github.com/PJalgotrader/advanced-timeseries-forecasting), click the green
**Code** button and choose **Download ZIP**, then unzip it. Or, with git:

```bash
git clone https://github.com/PJalgotrader/advanced-timeseries-forecasting.git
```

**Do not keep the folder inside OneDrive, iCloud or Google Drive.** A syncing folder and a Python environment do not
get along.

## Step 3: one command

```bash
cd advanced-timeseries-forecasting
uv sync
```

uv gets Python 3.13, creates the environment in a folder called `.venv`, and installs the packages into it
(166 of them on Windows, 167 on a Mac). The first time takes a few minutes, because it downloads about 1.3 GB; after
that it is seconds. The environment is about 1.3 GB on disk (1.4 GB on a Mac).

What is inside: Nixtla's packages (StatsForecast, MLForecast, NeuralForecast, utilsforecast), scikit-learn, LightGBM,
statsmodels, PyTorch, Keras 3, matplotlib and JupyterLab.

Check it:

```bash
uv run python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(statsforecast.__version__, torch.__version__, torch.cuda.is_available())"
```

## Running a notebook

**Jupyter.** In the folder:

```bash
uv run jupyter lab
```

JupyterLab opens in your browser, inside the environment.

**VS Code.** Install the **Python** and **Jupyter** extensions. Open the course folder (File → Open Folder), open a
notebook, and click the kernel picker at the top right. Choose **Python Environments**, then the one in `.venv`.

**The Keras notebooks** (Module 7) need one more setting on your own computer, because this environment runs Keras
on PyTorch: see [INSTALL-keras.md](INSTALL-keras.md).

## NVIDIA graphics card (Windows or Linux)

Everything in this course runs without one. If you have your own NVIDIA card and want PyTorch to use it:

```bash
uv sync --extra gpu
```

It swaps one package: PyTorch for the build made for the card (`torch 2.15.0+cu132`, CUDA 13.2). You do not need the
CUDA Toolkit, only an up-to-date NVIDIA driver (`nvidia-smi` shows it). The environment grows to about 3.8 GB.

```bash
uv run --extra gpu python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Keep the flag on every later uv command.** uv makes the environment match what you ask for each time it runs, so
a plain `uv sync` or `uv run` puts the CPU build of PyTorch back. On a machine with an NVIDIA card, type
`uv sync --extra gpu` and `uv run --extra gpu jupyter lab`. VS Code is not affected: its kernel uses `.venv` as it is.

On a Mac, skip this section. The normal build is the right one there.

## When something goes wrong

| What you see | Fix |
|---|---|
| `uv` is not recognized | Open a new terminal after installing uv |
| `ModuleNotFoundError` in a notebook | The notebook is not using the environment: pick the `.venv` kernel (VS Code), or start Jupyter with `uv run jupyter lab` |
| `No module named 'tensorflow'` at `import keras` | Set the Keras backend to PyTorch: [INSTALL-keras.md](INSTALL-keras.md) |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card | A plain `uv sync` or `uv run` put the CPU build back: run `uv sync --extra gpu` again |
| A "Failed to hardlink files" warning | Harmless. uv's download cache and this folder are on different drives |
| On a Mac, `import lightgbm` stops with a message about `libomp` | LightGBM's Mac build looks for the OpenMP library in Homebrew's folder: `brew install libomp`. (Both test Macs already had it, so I have not seen this error myself) |
| On a Mac with an Intel chip, `uv sync` stops at `torch` | PyTorch has had no Intel Mac build since version 2.2.2. Use the **Open in Colab** badge at the top of each notebook. (No Intel Mac was tested) |
| Strange errors about locked or missing files | The folder is inside OneDrive, iCloud or Google Drive: move it out, delete `.venv`, run `uv sync` again |

Starting over is always safe: delete the `.venv` folder and run `uv sync`.
