# Python setup with conda (the 2027 setup)

The same environment as [INSTALL-uv.md](INSTALL-uv.md), made with conda instead of uv. Three lines. The video
[Python Setup for Forecasting: uv, conda, VS Code and Jupyter (2027 Setup)](https://youtu.be/sC9De8IzuVU) shows both routes. Both routes
install the same exact versions: `requirements.txt` is written from the same lock file uv reads.

**Tested on 2026-12-04** on Windows 11 with conda 23.11: Python 3.13, statsforecast 2.1.1, mlforecast 1.1.0,
neuralforecast 3.4.0, utilsforecast 0.2.17, scikit-learn 1.9.1, lightgbm 4.7.0, statsmodels 0.15.0, PyTorch 2.15.0,
Keras 3.16.0. **Also run on a Mac on 2026-12-05** (Apple M1 Pro, macOS 27, Anaconda): the three lines took 76
seconds and the packages import. The Mac notes at the end of [INSTALL-uv.md](INSTALL-uv.md) (`libomp` for LightGBM,
Intel chips) hold for this route too. If a step no longer works on your machine, give this file to an AI coding
assistant together with your operating system.

You need [Anaconda or Miniconda](https://www.anaconda.com/download) and a copy of this repository (the green
**Code** button on GitHub → **Download ZIP**, or `git clone`). Keep the folder outside OneDrive, iCloud and Google
Drive.

## The three lines

Open **Anaconda Prompt** (Windows) or **Terminal** (Mac), go into the course folder, then:

```bash
conda create -n atsf python=3.13 -y
conda activate atsf
pip install -r requirements.txt
```

The last line takes a few minutes (about three and a half here). `atsf` is only a name; pick your own if you like.

Check it:

```bash
python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(statsforecast.__version__, torch.__version__, torch.cuda.is_available())"
```

## Running a notebook

**Jupyter.** With the environment active, in the course folder:

```bash
jupyter lab
```

**VS Code.** Install the **Python** and **Jupyter** extensions, open the course folder, open a notebook, click the
kernel picker at the top right, choose **Python Environments**, then `atsf`.

**The Keras notebooks** (Module 7) need one more setting, because this environment runs Keras on PyTorch: see
[INSTALL-keras.md](INSTALL-keras.md).

## NVIDIA graphics card (Windows or Linux)

Everything in this course runs without one. On Windows, `requirements.txt` installs the CPU build of PyTorch. To use
your own NVIDIA card, replace that one package after the three lines above:

```bash
pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

`cu132` is the CUDA 13.2 build that was tested. You do not need the CUDA Toolkit, only an up-to-date NVIDIA driver
(`nvidia-smi` shows it). Install PyTorch with pip, not `conda install pytorch`: PyTorch no longer publishes packages
on its conda channel.

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Unlike the uv route, this stays as it is: nothing puts the CPU build back.

## When something goes wrong

| What you see | Fix |
|---|---|
| `ModuleNotFoundError` in a notebook | The notebook is not using the environment: pick the `atsf` kernel, or run `conda activate atsf` before `jupyter lab` |
| `No module named 'tensorflow'` at `import keras` | Set the Keras backend to PyTorch: [INSTALL-keras.md](INSTALL-keras.md) |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card | Run the PyTorch line above |
| pip cannot find a version of a package | The environment is not Python 3.13: make it again with `python=3.13` |

Starting over: `conda deactivate`, then `conda env remove -n atsf`, then the three lines again.
