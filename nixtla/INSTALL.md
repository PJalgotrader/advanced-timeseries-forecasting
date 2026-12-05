# Installing Nixtla on your own computer

Two routes. **uv** is the one for 2027: three lines, in a project of your own. **conda** is below it, step by step
for Mac and Windows; it is the route the notebook's saved outputs were made with. Setup changes every year, so it
lives here and not in the notebook.

- **Following the course?** You already have Nixtla. The course environment
  ([`02-toolbox-and-python-setup/INSTALL-uv.md`](../02-toolbox-and-python-setup/INSTALL-uv.md): `uv sync` in this
  repository) includes all four packages and runs
  [`01_nixtla_three_horizons.ipynb`](01_nixtla_three_horizons.ipynb) as it is.
- **Rather not install anything?** Open the notebook on GitHub and click **Open in Colab**.

If something here no longer works, ask your coding agent to set it up (give it this file and your operating system).

## uv or conda?

| | uv | conda |
|---|---|---|
| What it installs | Python packages | Python packages, and software that is not Python (R, for example) |
| The environment | inside the project folder (`.venv`) | in one central folder, under a name; many projects can share it |
| Exact versions | written into a lock file (`uv.lock`), every time | only if you export them yourself |
| These four packages, on my machine | 29 s | 66 s (9 s to create the environment, 57 s for pip) |
| Use it when | everything you need is a Python package | you need software that is not Python, or your team already works in Anaconda |

My pick for 2027 is uv: it is faster, and everyone gets the same versions. Everything this course needs is a Python
package. conda still does the job, and its steps are below. The two times are from 2026-12-04 on Windows 11, both with
the files already downloaded.

---

## With uv, in a project of your own

Tested on 2026-12-04 on Windows 11 with uv 0.12.15: Python 3.13.5, statsforecast 2.1.1, mlforecast 1.1.0,
neuralforecast 3.4.0, utilsforecast 0.2.17, PyTorch 2.15.0. Also run on two Macs on 2026-12-05 (Apple M4 and M1 Pro,
macOS 27): the same lines, the same versions of the four packages and PyTorch. The same steps as a video:
**How to Install Nixtla in Python with uv (2027 Setup)**, in the
[Advanced Time Series Forecasting playlist](https://www.youtube.com/playlist?list=PLG1FN7Dkkeu8).

Install uv first (one line; see [INSTALL-uv.md](../02-toolbox-and-python-setup/INSTALL-uv.md), step 1). Then:

```bash
uv init --python 3.13 my-forecasts
cd my-forecasts
uv add statsforecast mlforecast neuralforecast utilsforecast
```

`uv init` creates the project folder (`my-forecasts` is only a name). `uv add` downloads the four packages, with
PyTorch for NeuralForecast, creates the environment in `.venv` (about 1.1 GB) and writes the exact versions into
`uv.lock`. Keep the folder outside OneDrive, iCloud and Google Drive.

Run your code in that environment:

```bash
uv run my_script.py
```

For notebooks, add the kernel package the same way, then pick the `.venv` environment in VS Code's kernel picker
(**Python Environments**):

```bash
uv add --dev ipykernel
```

Check it:

```bash
uv run python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(torch.__version__, torch.cuda.is_available())"
```

### NVIDIA graphics card (Windows or Linux)

On Windows, `uv add` gives you the PyTorch build for the CPU. For the small models of this course that is fine. To
use your own NVIDIA card, tell uv where the other build lives. Open `pyproject.toml` in your project and add these
lines at the end:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cu132" }

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true
```

Then:

```bash
uv add torch
```

uv swaps `torch 2.15.0` for `torch 2.15.0+cu132`, and the check line above now ends in `True`. You do not need the
CUDA Toolkit, only an up-to-date NVIDIA driver (`nvidia-smi` shows it). `cu132` is the CUDA 13.2 build that was
tested; the selector at [pytorch.org](https://pytorch.org/get-started/locally/) names the one for your driver.

The short form, `uv add torch --index https://download.pytorch.org/whl/cu132`, does **not** work: uv then looks for
every package on that index and finds no solution. The `explicit = true` line is what keeps the index for PyTorch only.

### Google Colab

One cell, with the names you need. No restart was needed when this was tested (2026-12-04):

```python
%pip install -q statsforecast utilsforecast
```

---

## With conda

One conda environment, `nixtla`, runs [`01_nixtla_three_horizons.ipynb`](01_nixtla_three_horizons.ipynb) on your
own computer. It takes about five minutes and 2 GB.

Tested on 2026-12-01 with Python 3.12: statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast 3.4.0,
utilsforecast 0.2.17, scikit-learn 1.9.1, PyTorch 2.15. The notebook runs from top to bottom on a Mac (Apple
Silicon, CPU, about 1 minute) and on Windows (CPU, about 2 minutes).

The same steps as a video: [Install Nixtla with uv: StatsForecast, MLForecast, NeuralForecast (2027 Setup)](https://youtu.be/OGGG62atn_4) (Module 2, Part 3; uv first, then conda side by side).

You need [Anaconda or Miniconda](https://www.anaconda.com/download) and a copy of this repository:

```bash
git clone https://github.com/PJalgotrader/advanced-timeseries-forecasting.git
```

Clone it outside OneDrive, iCloud or Google Drive folders.

---

### Mac (Apple Silicon)

Tested on Apple chips only. For a Mac with an Intel chip, PyTorch's last build is version 2.2.2, and these steps
were not tested with it: use Colab there.

Open **Terminal**.

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
pip install statsforecast mlforecast neuralforecast utilsforecast scikit-learn matplotlib ipykernel
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

PyTorch comes with NeuralForecast. On a Mac the normal pip build is the right one: there is no separate PyTorch step.

**The notebook takes care of the Mac by itself.** On a Mac only, its imports cell sets two things, and without them
it stops at the LSTM. Do the same in your own code:

1. **One PyTorch thread:** `torch.set_num_threads(1)`. PyTorch and scikit-learn each bring their own copy of OpenMP
   (the library that runs code on several cores). In one notebook, the LSTM trained after the other models crashes
   the kernel.
2. **The LSTM on the CPU:** `LSTM(..., accelerator="cpu")`. PyTorch cannot run `LSTM(recurrent=True)` on the Apple
   GPU (MPS): it stops with "LSTM with projections is not currently supported with MPS". The networks are small, so
   the CPU is fast enough.

---

### Windows

Open **Anaconda Prompt** from the Start menu.

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
```

**NVIDIA graphics card only: install PyTorch for it first.** Otherwise pip gives you the CPU-only build. You do not
need the CUDA Toolkit, only an up-to-date NVIDIA driver (`nvidia-smi` shows it). No NVIDIA card? Skip this line.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
```

`cu132` is the CUDA 13.2 build we tested; pick the one the selector at
[pytorch.org](https://pytorch.org/get-started/locally/) gives you for your driver. Install PyTorch with pip, not
`conda install pytorch`: PyTorch no longer publishes packages on its conda channel.

Then the rest:

```bash
pip install statsforecast mlforecast neuralforecast utilsforecast scikit-learn matplotlib ipykernel
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

The Mac lines in the notebook do nothing on Windows.

---

### Check it and run the notebook (Mac and Windows)

```bash
python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` at the end means PyTorch sees an NVIDIA GPU; `False` is normal on a Mac or a laptop without one.

Open `nixtla/01_nixtla_three_horizons.ipynb` in VS Code or Jupyter, pick the kernel **Python 3.12 (nixtla)**, and
run it from top to bottom. The first code cell prints the four package versions: compare them with the ones above.

## When something goes wrong (conda route)

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | The notebook is not using the environment: pick the **Python 3.12 (nixtla)** kernel |
| The kernel dies at the LSTM, or `LSTM with projections is not currently supported with MPS` (Mac) | You skipped the imports cell or have an old copy of the notebook: `git pull`, restart the kernel, run from the top |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card (Windows) | `pip uninstall torch -y`, then the PyTorch line above |
