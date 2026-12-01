# Installing Nixtla on Mac and Windows

One conda environment, `nixtla`, runs [`01_nixtla_three_horizons.ipynb`](01_nixtla_three_horizons.ipynb) on your
own computer. It takes about five minutes and 2 GB. Setup changes every year, so it lives here and not in the
notebook.

Tested on 2026-12-01 with Python 3.12: statsforecast 2.1.1, mlforecast 1.1.0, neuralforecast 3.4.0,
utilsforecast 0.2.17, scikit-learn 1.9.1, PyTorch 2.15. The notebook ran from top to bottom on a Mac (Apple
Silicon, CPU, about 1 minute, with the two Mac lines below) and on Windows (CPU, about 2 minutes). If something here
no longer works, ask your coding agent to set it up (give it this file and your operating system).

You need [Anaconda or Miniconda](https://www.anaconda.com/download) and a copy of this repository:

```bash
git clone https://github.com/PJalgotrader/advanced-timeseries-forecasting.git
```

Clone it outside OneDrive, iCloud or Google Drive folders. Rather not install anything? Open the notebook on GitHub,
click **Open in Colab**, run its install cell, then **Runtime → Restart session**.

---

## Mac (Apple Silicon or Intel)

Open **Terminal**.

```bash
conda create -n nixtla python=3.12 -y
conda activate nixtla
pip install statsforecast mlforecast neuralforecast utilsforecast scikit-learn matplotlib ipykernel
python -m ipykernel install --user --name nixtla --display-name "Python 3.12 (nixtla)"
```

PyTorch comes with NeuralForecast. On a Mac the normal pip build is the right one: there is no separate PyTorch step.

**Two lines the notebook needs on a Mac.** Without them it stops at the LSTM.

1. **One PyTorch thread.** PyTorch and scikit-learn each bring their own copy of OpenMP (the library that runs code
   on several cores). In one notebook, the LSTM trained after the other models crashes the kernel. Add this line at
   the top of the first code cell:

   ```python
   import torch; torch.set_num_threads(1)
   ```

2. **The LSTM on the CPU.** PyTorch cannot run `LSTM(recurrent=True)` on the Apple GPU (MPS): it stops with "LSTM
   with projections is not currently supported with MPS". Add `accelerator="cpu"` to both `LSTM(...)` calls:

   ```python
   LSTM(accelerator="cpu", h=h, input_size=12, ...)
   ```

   The networks are small, so the CPU is fast enough.

---

## Windows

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

The notebook runs on Windows as it is: no extra lines.

---

## Check it and run the notebook (Mac and Windows)

```bash
python -c "import statsforecast, mlforecast, neuralforecast, utilsforecast, torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` at the end means PyTorch sees an NVIDIA GPU; `False` is normal on a Mac or a laptop without one.

Open `nixtla/01_nixtla_three_horizons.ipynb` in VS Code or Jupyter, pick the kernel **Python 3.12 (nixtla)**, and
run it from top to bottom. The first code cell prints the four package versions: compare them with the ones above.

## When something goes wrong

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | The notebook is not using the environment: pick the **Python 3.12 (nixtla)** kernel |
| The kernel dies at the LSTM (Mac) | Add `import torch; torch.set_num_threads(1)` to the first cell, restart the kernel |
| `LSTM with projections is not currently supported with MPS` (Mac) | Add `accelerator="cpu"` to the LSTM |
| `torch.cuda.is_available()` is `False` on a PC with an NVIDIA card (Windows) | `pip uninstall torch -y`, then the PyTorch line above |
