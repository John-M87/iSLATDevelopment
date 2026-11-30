# Installation

From the cloned repository folder, use one of:

- **conda** (recommended): `conda env create -f environment-tk9.yml`, then `conda activate islat`.
  This uses Tk 9 from Anaconda's `defaults` channel; for a conda-forge-only setup (Tk 8.6) use
  `environment.yml` instead.
- **pip**: `pip install -e .`
- **uv**: `uv sync`

Then launch the GUI with `islat` (or `uv run islat`, or `python iSLAT-launch.py`).

For the example notebooks, also install the `notebooks` extra: `pip install -e ".[notebooks]"`.
