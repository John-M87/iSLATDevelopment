# Installation

## Requirements

iSLAT needs Python 3.11 or later with Tk (included with most Python and conda installations), and:

```
numpy>=2.0
scipy>=1.13
astropy>=6.1
pandas>=2.2.2
matplotlib>=3.10.7
pillow
lmfit
astroquery
```

## Installation and updates

Make sure you have [git](https://github.com/git-guides/install-git) installed, then run these terminal commands from
within the folder where you wish your local copy of iSLAT to be:

```
git clone https://github.com/spexod/iSLAT
cd iSLAT
```

Then install the dependencies with one of:

- **conda** (recommended): `conda env create -f environment-tk9.yml`, then `conda activate islat`.
  This uses Tk 9 from Anaconda's `defaults` channel; for a conda-forge-only setup (Tk 8.6) use
  `environment.yml` instead.
- **pip**: `pip install -e .` (or `pip install -r requirements.txt` to install only the dependencies)
- **uv**: `uv sync`

### Optional extras

Extra features need a few more packages, installed as pip "extras" (combine them with commas, e.g.
`pip install -e ".[notebooks,docs]"`):

| Extra | Installs | For |
|---|---|---|
| `notebooks` | ipython, ipywidgets | Running the example notebooks in `Examples/Notebooks` |
| `macos` | PyObjC (macOS only) | Trackpad pinch-to-zoom on the plots, and sharp plots on Retina screens (with Tk 9) |
| `dev` | pytest, pytest-cov | Running the test suite (`python -m pytest tests`) |
| `docs` | Sphinx and its extensions | Building this documentation (see `docs/README.md`) |

With uv, use `uv sync --extra <name>` (or `uv sync --all-extras`); `uv sync` already installs the development tools
(pytest, ruff, the notebook packages and, on macOS, PyObjC).

## Launching iSLAT

From your local iSLAT folder, launch the GUI with (if something goes wrong, you might just need to update some of
your python packages):

```
python iSLAT-launch.py
```

When iSLAT is installed as a package (`pip install -e .` or `uv sync`, run from the folder that contains
`pyproject.toml`), you can also start it from any folder with the command `islat` (or `uv run islat`).

## Updating

Remember to update the repository from GitHub from time to time (check the version shown at the top of the GUI
window to see if you are running an older version); from your local iSLAT folder, run:

```
git pull https://github.com/spexod/iSLAT
```
