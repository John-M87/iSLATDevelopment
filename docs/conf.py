"""Sphinx configuration for the iSLAT documentation."""
import shutil
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
# Document this checkout, not another installed copy of iSLAT.
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DOCS / "_ext"))

import iSLAT  # noqa: E402

project = "iSLAT"
author = "iSLAT developers"
release = iSLAT.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_nb",
    "sphinx_copybutton",
    "gui_reference",  # docs/_ext/gui_reference.py: shortcut and menu tables generated from the GUI code
]

exclude_patterns = ["_build", "README.md"]

# --- Example notebooks: copied from Examples/Notebooks at build time
EXAMPLE_NOTEBOOKS = [
    "DataTypes/DataTypes_Overview.ipynb",
    "DataTypes/Molecule_Examples.ipynb",
    "DataTypes/Intensity_Examples.ipynb",
]
_examples_out = DOCS / "examples" / "notebooks"
_examples_out.mkdir(parents=True, exist_ok=True)
for _name in EXAMPLE_NOTEBOOKS:
    _src = REPO / "Examples" / "Notebooks" / _name
    _dst = _examples_out / Path(_name).name
    if not _dst.exists() or _dst.stat().st_mtime < _src.stat().st_mtime:
        shutil.copy2(_src, _dst)

# Show the outputs stored in the notebooks; the build machine may not have the line data.
nb_execution_mode = "off"
myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 3  # links like gui.md#manage-molecules-menu

# --- API reference
templates_path = ["_templates"]
autosummary_generate = True
# Inherited mixin methods are part of each class's API; built-in dict methods are not.
autodoc_default_options = {"members": True, "show-inheritance": True, "inherited-members": "dict"}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# --- HTML output
html_theme = "pydata_sphinx_theme"
html_title = f"iSLAT {release}"
html_logo = str(REPO / "iSLAT" / "DATAFILES" / "CONFIG" / "Logos" / "Logo2a.png")
html_theme_options = {
    "github_url": "https://github.com/spexod/iSLAT",
    "navigation_with_keys": False,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
