# Building the docs

Install the documentation tools into your iSLAT environment (once):

    pip install -e ".[docs]"

Build, then open `docs/_build/html/index.html`:

    python -m sphinx -b html docs docs/_build/html

Live preview while editing (rebuilds on save, serves http://127.0.0.1:8000):

    python -m sphinx_autobuild docs docs/_build/html

Read the Docs builds the site with `.readthedocs.yaml` at the repository root.
