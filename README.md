# Buenos Aires Residential Building Air-Permeability Study

[![Code style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://black.readthedocs.io/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)
[![Type checking: mypy](https://img.shields.io/badge/type%20checking-mypy-blue.svg)](https://mypy.readthedocs.io/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEU-ABLE-LAB/bsas-residential-air-permeability-study/blob/main/infiltration_calcs.ipynb)

A collaborative effort between Instituto Tecnológico de Buenos Aires (ITBA)
and Northeastern University (NEU) to study air permeability in residential
buildings in Buenos Aires, Argentina, using blower-door measurements and
calculations following ISO 9972:2015.

## Quickstart

Read the [published Analysis](https://neu-able-lab.github.io/bsas-residential-air-permeability-study/analysis/)
to explore the results without installing Python.

The [`infiltration_calcs.ipynb`](./infiltration_calcs.ipynb) notebook processes
building metadata and measurements from Google Sheets, using the included CSV
cache in `output/raw/` by default. It then calculates building air permeability
following ISO 9972:2015 methods. The cached dataset works without credentials.
See [Getting started](https://neu-able-lab.github.io/bsas-residential-air-permeability-study/getting-started/)
for adding Sheets, refreshing inputs, and rerunning the analysis.

### Run in Google Colab

Open the notebook using the **Open in Colab** badge above, connect to a runtime
with Python 3.13 or newer, and choose **Runtime > Run all**. Setup installs the
package and initializes the included dataset automatically. Some interactive
tables and plots are skipped in Colab because required widget features are not
supported; scientific calculations remain available. Separate export cells save
complete tables to `output/processed/`, and plot calls save PNGs to
`output/figures/`. Open Colab's **Files** panel to download results before
deleting the runtime. See
[Getting started](https://neu-able-lab.github.io/bsas-residential-air-permeability-study/getting-started/)
for details.

### Run locally

You need Python 3.13 or newer, [uv](https://docs.astral.sh/uv/), and a
Jupyter-compatible editor or notebook environment.

```shell
git clone https://github.com/NEU-ABLE-LAB/bsas-residential-air-permeability-study.git
cd bsas-residential-air-permeability-study
uv sync --locked --extra notebook
uv pip install -e .
```

Open `infiltration_calcs.ipynb`, select the Python interpreter in `.venv`, and
run the cells in order. The editable install enables notebook autoreload.

## Documentation

See the [full documentation](https://neu-able-lab.github.io/bsas-residential-air-permeability-study/)
on GitHub Pages.

## Development

From the repository root, install the development and documentation dependencies:

```shell
uv sync --locked --extra dev --extra docs --extra notebook
uv pip install -e .
```

Refresh the notebook documentation and preview the site locally:

```shell
uv run --locked --extra docs python scripts/render_notebook.py
uv run --locked --extra docs zensical serve
```

The renderer executes the notebook and updates `docs/analysis.md`, which
Zensical serves as HTML. Commit reviewed input CSVs and the refreshed page when
analysis results change. Documentation builds rerun the notebook from the
committed cache before publishing.

See [Development](docs/contributing/development.md) for package changes,
dependencies, and regression tests, and [Documentation](docs/contributing/docs.md)
for rendering, previewing, and GitHub Pages deployment.
