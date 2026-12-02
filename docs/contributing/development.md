# Development

Keep calculation, data-loading, validation, and display logic in the
`itba_infiltration_calcs` package. The notebook should organize the analysis,
set parameters, call package functions, and explain the methods and results.
Put reusable logic in the package instead of adding it to notebook cells.

## Set up the environment

From the repository root, with Python 3.13 or newer and
[uv](https://docs.astral.sh/uv/) installed:

```shell
uv sync --locked --extra dev --extra docs --extra notebook
uv pip install -e .
```

`uv` manages the `.venv` Python environment and installs dependencies.
`pyproject.toml` declares requirements and optional extras; `uv.lock` records
resolved versions. `--locked` checks that those files agree. `uv run` runs a
command in the project environment. Select `.venv` as the notebook kernel;
the editable install and notebook autoreload support package edits.

## Add dependencies

Imports used by package code must be covered by runtime dependencies so Colab
can install them too. Add dependencies from the repository root:

```shell
uv add package-name
uv add --optional dev development-tool-name
uv add --optional docs documentation-tool-name
```

Keep local notebook-kernel dependencies in the `notebook` extra rather than
the package runtime requirements. The `docs` extra includes a kernel for
automated notebook execution.

These commands update `pyproject.toml`, `uv.lock`, and the environment. If you
edit requirements by hand, run `uv lock` and sync the required extras again.
Commit both dependency files, restart the notebook kernel, and rerun the
analysis. Keep Colab dependency installation in its existing setup cell;
Colab installs the package from `main` and does not use the lockfile.

## Validation and regression tests

Write regression tests in `tests/` alongside the relevant subsystem, using a
small representative input and an assertion about the behavior being fixed.
Cover units, numerical edge cases, missing observations, and source identity
when they matter. Avoid private Sheet IDs or personal data in fixtures.

Configuration choices, spreadsheet ID strings, and private environment
configuration use strict Pydantic validation. Direct validation helpers raise
`pydantic.ValidationError`; public data readers sanitize diagnostics and
exception chains through their privacy boundary.

Raw schemas allow source observations to be cached before physical validation.
Calculation-stage Pandera schemas reject invalid numerical readings, geometry,
environmental values, and failed applicable calculations. These raise
`pandera.errors.SchemaError` rather than returning partial failure rows.
Missing observations and labelled baselines remain supported. ISO compliance
and fit-quality failures remain diagnostics rather than schema errors.

Calculated outcome columns contain `No error` or `Not applicable`;
compatibility error-detail columns must remain null. Historical calculated
failure frames must be corrected and recalculated. Calculation failures do
not mutate input frames or rewrite raw CSVs. Document public contracts, units,
and errors in package docstrings for the automatic
[Reference][itba_infiltration_calcs].

## Run checks

Run the package tests, lint, and type checks from the repository root:

```shell
uv run --locked --extra dev pytest
uv run --locked --extra dev ruff check .
uv run --locked --extra dev mypy
```

To reproduce the documentation workflow checks:

```shell
uv run --locked --extra docs --extra dev pytest -q tests/infiltration_calcs/data/gsheets tests/test_colab.py tests/test_render_notebook.py tests/infiltration_calcs/data/test_validation.py tests/infiltration_calcs/iso9972/test_environment_validation.py
uv run --locked --extra docs python scripts/render_notebook.py
uv run --locked --extra docs zensical build --clean --strict
```

Use the committed cache with `ITBA_SPREADSHEET_IDS` unset and the notebook's
`source = "auto"` setting for the CI-equivalent run. Actions runs the selected
regression tests, notebook execution, and strict documentation build. The full
test suite, Ruff, and mypy commands above are additional developer checks.
See [Documentation](docs.md) for previewing and publishing changes.

## Cache maintenance

Only reviewed public input CSVs in `output/raw/` belong in Git. Keep full
spreadsheet IDs in your environment and review notes, target labels, and
scenario descriptions before committing refreshed data.

Migrate a legacy private cache explicitly:

```shell
uv run --locked python -m itba_infiltration_calcs.data.gsheets.sanitize_cache --output-dir output
```

The migration validates every file before replacing any and replaces files
atomically, without retaining a private backup. Repair or remove corrupt files
before rebuilding from Sheets; normal readers reject them even in web mode.
Refresh metadata and measurements together when changing a test date.
