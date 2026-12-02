# Documentation

Documentation sources live in `docs/`. `zensical.toml` configures the site,
navigation, theme, Markdown extensions, and automatic API reference.
Run the following commands from the repository root.

## Set up documentation tools

```shell
uv sync --locked --extra docs --extra dev --extra notebook
uv pip install -e .
```

## Render the analysis notebook

The [Analysis](../analysis.md) page is generated from
`infiltration_calcs.ipynb`. Edit explanations and methods in the notebook,
and calculation logic in the package; do not edit the generated page by hand.

```shell
uv run --locked --extra docs python scripts/render_notebook.py
```

The renderer executes a fresh copy using the project environment and repository
root as the working directory. It replaces `docs/analysis.md` only after
execution and export succeed, leaving the source notebook unchanged. It
captures plots, tables, and widget state while hiding code and execution
prompts. Rendering errors return a nonzero status and preserve the previous page.
Execution also runs the notebook's separate CSV export cells and saves figures
under the configured output root. These generated directories remain outside
`docs/` and are excluded from Git and package distributions. Do not copy them
into documentation sources or publish private results. Embedded notebook plots
and tables remain part of the rendered analysis page, so review that page before
publishing a run against private inputs.
Add the cell tag `hide-cell-in-docs` to omit a whole cell from the exported
page. Tagged code cells still execute, so later cells can use their results.

The committed CSV cache is sufficient with `ITBA_SPREADSHEET_IDS` unset and
`source = "auto"` or `"local"`. For a web refresh, follow
[Analysis input data](../getting-started.md#analysis-input-data). The renderer
inherits shell variables and loads missing values from a repository-root
`.env` file; shell values take precedence. A local `.env` can contain:

```dotenv
ITBA_SPREADSHEET_IDS='["ABCD_replace_with_full_sheet_id", "EFGH_replace_with_full_sheet_id"]'
```

`.env` is ignored by Git. Its automatic loading here applies to the renderer;
for interactive local notebooks, configure the kernel environment as described
in Getting started. `source` and `output_dir` remain notebook settings.

The execution timeout is 600 seconds per cell. Increase it when needed:

```shell
uv run --locked --extra docs python scripts/render_notebook.py --timeout 1200
```

After refreshing Sheets, review and commit the sanitized CSVs in `output/raw/`
and the rendered `docs/analysis.md` snapshot. Restore the notebook's committed
`source = "auto"` setting before rendering the snapshot and pushing. This lets
collaborators and CI reproduce the analysis without spreadsheet configuration.
Colab users can download refreshed CSVs into the checkout before rendering.

## Preview and validate

```shell
uv run --locked --extra docs zensical serve
```

Open the local URL printed by Zensical. Serving and building the site do not
themselves execute the notebook; run the renderer first when results or
notebook text change. Check changed pages at desktop and mobile widths,
including navigation, equations, plots, tables, and synchronized dropdowns. Before
committing, build with strict validation:

```shell
uv run --locked --extra docs zensical build --clean --strict
```

The static output is in `site/`, which is ignored by Git. Exported controls run
in the browser without a Python kernel and do not recalculate results. Their
JavaScript libraries load from external services and need internet access.

## Page conventions and API reference

Keep reader setup in Getting started and contributor instructions in these
guides. Keep methods, interpretation, and derivations in the notebook. Use
`$...$` for inline math and `$$...$$` on separate lines for display math.
Longer derivations can use `??? note "Derivation"` with an indented body.

Zensical's `api-autonav` support discovers public package modules and generates
the Reference navigation during each build. mkdocstrings renders their members,
signatures, and docstrings. Private names are filtered out; no handwritten
reference pages or member lists are needed. Add field descriptions and units
beside their definitions, using raw Python docstrings for LaTeX backslashes.

Link to an API object with its qualified identifier, for example
`[API reference][itba_infiltration_calcs]`. Autorefs resolves the link to its
generated page.

## GitHub Actions and Pages

The **Documentation** workflow runs for pull requests, pushes to `main`, and
manual workflow runs. It installs locked dependencies, runs the selected cache,
Colab, renderer, and validation regression tests, executes the notebook from
committed CSVs, and builds the site strictly. Any failed step stops publication.
CI does not configure `ITBA_SPREADSHEET_IDS` or require spreadsheet secrets.

Pushes and manual runs on `main` upload `site/` and deploy it to GitHub Pages.
Pull requests and manual runs on other branches validate without deploying.
Release tags do not trigger publication. Deployments run serially.

The generated Analysis page is refreshed in the build artifact; Actions does
not commit generated files or CSVs back to the repository. Editing a Sheet
alone does not trigger Actions or update published results. Refresh and commit
the input cache first, then push to publish recalculated results.

For initial deployment, select **GitHub Actions** in repository
**Settings > Pages > Build and deployment**, leave **Custom domain** empty, and
allow `main` deployments in the `github-pages` environment. The workflow uses
GitHub's automatic token with `contents: read`; deployment additionally needs
`pages: write` and `id-token: write`. No manually configured deployment secret
is required.

The site is published at the
[project documentation root](https://neu-able-lab.github.io/bsas-residential-air-permeability-study/).
