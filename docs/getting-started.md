# Getting started

Use `infiltration_calcs.ipynb` to recalculate results after changing measurements
or adding a building. You can run it in Google Colab without installing Python
on your computer, or locally in an editor such as VS Code. To view the existing
results, open [Analysis](analysis.md).

## Run in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEU-ABLE-LAB/bsas-residential-air-permeability-study/blob/main/infiltration_calcs.ipynb)

1. Open the notebook using the button above and connect to a CPU runtime with
   Python 3.13 or newer.
2. For the included dataset, leave Secrets unconfigured. For a web refresh,
   open the **Secrets** panel (key icon), add `ITBA_SPREADSHEET_IDS`, and enable
   **Notebook access**. Set `source = "web"` before running.
3. Choose **Runtime > Run all**. The setup cell installs the package and its
   dependencies, seeds the public cache, and loads the optional secret.

**Interactive results:** Some interactive tables and plots require Jupyter
widget features that are not currently supported in Google Colab. These
displays are automatically skipped, but all data processing and scientific
calculations remain available. Separate export cells save complete analysis
tables as CSVs under `output/processed/`, and plot calls save PNGs under
`output/figures/`. Open the **Files** panel to view or download these results.
To explore the complete interactive results,
run the notebook locally or view the rendered notebook in the
[project documentation](analysis.md).

The Colab setup installs from GitHub's
`main` branch using `pyproject.toml` dependencies, rather than `uv.lock`.
The runtime's files are temporary: download updated CSVs from `output/raw/`
before deleting the runtime if you need to retain or contribute them. Download
any generated analysis CSVs and figures you wish to keep as well. If dependency
installation requires a session restart, restart it and run all cells again.

## Run locally

### Environment setup

Install Python 3.13 or newer, [uv](https://docs.astral.sh/uv/), Git, and a
Jupyter-compatible editor. For VS Code, install its Python and Jupyter
extensions. From a terminal:

```shell
git clone https://github.com/NEU-ABLE-LAB/bsas-residential-air-permeability-study.git
cd bsas-residential-air-permeability-study
uv sync --locked --extra notebook
uv pip install -e .
```

The `notebook` extra installs the kernel; the package provides the widget
dependencies, and your editor supplies the notebook interface. The editable
package install supports the notebook's automatic reloading of package changes.

For a web refresh, set `ITBA_SPREADSHEET_IDS` before launching the notebook
environment. In PowerShell:

```powershell
$env:ITBA_SPREADSHEET_IDS = '["ABCD_replace_with_full_sheet_id", "EFGH_replace_with_full_sheet_id"]'
code .
```

In bash or zsh:

```shell
export ITBA_SPREADSHEET_IDS='["ABCD_replace_with_full_sheet_id", "EFGH_replace_with_full_sheet_id"]'
code .
```

Start a fresh editor process from that terminal so its kernel inherits the
variable. Restart the kernel after changing its environment. For cached runs,
leave the variable unset to discover all buildings in cached metadata.

### Open the notebook

Open `infiltration_calcs.ipynb`, select the interpreter in `.venv`, and run all
cells in order. Local execution skips the Colab installation cell. Use a
frontend that supports ipywidgets and AnyWidget for interactive result selectors.

To turn the analysis into the published documentation, follow the
[Documentation guide](contributing/docs.md). Calculation, validation, and display
logic belongs in `itba_infiltration_calcs`; see
[Development](contributing/development.md) to change it or add notebook
dependencies.



## Generated analysis outputs

Each run saves results under the configured `output_dir` (default: `output`):

```text
output/
  raw/         # Sanitized data pull from gsheets
  processed/   # Complete analysis DataFrames and displayed summaries
  figures/     # PNG plots
```

Only the contents of the `output/raw/` directory are committed to the git
repository so that the analysis can run without access to the gsheets.
All other results are ignored by git, but can be recreated by running the notebook.


## Analysis input data

Result sections use synchronized building/configuration dropdowns. Changing
one switches every section to the same choice. Building-level tables show the
same complete result for each of that building's configurations. Missing plots
show an unavailable message while keeping the shared choice selected.

The notebook creates one `ResultSelector.from_metadata(metadata)` after loading
inputs and passes it as `selector=result_selector` to display and plot helpers.
The Dropdown and Stack widgets use browser-side links, so synchronization also
works in the published documentation without a running Python kernel.

### Google Sheets

Each building's test uses one spreadsheet with two worksheets. When adding a
test, copy the structure of an existing project spreadsheet and preserve its
labels and units.

- **`metadata`:** column A contains field labels, column B contains values, and
  column C contains optional notes. These include building volume and areas,
  height and number of floors, test date and times, indoor and outdoor
  temperatures and relative humidity, outdoor wind speed, and air pressure.
  Keep every required label, even when its value is blank. Use Pa for air
  pressure, °C for temperature, m/s for wind, and the stated geometry units.
  Additional geometry sets use value/note pairs D/E, F/G, and so on. Put each
  geometry's label above its value column on the `Building Geometry` row.
- **`data`:** the first row contains measurement headers. Each subsequent row
  records a time, target pressure/direction, building configuration, fan
  settings, and DM32 and Testo readings. Keep all nine headers below, including
  `Target Pr (Pa)` and `Scenario` when their cells are blank.

| Measurement header | Meaning / units |
| --- | --- |
| `Time` | Spreadsheet time value; combined with the metadata test date |
| `Target Pr (Pa)` | Target label, pressure, and direction |
| `Scenario` | Building envelope configuration |
| `Real Grill` | Actual fan ring setting |
| `DM32 Reading Grill setting` | Ring selected on the DM32 |
| `DM32 Reading Pr A (red) (Pa)` | DM32 pressure, Pa |
| `DM32 Reading Flow (CFM)` | DM32 flow, CFM |
| `Testo Reading Pr A (red) (Pa)` | Testo port-A pressure, Pa |
| `Testo Reading Pr B (yellow) (Pa)` | Testo port-B pressure, Pa |

Enter dates and times as native spreadsheet date/time values, rather than text.
Blank observations are supported; blank `Scenario` cells are not carried
forward. Photo-only rows and photo columns are excluded. The
[metadata][itba_infiltration_calcs.data.gsheets.metadata.TestMetadata] and
[measurement][itba_infiltration_calcs.data.gsheets.data.TestData] reference
entries describe the fields in detail.

Both geometry changes (sunroom opened/closed) and envelope-only changes
(closet opened/closed) are building configurations, recorded in `Scenario`.
When a sheet defines one geometry set, it applies to every configuration.
The loader produces one metadata row per configuration, repeating shared
geometry and environmental inputs.

For multiple geometry sets, each non-baseline `Scenario` must exactly match a
label on the `Building Geometry` row. For example, use `Sunroom closed` and
`Sunroom opened` both as geometry headers and as the corresponding scenarios.
Leading/trailing whitespace is removed; spelling and case must agree.
`Sunroom open` does not match `Sunroom opened`.

An unmatched scenario stops loading with
an error listing the available geometry names. Duplicate or missing geometry
headers are also rejected.

Use `Baseline` in `Scenario` for zero-flow observations shared by all
configurations in that building. These observations need no geometry.
The analysis selects the nearest contiguous baseline block before/after
each configuration and direction, using the appropriate pressure source.
Baseline-labelled readings with a blank `Scenario` are also shared.
Baselines carrying a specific configuration remain confined to it. Blank
pressure-only diagnostic rows remain available without geometry; active flow
rows need a configuration when multiple geometries exist.

The python importers download Sheets exports without signing in to Google. Ask the
project team for the full IDs and appropriate export access; the IDs alone do
not grant access to a restricted spreadsheet. An ID is the portion of a Sheet
URL between `/d/` and `/edit`.

### Configuration and CSV cache

`raw/metadata.csv` contains one row per configuration, indexed in Python by
`(id, bldg_config)`. `geometry_label` identifies its selected geometry and
`geometry_count` records the number of source geometry sets. For multiple sets,
`bldg_config` and `geometry_label` must agree. 

The notebook's configuration cell contains:

```python
output_dir = "output"
source = "auto"
```

`output_dir` is the parent directory of the `raw/` input cache and the generated
`processed/` and `figures/` directories.

| `source` | Behavior |
| -------- | -------- |
| `"auto"`  | Use existing cache files; fetch missing content when full IDs are configured. Existing files do not expire. |
| `"local"` | Require the cache and make no Google Sheets requests. |
| `"web"`  | Require full IDs and refresh metadata and measurements from Sheets. |

The python importers exclude cells that may contain personally-identifiable
information. The importers cache these sanitized sheets in the repository:
`output/raw/metadata.csv` and one `output/raw/<id>.csv` measurement file per building.

Updating or adding data from Sheets requires the secret spreadsheet IDs.
Without these secretes, the notebook discovers buildings from cached metadata.
Colab setup copies missing files into its
runtime without replacing an existing cache.

To update or add values from the web, set **`ITBA_SPREADSHEET_IDS`** 
to a nonempty JSON array of
full spreadsheet IDs, in the desired building order. Include all buildings you
want in the analysis. Their first four case-sensitive characters must be distinct.
For example, the format is:

```text
["ABCD_replace_with_full_sheet_id", "EFGH_replace_with_full_sheet_id"]
```

Store `ITBA_SPREADSHEET_IDS` in Colab Secrets or your local environment, as described
below. Keep full IDs outside notebook cells and Git. Cached files and outputs
use four-character building IDs and privacy preserving building names.
Notes, target labels, and scenario descriptions are preserved,
so review this source text before sharing a refreshed cache.

To update results after editing Sheets or adding a spreadsheet:

1. Save the changes in Sheets. For a new spreadsheet, add its full ID to the
   configuration list.
2. Set `source = "web"` in the configuration cell.
3. Run all cells from the beginning to refresh metadata, measurements, and
   calculations together. Merely rerunning with `auto` keeps existing values.
4. Review the results. Return to `auto` or `local` for subsequent cached runs.

### Handling bad data and execution errors

Check worksheet labels, native date/time values, units, and the input identified
by the error. Invalid numerical inputs or failed calculations stop the run;
correct the source values, refresh with `web`, and run again. Calculations do
not delete or rewrite the raw cache when they fail. A preceding web refresh
may already have saved the newly imported inputs.

Missing observations and valid zero-pressure baselines remain supported. ISO
compliance and fit-quality findings appear as diagnostics and should be
considered when interpreting results.

Corrupt or legacy cache files must be repaired or migrated before loading;
`web` does not bypass cache validation. See the
[cache maintenance instructions](contributing/development.md#cache-maintenance).

