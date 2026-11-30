# Introduction

The **Buenos Aires Residential Building Air-Permeability Study** is a
collaboration between Instituto Tecnológico de Buenos Aires (ITBA) and
Northeastern University (NEU). It uses blower-door measurements to characterize
air leakage in residential buildings in Buenos Aires, Argentina.

The analysis combines building geometry, test conditions, and pressure and flow
measurements recorded in Google Sheets. A Jupyter notebook applies instrument
corrections and ISO 9972:2015 methods to calculate air-leakage metrics and
evaluate measurement quality. The published analysis includes the methods,
assumptions, tables, plots, and checks needed to interpret the results.

Choose where to start:

- **View the results:** read the [Analysis](analysis.md). No Python setup is
  needed; tables and synchronized result dropdowns can be explored in your browser.
- **Update the results:** follow [Getting started](getting-started.md) to edit
  or add Google Sheets and rerun the notebook in Colab or locally.
- **Modify the analysis:** follow the
  [Development guide](contributing/development.md). The
  [Reference][itba_infiltration_calcs] documents the supporting Python package.
