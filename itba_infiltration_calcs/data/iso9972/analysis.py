"""Explicit dataframe stages and auditable ISO 9972 column calculations.

Each derived column has a named calculation below. Coupled baseline and
regression statistics are evaluated once and shared by those calculations.
"""

from collections.abc import Mapping
from math import isfinite, log
from typing import Any, TypeVar, cast

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame

from itba_infiltration_calcs.data._validation import calculation_error
from itba_infiltration_calcs.data.flow_outcomes import flow_failure_mask
from itba_infiltration_calcs.data.gsheets.metadata import (
    METADATA_SCHEMA,
    TestMetadata,
    resolve_configuration_metadata,
)

from .environment import (
    CFM_TO_M3H,
    air_density,
    reference_density,
    saturation_vapor_pressure,
)
from .measurements import (
    is_baseline_label,
    nominal_pressure,
    validate_instrument_measurements,
)
from .models import (
    BuildingChecks,
    BuildingEnvironment,
    CheckedMeasurements,
    CorrectedMeasurements,
    EnvironmentCalculationInputs,
    FitResults,
    FittedMeasurements,
    InstrumentMeasurement,
    LeakageResults,
)
from .regression import fit_leakage_curve
from .validation import pressure_sequence_checks
from .zero_flow import baseline_offset, baseline_period

Model = TypeVar("Model", bound=pa.DataFrameModel)


def _defaults(model: type[pa.DataFrameModel]) -> dict[str, Any]:
    """Unavailable values for required columns, including unsuccessful fits."""
    result: dict[str, Any] = {}
    for name, col in model.to_schema().columns.items():
        if not col.required:
            continue
        dtype = str(col.dtype)
        result[name] = (
            False
            if dtype == "bool"
            else (
                0
                if dtype.startswith("int")
                else (
                    pd.NaT
                    if dtype.startswith("datetime")
                    else (
                        pd.NA
                        if col.nullable and dtype.startswith("str")
                        else "unknown"
                        if dtype.startswith("str")
                        else np.nan
                    )
                )
            )
        )
    return result


def _records(  # noqa: UP047 -- mypy targets Python 3.11
    model: type[Model], rows: list[dict[str, Any]]
) -> DataFrame[Model]:
    return (
        model.validate(pd.DataFrame.from_records(rows))
        if rows
        else model.empty()
    )


def _number(row: Mapping[str, Any] | pd.Series, name: str) -> float:
    value = pd.to_numeric(row.get(name), errors="coerce")
    return float(value) if pd.notna(value) else float("nan")


def _validate_extension(  # noqa: UP047 -- mypy targets Python 3.11
    model: type[Model], parent: type[pa.DataFrameModel], frame: pd.DataFrame
) -> DataFrame[Model]:
    """Type newly calculated columns without coercing inherited inputs."""
    for name, column in model.to_schema().columns.items():
        if name not in parent.to_schema().columns:
            frame[name] = frame[name].astype(column.dtype.type)
    return model.validate(frame)


def _same_config(series: pd.Series, config: Any) -> pd.Series:
    return (
        series.isna() if pd.isna(config) else series.eq(config).fillna(False)
    )


def _building(
    buildings: DataFrame[BuildingChecks], key: str, config: Any = ...
) -> pd.Series:
    matches = buildings.loc[buildings["id"].eq(key)]
    if matches.empty:
        raise ValueError(f"Missing metadata for building {key}")
    if config is not ...:
        selected = matches.loc[_same_config(matches["bldg_config"], config)]
        if len(selected) == 1:
            return selected.iloc[0]
        if int(matches.iloc[0]["geometry_count"]) > 1:
            raise ValueError(
                f"Missing or duplicate geometry mapping for building {key}, configuration {config!r}"
            )
    return matches.iloc[0]


def _validate_building_values(
    building: pd.Series, names: tuple[str, ...]
) -> None:
    """Apply model column checks to building rows passed to scalar-row APIs."""
    columns = BuildingChecks.to_schema().columns
    schema = pa.DataFrameSchema(
        {name: columns[name] for name in names}, coerce=True
    )
    values = pd.DataFrame([
        {name: building.get(name, np.nan) for name in names}
    ])
    schema.validate(values)


def calculate_iso_building_environment(
    metadata: DataFrame[TestMetadata],
) -> DataFrame[BuildingEnvironment]:
    """Extend validated test metadata with representative air properties."""
    source = EnvironmentCalculationInputs.validate(metadata)
    frame = source.copy(deep=True)
    columns = [
        c for c in BuildingEnvironment.to_schema().columns if c not in source
    ]
    calculated = []
    for position, (_, row) in enumerate(source.iterrows()):
        try:
            calculated.append(_environment_columns(row))
        except (ValueError, OverflowError) as exc:
            raise calculation_error(
                BuildingEnvironment.to_schema(), source, position,
                "Environmental calculation", exc,
            ) from exc
    for name in columns:
        frame[name] = pd.Series(
            [row[name] for row in calculated],
            index=source.index,
            dtype=BuildingEnvironment.to_schema().columns[name].dtype.type,
        )
    return BuildingEnvironment.validate(frame)


def calculate_iso_building_checks(
    environment: DataFrame[BuildingEnvironment],
    measurements: Mapping[str, DataFrame[InstrumentMeasurement]],
) -> DataFrame[BuildingChecks]:
    """Append building evidence checks without changing environmental values."""
    source = BuildingEnvironment.validate(environment)
    missing = set(measurements) - set(source["id"])
    if missing:
        raise ValueError(f"Missing metadata for buildings: {sorted(missing)}")
    for data in measurements.values():
        validate_instrument_measurements(data)
    resolve_configuration_metadata(
        TestMetadata.validate(source.loc[:, list(METADATA_SCHEMA.columns)]),
        measurements,
    )
    frame = source.copy(deep=True)
    rows = []
    for _, row in source.iterrows():
        data = measurements.get(str(row["id"]), InstrumentMeasurement.empty())
        if pd.notna(row["bldg_config"]):
            data = data.loc[
                _same_config(data["bldg_config"], row["bldg_config"])
            ]
        rows.append(_building_check_columns(row, data))
    for name, column in BuildingChecks.to_schema().columns.items():
        if name not in source:
            frame[name] = pd.Series(
                [row[name] for row in rows],
                index=source.index,
                dtype=column.dtype.type,
            )
    return BuildingChecks.validate(frame)


def calculate_iso_buildings(
    metadata: DataFrame[TestMetadata],
    measurements: Mapping[str, DataFrame[InstrumentMeasurement]],
) -> DataFrame[BuildingChecks]:
    """Compose the environment and building-check stages for existing callers."""
    return calculate_iso_building_checks(
        calculate_iso_building_environment(metadata), measurements
    )


def check_iso_measurements(
    data: DataFrame[InstrumentMeasurement],
) -> DataFrame[CheckedMeasurements]:
    """Append measurement checks and comparisons, preserving source identity."""
    raw = validate_instrument_measurements(data)
    if raw.empty:
        return CheckedMeasurements.empty()
    frame = raw.loc[:, list(InstrumentMeasurement.to_schema().columns)].copy()
    frame = frame.reset_index(drop=True)
    frame = frame.assign(**_measurement_columns(frame))
    frame["mode"] = calculate_mode(frame)
    frame["relative_flow_difference"] = calculate_relative_flow_difference(
        frame
    )
    frame.index = raw.index
    return _validate_extension(
        CheckedMeasurements, InstrumentMeasurement, frame
    )


def check_all_iso_measurements(
    measurements: Mapping[str, DataFrame[InstrumentMeasurement]],
) -> dict[str, DataFrame[CheckedMeasurements]]:
    """Check each home's observed instruments, including empty frames."""
    return {
        key: check_iso_measurements(data) for key, data in measurements.items()
    }


def calculate_iso_measurements(
    data: DataFrame[InstrumentMeasurement], building: pd.Series
) -> DataFrame[CorrectedMeasurements]:
    """Compose checks and corrections for existing instrument-frame callers."""
    return correct_iso_measurements(check_iso_measurements(data), building)


def correct_iso_measurements(
    data: DataFrame[CheckedMeasurements], building: pd.Series
) -> DataFrame[CorrectedMeasurements]:
    """Append baselines and corrections without changing checked input columns."""
    _validate_building_values(building, ("rho_int", "rho_ext"))
    raw = validate_instrument_measurements(data)
    CheckedMeasurements.validate(raw)
    if raw.empty:
        return CorrectedMeasurements.empty()
    frame = (
        raw.loc[:, list(CheckedMeasurements.to_schema().columns)]
        .copy()
        .reset_index(drop=True)
    )
    frame["fit_candidate"] = calculate_fit_candidate(frame)
    for name, value in _defaults(CorrectedMeasurements).items():
        if name not in frame:
            frame[name] = value
    for (config, mode), group in frame.loc[frame["fit_candidate"]].groupby(
        ["bldg_config", "mode"], dropna=False, sort=False
    ):
        raw_config = raw.loc[
            _same_config(raw["bldg_config"], config)
            | raw["bldg_config"].eq("Baseline").fillna(False)
            | (
                raw["bldg_config"].isna()
                & raw["target_pr"].map(is_baseline_label)
            )
        ]
        applicable = frame.loc[
            _same_config(frame["bldg_config"], config) & frame["mode"].eq(mode)
        ]
        for (instrument, pressure_source), sensor in applicable.groupby(
            ["instrument", "pressure_source"], sort=False
        ):
            if not (
                group["instrument"].eq(instrument)
                & group["pressure_source"].eq(pressure_source)
            ).any():
                continue
            before = baseline_period(
                raw_config, group, pressure_source, instrument, "before"
            )
            after = baseline_period(
                raw_config, group, pressure_source, instrument, "after"
            )
            for name, value in _baseline_columns(before, after).items():
                frame.loc[sensor.index, name] = value
            b, a = (
                float(cast(float, before["mean_pa"])),
                float(cast(float, after["mean_pa"])),
            )
            frame.loc[sensor.index, "baseline_offset_pa"] = (
                calculate_baseline_offset_pa(b, a)
            )
            frame.loc[sensor.index, "baseline_assumption"] = (
                calculate_baseline_assumption(b, a)
            )
            frame.loc[sensor.index, "baseline_drift_pa"] = (
                calculate_baseline_drift_pa(b, a)
            )
    frame["manufacturer_flow_conditions"] = (
        calculate_manufacturer_flow_conditions()
    )
    frame["pressure_induced_pa"] = calculate_pressure_induced_pa(frame)
    frame["pressure_abs_pa"] = calculate_pressure_abs_pa(frame)
    frame["envelope_density_factor"] = calculate_envelope_density_factor(
        frame, building
    )
    frame["flow_envelope_m3h"] = calculate_flow_envelope_m3h(frame)
    frame["log_pressure"] = calculate_log_pressure(frame)
    frame["log_flow"] = calculate_log_flow(frame)
    frame["eligible_for_fit"] = calculate_eligible_for_fit(frame)
    frame["fit_exclusion_reason"] = calculate_fit_exclusion_reason(frame)
    frame["flow_at_level_std_m3h"] = calculate_flow_at_level_std_m3h(frame)
    frame.index = raw.index
    return _validate_extension(
        CorrectedMeasurements, CheckedMeasurements, frame
    )


def calculate_all_iso_measurements(
    measurements: Mapping[str, DataFrame[InstrumentMeasurement]],
    buildings: DataFrame[BuildingChecks],
) -> dict[str, DataFrame[CorrectedMeasurements]]:
    """Correct each building independently, including empty frames."""
    BuildingChecks.validate(buildings)
    return {
        key: calculate_iso_measurements(data, _building(buildings, key))
        for key, data in measurements.items()
    }


def correct_all_iso_measurements(
    measurements: Mapping[str, DataFrame[CheckedMeasurements]],
    buildings: DataFrame[BuildingChecks],
) -> dict[str, DataFrame[CorrectedMeasurements]]:
    """Correct each home's checked measurements using its building conditions."""
    BuildingChecks.validate(buildings)
    return {
        key: correct_iso_measurements(data, _building(buildings, key))
        for key, data in measurements.items()
    }


def fit_iso_curves(
    data: DataFrame[CorrectedMeasurements],
    *,
    reference_pressure_pa: float = 50.0,
    confidence: float = 0.95,
) -> DataFrame[FitResults]:
    """Fit pooled instruments once per configuration and pressure direction.

    Two nominal levels permit exploratory fits; intervals require three.
    Too few usable observations leave an unavailable fit row.
    """
    reference_pressure_pa = calculate_reference_pressure_pa(
        reference_pressure_pa
    )
    confidence = calculate_confidence(confidence)
    frame = CorrectedMeasurements.validate(data)
    rows = []
    for (config, mode), group in frame.loc[frame["fit_candidate"]].groupby(
        ["bldg_config", "mode"], dropna=False, sort=False
    ):
        usable = group.loc[group["eligible_for_fit"]]
        sequence = group.loc[
            (group["pressure_measured_pa"] * group["pressure_induced_pa"]).gt(
                0
            )
        ].dropna(subset=["pressure_abs_pa"])
        initial_values = group["baseline_before_mean_pa"].dropna()
        initial = (
            float(max(initial_values, key=abs))
            if len(initial_values)
            else np.nan
        )
        checks = pressure_sequence_checks(
            sequence["nominal_pressure_pa"].tolist(),
            sequence["pressure_abs_pa"].tolist(),
            initial,
        )
        row = _defaults(FitResults)
        row.update(
            _curve_columns(
                group, frame.loc[_same_config(frame["bldg_config"], config)]
            )
        )
        row.update(_sequence_columns(checks))
        row.update(
            bldg_config=config,
            mode=mode,
            reference_pressure_pa=reference_pressure_pa,
            confidence=confidence,
        )
        if (
            len(usable) >= 2
            and usable["nominal_pressure_pa"].nunique() >= 2
            and usable["pressure_abs_pa"].nunique() >= 2
        ):
            try:
                fit = fit_leakage_curve(
                    usable["pressure_abs_pa"].tolist(),
                    usable["flow_envelope_m3h"].tolist(),
                    reference_pressure_pa=reference_pressure_pa,
                    confidence=confidence,
                )
            except (ValueError, OverflowError) as exc:
                raise calculation_error(
                    CorrectedMeasurements.to_schema(), usable, 0,
                    "ISO regression", exc,
                ) from exc
            row.update(_regression_columns(fit))
            if usable["nominal_pressure_pa"].nunique() < 3:
                for key in CONDITIONAL_COLUMNS:
                    row[key] = np.nan
            checks = pressure_sequence_checks(
                sequence["nominal_pressure_pa"].tolist(),
                sequence["pressure_abs_pa"].tolist(),
                initial,
                float(row["n"]),
                float(row["r_squared"]),
            )
            row.update(_sequence_columns(checks))
            row["check_exponent"] = calculate_check_exponent(checks)
            row["check_r_squared"] = (
                calculate_check_r_squared(checks)
                if usable["nominal_pressure_pa"].nunique() >= 3
                else "unknown"
            )
        row["iso_status"] = calculate_iso_status(row)
        row["regression_status"] = calculate_regression_status(row)
        rows.append(row)
    return _records(FitResults, rows)


def fit_all_iso_curves(
    measurements: Mapping[str, DataFrame[CorrectedMeasurements]],
    *,
    reference_pressure_pa: float = 50.0,
    confidence: float = 0.95,
) -> dict[str, DataFrame[FitResults]]:
    """Return fitted-curve frames keyed by building; validate empty batches too."""
    calculate_reference_pressure_pa(reference_pressure_pa)
    calculate_confidence(confidence)
    return {
        key: fit_iso_curves(
            data,
            reference_pressure_pa=reference_pressure_pa,
            confidence=confidence,
        )
        for key, data in measurements.items()
    }


def calculate_iso_metrics(
    fits: DataFrame[FitResults],
    building: pd.Series | DataFrame[BuildingChecks],
    *,
    ela_pressure_pa: float = 10.0,
) -> DataFrame[LeakageResults]:
    """Append leakage metrics, selecting geometry for each fit configuration.

    A single Series remains supported for single-geometry callers. Pass a
    building's full configuration dataframe when multiple geometries apply.
    """
    if isinstance(building, pd.DataFrame):
        BuildingChecks.validate(building)
        if building["id"].nunique() != 1:
            raise ValueError(
                "Provide configuration metadata for exactly one building"
            )
    else:
        _validate_building_values(
            building,
            (
                "rho_int",
                "rho_ext",
                "rho_ref",
                "bldg_vol",
                "bldg_env_area",
                "bldg_floor_area",
            ),
        )
    ela_pressure_pa = calculate_ela_pressure_pa(ela_pressure_pa)
    fits = FitResults.validate(
        fits.loc[:, list(FitResults.to_schema().columns)]
    )
    rows: list[dict[str, Any]] = []
    for _, fit in fits.iterrows():
        if (
            isinstance(building, pd.Series)
            and _number(building, "geometry_count") > 1
            and not _same_config(
                pd.Series([building.get("bldg_config")]), fit["bldg_config"]
            ).iloc[0]
        ):
            raise ValueError(
                "Pass matching configuration metadata or the building's full configuration dataframe"
            )
        geometry = (
            _building(
                building, str(building.iloc[0]["id"]), fit["bldg_config"]
            )
            if isinstance(building, pd.DataFrame)
            else building
        )
        row = {
            **_defaults(LeakageResults),
            **fit.to_dict(),
            "ela_pressure_pa": ela_pressure_pa,
        }
        if isfinite(float(row["c_env"])):
            try:
                row.update(_leakage_columns(row, geometry))
            except (ValueError, OverflowError) as exc:
                raise calculation_error(
                    FitResults.to_schema(),
                    fits,
                    len(rows),
                    "ISO leakage metrics",
                    exc,
                ) from exc
        rows.append(row)
    return _records(LeakageResults, rows)


def calculate_all_iso_metrics(
    fits: Mapping[str, DataFrame[FitResults]],
    buildings: DataFrame[BuildingChecks],
    *,
    ela_pressure_pa: float = 10.0,
) -> dict[str, DataFrame[LeakageResults]]:
    """Calculate standard-condition metrics for each building."""
    calculate_ela_pressure_pa(ela_pressure_pa)
    BuildingChecks.validate(buildings)
    return {
        key: calculate_iso_metrics(
            data,
            BuildingChecks.validate(buildings.loc[buildings["id"].eq(key)]),
            ela_pressure_pa=ela_pressure_pa,
        )
        for key, data in fits.items()
    }


def add_fit_diagnostics(
    measurements: DataFrame[CorrectedMeasurements], fits: DataFrame[FitResults]
) -> DataFrame[FittedMeasurements]:
    """Join fits to rows without changing count, index or order."""
    frame = CorrectedMeasurements.validate(measurements)
    curves = FitResults.validate(fits)
    if frame.empty:
        return FittedMeasurements.empty()
    joined = frame.drop(
        columns=[
            "predicted_flow_m3h",
            "log_residual",
            "relative_flow_residual",
            "used_in_fit",
            "fit_diagnostic_reason",
        ],
        errors="ignore",
    ).merge(
        curves[["bldg_config", "mode", "c_env", "n"]],
        how="left",
        on=["bldg_config", "mode"],
        validate="many_to_one",
        sort=False,
    )
    joined["predicted_flow_m3h"] = calculate_predicted_flow_m3h(joined)
    joined["log_residual"] = calculate_log_residual(joined)
    joined["relative_flow_residual"] = calculate_relative_flow_residual(joined)
    joined["used_in_fit"] = calculate_used_in_fit(joined)
    joined["fit_diagnostic_reason"] = calculate_fit_diagnostic_reason(joined)
    result = frame.loc[
        :, list(CorrectedMeasurements.to_schema().columns)
    ].copy()
    for name in FittedMeasurements.to_schema().columns:
        if name not in result:
            result[name] = joined[name].array
    return _validate_extension(
        FittedMeasurements, CorrectedMeasurements, result
    )


def add_all_fit_diagnostics(
    measurements: Mapping[str, DataFrame[CorrectedMeasurements]],
    fits: Mapping[str, DataFrame[FitResults]],
) -> dict[str, DataFrame[FittedMeasurements]]:
    """Both dictionaries must describe the same buildings."""
    if measurements.keys() != fits.keys():
        raise ValueError(
            "Measurements and fits must have the same building keys"
        )
    return {
        key: add_fit_diagnostics(data, fits[key])
        for key, data in measurements.items()
    }


LEAKAGE_METRIC_COLUMNS = [
    "q_pr_m3h",
    "q50_m3h",
    "n_pr_h",
    "n50_h",
    "q_envelope",
    "q_floor",
    "ela_pr_m2",
    "ela10_m2",
    "ela_envelope",
    "ela_floor",
]


def summarize_all_iso_configurations(
    fits: Mapping[str, DataFrame[LeakageResults]],
) -> dict[str, pd.DataFrame]:
    """Optional direction-averaged quantities (§6.3.1), never extra fit rows.

    Use the sole calculable direction when necessary. Coefficients, exponents,
    checks and confidence limits are not averaged.
    """
    results = {}
    columns = [
        "bldg_config",
        "modes",
        "reference_pressure_pa",
        "ela_pressure_pa",
        *LEAKAGE_METRIC_COLUMNS,
    ]
    for key, frame in fits.items():
        LeakageResults.validate(frame)
        rows = []
        for config, group in frame.loc[frame["c_l"].notna()].groupby(
            "bldg_config", dropna=False, sort=False
        ):
            if (
                group["reference_pressure_pa"].nunique() != 1
                or group["ela_pressure_pa"].nunique() != 1
            ):
                raise ValueError(
                    "Cannot average results at different reference pressures"
                )
            rows.append(
                {
                    "bldg_config": config,
                    "modes": ", ".join(group["mode"]),
                    "reference_pressure_pa": float(
                        group["reference_pressure_pa"].iloc[0]
                    ),
                    "ela_pressure_pa": float(group["ela_pressure_pa"].iloc[0]),
                    **{
                        name: float(group[name].mean())
                        for name in LEAKAGE_METRIC_COLUMNS
                    },
                }
            )
        results[key] = pd.DataFrame(rows, columns=columns)
    return results


def _check_summary(values: list[str]) -> str:
    return (
        "fail"
        if "fail" in values
        else "unknown"
        if not values or "unknown" in values
        else "pass"
    )


def _baseline_check(group: pd.DataFrame, period: str) -> str:
    return _check_summary(
        group[
            [
                f"baseline_{period}_{k}"
                for k in ("check_count", "check_duration", "check_sign_means")
            ]
        ]
        .fillna("unknown")
        .to_numpy()
        .ravel()
        .tolist()
    )


def _paired(frame: pd.DataFrame, column: str) -> pd.Series:
    dm = frame.loc[frame["instrument"].eq("dm32")].set_index("row_number")[
        column
    ]
    testo = frame.loc[frame["instrument"].eq("testo")].set_index("row_number")[
        column
    ]
    return frame["row_number"].map(testo - dm)


def _ratio(value: float, denominator: float) -> float:
    return normalized_leakage(value, denominator)


def _saturation(temperature_k: float) -> float:
    if pd.isna(temperature_k):
        return float("nan")
    return saturation_vapor_pressure(temperature_k - 273.15)


def _density(row: Mapping[str, Any], side: str) -> float:
    if pd.isna(row[f"temp_{side}_k"]):
        return float("nan")
    return air_density(
        row[f"temp_{side}_k"] - 273.15,
        row[f"rh_{side}_percent"],
        row["barometric_pressure_pa"],
    )


def _environment_input_checks(
    row: Mapping[str, Any] | pd.Series,
) -> tuple[str, str, str]:
    return (
        calculate_check_temperature(row),
        calculate_check_humidity(row),
        calculate_check_barometric_pressure(row),
    )


def _density_issue(
    row: Mapping[str, Any] | pd.Series, side: str
) -> str | None:
    if "fail" in _environment_input_checks(row):
        return "Invalid recorded temperature, humidity, or barometric pressure"
    if not isfinite(float(row[f"temp_{side}_k"])):
        return "Missing temperature"
    if row[f"vapor_pressure_{side}_pa"] >= row["barometric_pressure_pa"]:
        return "Water-vapour pressure must be below barometric pressure; verify recorded pressure units (Pa)"
    if not isfinite(float(row[f"rho_{side}"])):
        return "Density calculation unavailable"
    return None


def calculate_density_int_issue(
    row: Mapping[str, Any] | pd.Series,
) -> str | None:
    """Explain missing or physically inconsistent indoor density (Annex B)."""
    return _density_issue(row, "int")


def calculate_density_ext_issue(
    row: Mapping[str, Any] | pd.Series,
) -> str | None:
    """Explain missing or physically inconsistent outdoor density (Annex B)."""
    return _density_issue(row, "ext")


def _density_check(row: Mapping[str, Any] | pd.Series, side: str) -> str:
    if _density_issue(row, side) is None:
        return "pass"
    if "fail" in _environment_input_checks(row):
        return "fail"
    return "unknown" if not isfinite(float(row[f"temp_{side}_k"])) else "fail"


def calculate_check_density_int(row: Mapping[str, Any] | pd.Series) -> str:
    """Check indoor density availability and consistency (Annex B)."""
    return _density_check(row, "int")


def calculate_check_density_ext(row: Mapping[str, Any] | pd.Series) -> str:
    """Check outdoor density availability and consistency (Annex B)."""
    return _density_check(row, "ext")


def _standard_half_interval(
    row: Mapping[str, Any], building: pd.Series
) -> float:
    # Covariance propagation extends Annex C; density is held fixed.
    density = float(
        building["rho_ext"]
        if row["mode"] == "depressurization"
        else building["rho_int"]
    )
    x = log(row["reference_pressure_pa"]) - log(
        density / float(building["rho_ref"])
    )
    variance = (
        row["s_log_c_env"] ** 2
        + x**2 * row["s_n"] ** 2
        + 2 * x * row["cov_log_c_n"]
    )
    return float(row["t_critical"] * np.sqrt(max(variance, 0)))


def calculate_check_temperature(row: Mapping[str, Any] | pd.Series) -> str:
    """Validate both indoor/outdoor temperature availability (§5.3.2; Annex B)."""
    status = _input_check(
        row,
        (
            "test_start_int_temp",
            "test_end_int_temp",
            "test_start_ext_temp",
            "test_end_ext_temp",
        ),
        -273.149999,
        float("inf"),
    )
    if status == "fail":
        return status
    return (
        "pass"
        if isfinite(calculate_temp_int_k(row))
        and isfinite(calculate_temp_ext_k(row))
        else "unknown"
    )


def calculate_check_humidity(row: Mapping[str, Any] | pd.Series) -> str:
    """Recorded humidity validity and completeness (Annex B)."""
    return _humidity_check(row)


def calculate_check_barometric_pressure(
    row: Mapping[str, Any] | pd.Series,
) -> str:
    """Local barometric pressure validity (§6.2)."""
    return _input_check(
        row,
        ("test_start_air_pressure", "test_end_air_pressure"),
        0.000001,
        float("inf"),
    )


def calculate_temp_int_k(row: Mapping[str, Any] | pd.Series) -> float:
    """Mean indoor temperature in kelvin (§5.3.2; project averaging)."""
    return (
        _mean_present(row, ("test_start_int_temp", "test_end_int_temp"))
        + 273.15
    )


def calculate_temp_ext_k(row: Mapping[str, Any] | pd.Series) -> float:
    """Mean outdoor temperature in kelvin (§5.3.2; project averaging)."""
    return (
        _mean_present(row, ("test_start_ext_temp", "test_end_ext_temp"))
        + 273.15
    )


def calculate_temp_diff_k(row: Mapping[str, Any] | pd.Series) -> float:
    """Indoor minus outdoor mean temperature (project diagnostic)."""
    return float(row["temp_int_k"] - row["temp_ext_k"])


def calculate_stack_indicator_km(row: Mapping[str, Any] | pd.Series) -> float:
    """Absolute temperature difference times height (§5.1.1, note 2)."""
    return (
        abs(row["temp_diff_k"]) * _number(row, "bldg_height")
        if _number(row, "bldg_height") > 0
        else np.nan
    )


def calculate_rh_int_percent(row: Mapping[str, Any] | pd.Series) -> float:
    """Mean indoor humidity; missing humidity uses dry air (§6.2)."""
    return _humidity_mean(row, "int")


def calculate_rh_ext_percent(row: Mapping[str, Any] | pd.Series) -> float:
    """Mean outdoor humidity; missing humidity uses dry air (§6.2)."""
    return _humidity_mean(row, "ext")


def calculate_barometric_pressure_pa(
    row: Mapping[str, Any] | pd.Series,
) -> float:
    """Mean local pressure, with recorded 101300 Pa fallback (§6.2)."""
    return _pressure_mean(row)


def calculate_saturation_vapor_pressure_int_pa(
    row: Mapping[str, Any] | pd.Series,
) -> float:
    """Indoor saturation vapour pressure (Annex B, equation B.3)."""
    return _saturation(row["temp_int_k"])


def calculate_saturation_vapor_pressure_ext_pa(
    row: Mapping[str, Any] | pd.Series,
) -> float:
    """Outdoor saturation vapour pressure (Annex B, equation B.3)."""
    return _saturation(row["temp_ext_k"])


def calculate_vapor_pressure_int_pa(
    row: Mapping[str, Any] | pd.Series,
) -> float:
    """Indoor vapour pressure (B.2); convert stored percent to fraction."""
    return float(
        row["rh_int_percent"] / 100 * row["saturation_vapor_pressure_int_pa"]
    )


def calculate_vapor_pressure_ext_pa(
    row: Mapping[str, Any] | pd.Series,
) -> float:
    """Outdoor vapour pressure (B.2); convert stored percent to fraction."""
    return float(
        row["rh_ext_percent"] / 100 * row["saturation_vapor_pressure_ext_pa"]
    )


def calculate_rho_int(row: Mapping[str, Any] | pd.Series) -> float:
    """Indoor air density (Annex B, equations B.1–B.3)."""
    return _density(row, "int")


def calculate_rho_ext(row: Mapping[str, Any] | pd.Series) -> float:
    """Outdoor air density (Annex B, equations B.1–B.3)."""
    return _density(row, "ext")


def calculate_environment_assumptions(
    row: Mapping[str, Any] | pd.Series,
) -> str:
    """Record environmental assumptions (§6.2; project averaging)."""
    return _environment_assumptions(row)


def calculate_check_test_times(row: Mapping[str, Any] | pd.Series) -> str:
    """Start/end chronology (project evidence check for §7)."""
    return (
        "unknown"
        if pd.isna(row.get("test_start_time"))
        or pd.isna(row.get("test_end_time"))
        else (
            "pass"
            if row["test_start_time"] <= row["test_end_time"]
            else "fail"
        )
    )


def calculate_check_stack_conditions(
    row: Mapping[str, Any] | pd.Series,
) -> str:
    """Stack-condition advisory (§5.1.1, note 2)."""
    return (
        "unknown"
        if not isfinite(row["stack_indicator_km"])
        else "warning"
        if row["stack_indicator_km"] > 250
        else "pass"
    )


def calculate_check_wind_conditions(row: Mapping[str, Any] | pd.Series) -> str:
    """Ground-wind advisory (§5.1.1, note 3)."""
    return _wind_check(row)


def calculate_check_volume(row: Mapping[str, Any] | pd.Series) -> str:
    """Reference geometry availability and positivity (§6.1; height §5.1.1)."""
    return _geometry_check(row, "bldg_vol")


def calculate_check_envelope_area(row: Mapping[str, Any] | pd.Series) -> str:
    """Reference geometry availability and positivity (§6.1; height §5.1.1)."""
    return _geometry_check(row, "bldg_env_area")


def calculate_check_floor_area(row: Mapping[str, Any] | pd.Series) -> str:
    """Reference geometry availability and positivity (§6.1; height §5.1.1)."""
    return _geometry_check(row, "bldg_floor_area")


def calculate_check_height(row: Mapping[str, Any] | pd.Series) -> str:
    """Reference geometry availability and positivity (§6.1; height §5.1.1)."""
    return _geometry_check(row, "bldg_height")


def calculate_rho_ref() -> float:
    """Dry-air reference density at 20 °C and 101300 Pa (§6.2)."""
    return reference_density()


def calculate_n_measurements(data: pd.DataFrame) -> int:
    """Count source rows once (project diagnostic)."""
    return int(data["row_number"].nunique())


def calculate_n_configurations(data: pd.DataFrame) -> int:
    """Count configurations, including missing (project diagnostic)."""
    return int(data["bldg_config"].nunique(dropna=False))


def calculate_duplicate_timestamp_count(data: pd.DataFrame) -> int:
    """Count duplicate source timestamps once (project diagnostic)."""
    return int(data.drop_duplicates("row_number")["ts"].duplicated().sum())


def calculate_check_measurements_present(data: pd.DataFrame) -> str:
    """Test data availability (project evidence check for §7)."""
    return "pass" if len(data) else "fail"


def calculate_test_method() -> str:
    """Retain the project test-method assumption (§5.2.1)."""
    return "Method 1"


def calculate_report_omissions() -> str:
    """List report evidence requiring review (§7); private text is omitted."""
    return "Address intentionally omitted; construction date, measured extent, opening and ventilation sealing, HVAC, equipment, and deviations require review under §7"


def _environment_columns(
    source: Mapping[str, Any] | pd.Series,
) -> dict[str, Any]:
    row = dict(source)

    row["temp_int_k"] = calculate_temp_int_k(row)

    row["temp_ext_k"] = calculate_temp_ext_k(row)

    row["temp_diff_k"] = calculate_temp_diff_k(row)

    row["stack_indicator_km"] = calculate_stack_indicator_km(row)

    row["rh_int_percent"] = calculate_rh_int_percent(row)

    row["rh_ext_percent"] = calculate_rh_ext_percent(row)

    row["barometric_pressure_pa"] = calculate_barometric_pressure_pa(row)

    row["saturation_vapor_pressure_int_pa"] = (
        calculate_saturation_vapor_pressure_int_pa(row)
    )

    row["saturation_vapor_pressure_ext_pa"] = (
        calculate_saturation_vapor_pressure_ext_pa(row)
    )

    row["vapor_pressure_int_pa"] = calculate_vapor_pressure_int_pa(row)

    row["vapor_pressure_ext_pa"] = calculate_vapor_pressure_ext_pa(row)

    row["rho_int"] = calculate_rho_int(row)

    row["rho_ext"] = calculate_rho_ext(row)

    row["environment_assumptions"] = calculate_environment_assumptions(row)
    row["rho_ref"] = calculate_rho_ref()
    return row


def _building_check_columns(
    source: Mapping[str, Any] | pd.Series, data: pd.DataFrame
) -> dict[str, Any]:
    row = dict(source)
    row["check_temperature"] = calculate_check_temperature(row)
    row["check_humidity"] = calculate_check_humidity(row)
    row["check_barometric_pressure"] = calculate_check_barometric_pressure(row)
    row["check_density_int"] = calculate_check_density_int(row)
    row["check_density_ext"] = calculate_check_density_ext(row)
    row["density_int_issue"] = calculate_density_int_issue(row)
    row["density_ext_issue"] = calculate_density_ext_issue(row)

    row["check_test_times"] = calculate_check_test_times(row)

    row["check_stack_conditions"] = calculate_check_stack_conditions(row)

    row["check_wind_conditions"] = calculate_check_wind_conditions(row)

    row["check_volume"] = calculate_check_volume(row)

    row["check_envelope_area"] = calculate_check_envelope_area(row)

    row["check_floor_area"] = calculate_check_floor_area(row)

    row["check_height"] = calculate_check_height(row)

    row["n_measurements"] = calculate_n_measurements(data)

    row["n_configurations"] = calculate_n_configurations(data)

    row["duplicate_timestamp_count"] = calculate_duplicate_timestamp_count(
        data
    )

    row["check_measurements_present"] = calculate_check_measurements_present(
        data
    )

    row["test_method"] = calculate_test_method()
    row["report_omissions"] = calculate_report_omissions()
    return row


def _humidity_check(row: Mapping[str, Any] | pd.Series) -> str:
    check = _input_check(
        row,
        (
            "test_start_int_rh",
            "test_end_int_rh",
            "test_start_ext_rh",
            "test_end_ext_rh",
        ),
        0,
        100,
    )
    if check == "fail":
        return check
    return (
        "unknown"
        if any(
            pd.isna(
                _mean_present(row, (f"test_start_{s}_rh", f"test_end_{s}_rh"))
            )
            for s in ("int", "ext")
        )
        else "pass"
    )


def _humidity_mean(row: Mapping[str, Any] | pd.Series, side: str) -> float:
    value = _mean_present(
        row, (f"test_start_{side}_rh", f"test_end_{side}_rh")
    )
    return (
        0.0
        if pd.isna(value) and calculate_check_humidity(row) != "fail"
        else value
    )


def _pressure_mean(row: Mapping[str, Any] | pd.Series) -> float:
    value = _mean_present(
        row, ("test_start_air_pressure", "test_end_air_pressure")
    )
    return (
        101300.0
        if pd.isna(value)
        and calculate_check_barometric_pressure(row) != "fail"
        else value
    )


def _environment_assumptions(row: Mapping[str, Any] | pd.Series) -> str:
    values = []
    for side, label in (("int", "indoor"), ("ext", "outdoor")):
        if (
            pd.isna(
                _mean_present(
                    row, (f"test_start_{side}_rh", f"test_end_{side}_rh")
                )
            )
            and calculate_check_humidity(row) != "fail"
        ):
            values.append(f"{label} dry air assumed")
    if (
        pd.isna(
            _mean_present(
                row, ("test_start_air_pressure", "test_end_air_pressure")
            )
        )
        and calculate_check_barometric_pressure(row) != "fail"
    ):
        values.append("standard pressure assumed")
    return "; ".join(values)


def _wind_check(row: Mapping[str, Any] | pd.Series) -> str:
    values = pd.to_numeric(
        pd.Series(
            [
                row.get("test_start_ext_wind_speed"),
                row.get("test_end_ext_wind_speed"),
            ]
        ),
        errors="coerce",
    ).dropna()
    return (
        "unknown"
        if values.empty
        else (
            "fail"
            if (values < 0).any()
            else "warning"
            if values.max() > 3
            else "pass"
        )
    )


def calculate_check_pressure(frame: pd.DataFrame) -> pd.Series:
    """Measured pressure availability/domain (project diagnostic)."""
    return pd.Series(
        np.where(
            frame["pressure_measured_pa"].isna(),
            "unknown",
            np.where(
                np.isfinite(frame["pressure_measured_pa"])
                & frame["pressure_measured_pa"].ne(0),
                "pass",
                "fail",
            ),
        ),
        index=frame.index,
    )


def calculate_check_flow(frame: pd.DataFrame) -> pd.Series:
    """Measured flow availability/domain (project diagnostic)."""
    return pd.Series(
        np.where(
            frame["flow_cfm"].isna(),
            "unknown",
            np.where(
                np.isfinite(frame["flow_cfm"]) & frame["flow_cfm"].gt(0),
                "pass",
                "fail",
            ),
        ),
        index=frame.index,
    )


def calculate_check_fan_ring(frame: pd.DataFrame) -> pd.Series:
    """Ring availability; manufacturer validity runs upstream (project diagnostic)."""
    return pd.Series(
        np.where(frame["fan_range_real"].isna(), "unknown", "pass"),
        index=frame.index,
    )


def calculate_labelled_zero_candidate(frame: pd.DataFrame) -> pd.Series:
    """Identify baseline labels (project heuristic supporting §5.3.3)."""
    return frame["target_pr"].map(is_baseline_label) | frame["bldg_config"].eq(
        "Baseline"
    ).fillna(False)


def calculate_near_zero_candidate(frame: pd.DataFrame) -> pd.Series:
    """Near-zero candidate heuristic; 5 Pa/10 CFM are project cutoffs."""
    return frame["pressure_measured_pa"].abs().le(5) & frame[
        "dm32_flow"
    ].fillna(frame["flow_cfm"]).abs().le(10)


def calculate_duplicate_timestamp(frame: pd.DataFrame) -> pd.Series:
    """Flag duplicate timestamps without collapsing source identity (project)."""
    return frame["row_number"].map(
        frame.drop_duplicates("row_number")
        .set_index("row_number")["ts"]
        .duplicated(keep=False)
    )


def calculate_pressure_sign_disagreement(frame: pd.DataFrame) -> pd.Series:
    """Paired raw pressure signs disagree (project diagnostic)."""
    return _pressure_sign_disagreement(frame)


def calculate_nominal_pressure_pa(frame: pd.DataFrame) -> pd.Series:
    """Nominal level for §5.3.4 checks; label parsing is project policy."""
    return pd.Series(
        [
            (
                nominal_pressure(label, float(p))[0]
                if pd.notna(p) and isfinite(p)
                else np.nan
            )
            for label, p in zip(
                frame["target_pr"], frame["pressure_measured_pa"], strict=True
            )
        ],
        index=frame.index,
    )


def calculate_nominal_pressure_source(frame: pd.DataFrame) -> pd.Series:
    """Record nominal-level provenance (project diagnostic)."""
    return pd.Series(
        [
            (
                nominal_pressure(label, float(p))[1]
                if pd.notna(p) and isfinite(p)
                else pd.NA
            )
            for label, p in zip(
                frame["target_pr"], frame["pressure_measured_pa"], strict=True
            )
        ],
        index=frame.index,
        dtype="string",
    )


def calculate_flow_measured_m3h(frame: pd.DataFrame) -> pd.Series:
    """CFM to m³/h unit conversion; equation 2 requires device conditions."""
    return frame["flow_cfm"] * CFM_TO_M3H


def calculate_testo_minus_dm32_pressure_pa(frame: pd.DataFrame) -> pd.Series:
    """Paired Testo minus DM32 raw pressure (project diagnostic)."""
    return _paired(frame, "pressure_raw_pa")


def calculate_testo_minus_dm32_flow_cfm(frame: pd.DataFrame) -> pd.Series:
    """Paired Testo minus corrected DM32 flow (project diagnostic)."""
    return _paired(frame, "flow_cfm")


def _measurement_columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "check_pressure": calculate_check_pressure(frame),
        "check_flow": calculate_check_flow(frame),
        "check_fan_ring": calculate_check_fan_ring(frame),
        "labelled_zero_candidate": calculate_labelled_zero_candidate(frame),
        "near_zero_candidate": calculate_near_zero_candidate(frame),
        "duplicate_timestamp": calculate_duplicate_timestamp(frame),
        "pressure_sign_disagreement": calculate_pressure_sign_disagreement(
            frame
        ),
        "nominal_pressure_pa": calculate_nominal_pressure_pa(frame),
        "nominal_pressure_source": calculate_nominal_pressure_source(frame),
        "flow_measured_m3h": calculate_flow_measured_m3h(frame),
        "testo_minus_dm32_pressure_pa": calculate_testo_minus_dm32_pressure_pa(
            frame
        ),
        "testo_minus_dm32_flow_cfm": calculate_testo_minus_dm32_flow_cfm(
            frame
        ),
    }


def calculate_mode(frame: pd.DataFrame) -> pd.Series:
    """Direction from measured pressure sign (§6.2); labelled baselines have none."""
    return _mode(frame)


def calculate_relative_flow_difference(frame: pd.DataFrame) -> pd.Series:
    """Paired flow difference divided by corrected DM32 flow (project)."""
    return frame["testo_minus_dm32_flow_cfm"] / frame["row_number"].map(
        frame.loc[frame["instrument"].eq("dm32")].set_index("row_number")[
            "flow_cfm"
        ]
    ).replace(0, np.nan)


def calculate_fit_candidate(frame: pd.DataFrame) -> pd.Series:
    """Preserve finite nonbaseline pressure/positive flow selection (project)."""
    return (
        frame["mode"].notna()
        & frame["check_pressure"].eq("pass")
        & frame["check_flow"].eq("pass")
    )


def calculate_pressure_induced_pa(frame: pd.DataFrame) -> pd.Series:
    """Subtract signed baseline offset (§6.2, equation 1)."""
    return frame["pressure_measured_pa"] - frame["baseline_offset_pa"]


def calculate_pressure_abs_pa(frame: pd.DataFrame) -> pd.Series:
    """Magnitude of induced pressure (§6.2, equations 1 and 5)."""
    return frame["pressure_induced_pa"].abs()


def calculate_flow_envelope_m3h(frame: pd.DataFrame) -> pd.Series:
    """Envelope flow (§6.2, equations 3–4)."""
    return frame["flow_measured_m3h"] * frame["envelope_density_factor"]


def calculate_log_pressure(frame: pd.DataFrame) -> pd.Series:
    """Natural log induced pressure (Annex C, before C.1)."""
    return np.log(
        frame["pressure_abs_pa"].where(
            frame["flow_envelope_m3h"].gt(0) & frame["pressure_abs_pa"].gt(0)
        )
    )


def calculate_log_flow(frame: pd.DataFrame) -> pd.Series:
    """Natural log envelope flow (Annex C, before C.1)."""
    return np.log(
        frame["flow_envelope_m3h"].where(frame["flow_envelope_m3h"].gt(0))
    )


def calculate_eligible_for_fit(frame: pd.DataFrame) -> pd.Series:
    """Require finite log inputs (project implementation of Annex C domain)."""
    return (
        frame["fit_candidate"]
        & np.isfinite(frame["log_pressure"])
        & np.isfinite(frame["log_flow"])
    )


def calculate_fit_exclusion_reason(frame: pd.DataFrame) -> pd.Series:
    """Explain correction-stage observation exclusions (project diagnostic)."""
    return _exclusion_reason(frame)


def calculate_fit_diagnostic_reason(frame: pd.DataFrame) -> pd.Series:
    """Extend correction exclusions with unavailable curve fits (diagnostic)."""
    return frame["fit_exclusion_reason"].mask(
        frame["eligible_for_fit"] & ~frame["used_in_fit"],
        "curve fit unavailable",
    )


def calculate_flow_at_level_std_m3h(frame: pd.DataFrame) -> pd.Series:
    """Within-instrument/level sample spread (project diagnostic)."""
    return frame.groupby(
        ["bldg_config", "mode", "instrument", "nominal_pressure_pa"],
        dropna=False,
    )["flow_envelope_m3h"].transform("std")


def calculate_predicted_flow_m3h(frame: pd.DataFrame) -> pd.Series:
    """Predicted envelope flow (§6.2, equation 5)."""
    return (frame["c_env"] * frame["pressure_abs_pa"] ** frame["n"]).where(
        frame["eligible_for_fit"]
    )


def calculate_log_residual(frame: pd.DataFrame) -> pd.Series:
    """Observed minus predicted log flow (Annex C, equation C.1)."""
    return frame["log_flow"] - np.log(frame["predicted_flow_m3h"])


def calculate_relative_flow_residual(frame: pd.DataFrame) -> pd.Series:
    """Flow residual divided by prediction (project diagnostic)."""
    return (frame["flow_envelope_m3h"] - frame["predicted_flow_m3h"]) / frame[
        "predicted_flow_m3h"
    ]


def calculate_used_in_fit(frame: pd.DataFrame) -> pd.Series:
    """Observation participated in a calculable regression (project)."""
    return frame["eligible_for_fit"] & frame["c_env"].notna()


def calculate_baseline_offset_pa(before: float, after: float) -> float:
    """Mean offset (§6.2, equation 1); missing-period fallback is provisional."""
    return baseline_offset(before, after)[0]


def calculate_baseline_drift_pa(before: float, after: float) -> float:
    """After minus before baseline mean (project diagnostic)."""
    return after - before


def calculate_baseline_assumption(before: float, after: float) -> str:
    """Describe baseline evidence and provisional assumptions (§5.3.3)."""
    return (
        "provisional: "
        + baseline_offset(before, after)[1]
        + "; opening coverage not established"
    )


def calculate_manufacturer_flow_conditions() -> str:
    """Flow device-condition evidence remains unverified (§6.2, equation 2)."""
    return "unverified"


def calculate_baseline_before_sample_count(summary: Mapping[str, Any]) -> Any:
    """Before baseline sample count from the shared block (§5.3.3; project block selection)."""
    return summary["sample_count"]


def calculate_baseline_before_duration_s(summary: Mapping[str, Any]) -> Any:
    """Before baseline duration s from the shared block (§5.3.3; project block selection)."""
    return summary["duration_s"]


def calculate_baseline_before_mean_pa(summary: Mapping[str, Any]) -> Any:
    """Before baseline mean pa from the shared block (§5.3.3; project block selection)."""
    return summary["mean_pa"]


def calculate_baseline_before_mean_positive_pa(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline mean positive pa from the shared block (§5.3.3; project block selection)."""
    return summary["mean_positive_pa"]


def calculate_baseline_before_mean_negative_pa(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline mean negative pa from the shared block (§5.3.3; project block selection)."""
    return summary["mean_negative_pa"]


def calculate_baseline_before_std_pa(summary: Mapping[str, Any]) -> Any:
    """Before baseline std pa from the shared block (§5.3.3; project block selection)."""
    return summary["std_pa"]


def calculate_baseline_before_start_row_number(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline start row number from the shared block (§5.3.3; project block selection)."""
    return summary["start_row_number"]


def calculate_baseline_before_end_row_number(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline end row number from the shared block (§5.3.3; project block selection)."""
    return summary["end_row_number"]


def calculate_baseline_before_start_ts(summary: Mapping[str, Any]) -> Any:
    """Before baseline start ts from the shared block (§5.3.3; project block selection)."""
    return summary["start_ts"]


def calculate_baseline_before_end_ts(summary: Mapping[str, Any]) -> Any:
    """Before baseline end ts from the shared block (§5.3.3; project block selection)."""
    return summary["end_ts"]


def calculate_baseline_before_candidate_basis(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline candidate basis from the shared block (§5.3.3; project block selection)."""
    return summary["candidate_basis"]


def calculate_baseline_before_check_count(summary: Mapping[str, Any]) -> Any:
    """Before baseline check count from the shared block (§5.3.3; project block selection)."""
    return summary["check_count"]


def calculate_baseline_before_check_duration(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline check duration from the shared block (§5.3.3; project block selection)."""
    return summary["check_duration"]


def calculate_baseline_before_check_sign_means(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline check sign means from the shared block (§5.3.3; project block selection)."""
    return summary["check_sign_means"]


def calculate_baseline_before_check_opening_covered(
    summary: Mapping[str, Any],
) -> Any:
    """Before baseline check opening covered from the shared block (§5.3.3; project block selection)."""
    return summary["check_opening_covered"]


def calculate_baseline_after_sample_count(summary: Mapping[str, Any]) -> Any:
    """After baseline sample count from the shared block (§5.3.3; project block selection)."""
    return summary["sample_count"]


def calculate_baseline_after_duration_s(summary: Mapping[str, Any]) -> Any:
    """After baseline duration s from the shared block (§5.3.3; project block selection)."""
    return summary["duration_s"]


def calculate_baseline_after_mean_pa(summary: Mapping[str, Any]) -> Any:
    """After baseline mean pa from the shared block (§5.3.3; project block selection)."""
    return summary["mean_pa"]


def calculate_baseline_after_mean_positive_pa(
    summary: Mapping[str, Any],
) -> Any:
    """After baseline mean positive pa from the shared block (§5.3.3; project block selection)."""
    return summary["mean_positive_pa"]


def calculate_baseline_after_mean_negative_pa(
    summary: Mapping[str, Any],
) -> Any:
    """After baseline mean negative pa from the shared block (§5.3.3; project block selection)."""
    return summary["mean_negative_pa"]


def calculate_baseline_after_std_pa(summary: Mapping[str, Any]) -> Any:
    """After baseline std pa from the shared block (§5.3.3; project block selection)."""
    return summary["std_pa"]


def calculate_baseline_after_start_row_number(
    summary: Mapping[str, Any],
) -> Any:
    """After baseline start row number from the shared block (§5.3.3; project block selection)."""
    return summary["start_row_number"]


def calculate_baseline_after_end_row_number(summary: Mapping[str, Any]) -> Any:
    """After baseline end row number from the shared block (§5.3.3; project block selection)."""
    return summary["end_row_number"]


def calculate_baseline_after_start_ts(summary: Mapping[str, Any]) -> Any:
    """After baseline start ts from the shared block (§5.3.3; project block selection)."""
    return summary["start_ts"]


def calculate_baseline_after_end_ts(summary: Mapping[str, Any]) -> Any:
    """After baseline end ts from the shared block (§5.3.3; project block selection)."""
    return summary["end_ts"]


def calculate_baseline_after_candidate_basis(
    summary: Mapping[str, Any],
) -> Any:
    """After baseline candidate basis from the shared block (§5.3.3; project block selection)."""
    return summary["candidate_basis"]


def calculate_baseline_after_check_count(summary: Mapping[str, Any]) -> Any:
    """After baseline check count from the shared block (§5.3.3; project block selection)."""
    return summary["check_count"]


def calculate_baseline_after_check_duration(summary: Mapping[str, Any]) -> Any:
    """After baseline check duration from the shared block (§5.3.3; project block selection)."""
    return summary["check_duration"]


def calculate_baseline_after_check_sign_means(
    summary: Mapping[str, Any],
) -> Any:
    """After baseline check sign means from the shared block (§5.3.3; project block selection)."""
    return summary["check_sign_means"]


def calculate_baseline_after_check_opening_covered(
    summary: Mapping[str, Any],
) -> Any:
    """After baseline check opening covered from the shared block (§5.3.3; project block selection)."""
    return summary["check_opening_covered"]


def _baseline_columns(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "baseline_before_sample_count": calculate_baseline_before_sample_count(
            before
        ),
        "baseline_before_duration_s": calculate_baseline_before_duration_s(
            before
        ),
        "baseline_before_mean_pa": calculate_baseline_before_mean_pa(before),
        "baseline_before_mean_positive_pa": calculate_baseline_before_mean_positive_pa(
            before
        ),
        "baseline_before_mean_negative_pa": calculate_baseline_before_mean_negative_pa(
            before
        ),
        "baseline_before_std_pa": calculate_baseline_before_std_pa(before),
        "baseline_before_start_row_number": calculate_baseline_before_start_row_number(
            before
        ),
        "baseline_before_end_row_number": calculate_baseline_before_end_row_number(
            before
        ),
        "baseline_before_start_ts": calculate_baseline_before_start_ts(before),
        "baseline_before_end_ts": calculate_baseline_before_end_ts(before),
        "baseline_before_candidate_basis": calculate_baseline_before_candidate_basis(
            before
        ),
        "baseline_before_check_count": calculate_baseline_before_check_count(
            before
        ),
        "baseline_before_check_duration": calculate_baseline_before_check_duration(
            before
        ),
        "baseline_before_check_sign_means": calculate_baseline_before_check_sign_means(
            before
        ),
        "baseline_before_check_opening_covered": calculate_baseline_before_check_opening_covered(
            before
        ),
        "baseline_after_sample_count": calculate_baseline_after_sample_count(
            after
        ),
        "baseline_after_duration_s": calculate_baseline_after_duration_s(
            after
        ),
        "baseline_after_mean_pa": calculate_baseline_after_mean_pa(after),
        "baseline_after_mean_positive_pa": calculate_baseline_after_mean_positive_pa(
            after
        ),
        "baseline_after_mean_negative_pa": calculate_baseline_after_mean_negative_pa(
            after
        ),
        "baseline_after_std_pa": calculate_baseline_after_std_pa(after),
        "baseline_after_start_row_number": calculate_baseline_after_start_row_number(
            after
        ),
        "baseline_after_end_row_number": calculate_baseline_after_end_row_number(
            after
        ),
        "baseline_after_start_ts": calculate_baseline_after_start_ts(after),
        "baseline_after_end_ts": calculate_baseline_after_end_ts(after),
        "baseline_after_candidate_basis": calculate_baseline_after_candidate_basis(
            after
        ),
        "baseline_after_check_count": calculate_baseline_after_check_count(
            after
        ),
        "baseline_after_check_duration": calculate_baseline_after_check_duration(
            after
        ),
        "baseline_after_check_sign_means": calculate_baseline_after_check_sign_means(
            after
        ),
        "baseline_after_check_opening_covered": calculate_baseline_after_check_opening_covered(
            after
        ),
    }


def calculate_envelope_density_factor(
    frame: pd.DataFrame, building: pd.Series
) -> pd.Series:
    """Direction-specific density ratio (§6.2, equations 3–4)."""
    result = pd.Series(np.nan, index=frame.index)
    inside, outside = float(building["rho_int"]), float(building["rho_ext"])
    if not all(isfinite(v) and v > 0 for v in (inside, outside)):
        return result
    valid = frame["fit_candidate"] & (
        frame["pressure_measured_pa"] * frame["pressure_induced_pa"]
    ).gt(0)
    result.loc[valid & frame["mode"].eq("depressurization")] = inside / outside
    result.loc[valid & frame["mode"].eq("pressurization")] = outside / inside
    return result


def _mode(frame: pd.DataFrame) -> pd.Series:
    p = frame["pressure_measured_pa"]
    result = pd.Series(pd.NA, index=frame.index, dtype="string")
    valid = np.isfinite(p) & p.ne(0) & ~frame["labelled_zero_candidate"]
    result.loc[valid & p.gt(0)] = "pressurization"
    result.loc[valid & p.lt(0)] = "depressurization"
    return result


def _pressure_sign_disagreement(frame: pd.DataFrame) -> pd.Series:
    dm = frame.loc[frame["instrument"].eq("dm32")].set_index("row_number")[
        "pressure_raw_pa"
    ]
    testo = frame.loc[frame["instrument"].eq("testo")].set_index("row_number")[
        "pressure_raw_pa"
    ]
    both = dm.index.intersection(testo.index)
    return (
        frame["row_number"]
        .map((dm.loc[both] * testo.loc[both]).lt(0).astype("boolean"))
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )


def _exclusion_reason(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [
                frame["labelled_zero_candidate"],
                flow_failure_mask(frame["error_message"]),
                ~frame["check_pressure"].eq("pass"),
                ~frame["check_flow"].eq("pass"),
                (
                    frame["pressure_measured_pa"]
                    * frame["pressure_induced_pa"]
                ).le(0),
                ~frame["eligible_for_fit"],
            ],
            [
                "labelled baseline",
                "instrument flow calculation failed",
                "missing or invalid pressure",
                "missing or invalid flow",
                "baseline correction changed pressure sign",
                "environment or corrected flow unavailable",
            ],
            default="",
        ),
        index=frame.index,
        dtype="string",
    ).replace("", pd.NA)


def calculate_n_nominal_levels(checks: Mapping[str, Any]) -> Any:
    """N nominal levels from shared sequence checks (§5.3.4)."""
    return checks["n_nominal_levels"]


def calculate_min_pressure_pa(checks: Mapping[str, Any]) -> Any:
    """Min pressure pa from shared sequence checks (§5.3.4)."""
    return checks["min_pressure_pa"]


def calculate_max_pressure_pa(checks: Mapping[str, Any]) -> Any:
    """Max pressure pa from shared sequence checks (§5.3.4)."""
    return checks["max_pressure_pa"]


def calculate_min_required_pressure_pa(checks: Mapping[str, Any]) -> Any:
    """Min required pressure pa from shared sequence checks (§5.3.4)."""
    return checks["min_required_pressure_pa"]


def calculate_min_pressure_deviation_pa(checks: Mapping[str, Any]) -> Any:
    """Min pressure deviation pa from shared sequence checks (§5.3.4)."""
    return checks["min_pressure_deviation_pa"]


def calculate_max_nominal_gap_pa(checks: Mapping[str, Any]) -> Any:
    """Max nominal gap pa from shared sequence checks (§5.3.4)."""
    return checks["max_nominal_gap_pa"]


def calculate_nominal_gap_range_pa(checks: Mapping[str, Any]) -> Any:
    """Nominal gap range pa from shared sequence checks (§5.3.4)."""
    return checks["nominal_gap_range_pa"]


def calculate_check_min_fit_levels(checks: Mapping[str, Any]) -> Any:
    """Check min fit levels from shared sequence checks (project exploratory criterion)."""
    return checks["check_min_fit_levels"]


def calculate_check_iso_min_levels(checks: Mapping[str, Any]) -> Any:
    """Check iso min levels from shared sequence checks (§5.3.4)."""
    return checks["check_iso_min_levels"]


def calculate_check_pressure_spacing(checks: Mapping[str, Any]) -> Any:
    """Check pressure spacing from shared sequence checks (§5.3.4 advisory)."""
    return checks["check_pressure_spacing"]


def calculate_check_min_pressure(checks: Mapping[str, Any]) -> Any:
    """Check min pressure from shared sequence checks (§5.3.4)."""
    return checks["check_min_pressure"]


def calculate_check_max_pressure(checks: Mapping[str, Any]) -> Any:
    """Check max pressure from shared sequence checks (§5.3.4)."""
    return checks["check_max_pressure"]


def calculate_check_exponent(checks: Mapping[str, Any]) -> Any:
    """Check exponent from shared sequence checks (§6.2)."""
    return checks["check_exponent"]


def calculate_check_r_squared(checks: Mapping[str, Any]) -> Any:
    """Check r squared from shared sequence checks (§6.2)."""
    return checks["check_r_squared"]


def _sequence_columns(checks: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_nominal_levels": calculate_n_nominal_levels(checks),
        "min_pressure_pa": calculate_min_pressure_pa(checks),
        "max_pressure_pa": calculate_max_pressure_pa(checks),
        "min_required_pressure_pa": calculate_min_required_pressure_pa(checks),
        "min_pressure_deviation_pa": calculate_min_pressure_deviation_pa(
            checks
        ),
        "max_nominal_gap_pa": calculate_max_nominal_gap_pa(checks),
        "nominal_gap_range_pa": calculate_nominal_gap_range_pa(checks),
        "check_min_fit_levels": calculate_check_min_fit_levels(checks),
        "check_iso_min_levels": calculate_check_iso_min_levels(checks),
        "check_pressure_spacing": calculate_check_pressure_spacing(checks),
        "check_min_pressure": calculate_check_min_pressure(checks),
        "check_max_pressure": calculate_check_max_pressure(checks),
    }


def calculate_n_observations(fit: Mapping[str, Any]) -> Any:
    """N observations from the single shared regression (ISO 9972 project count)."""
    return fit["n_observations"]


def calculate_n_distinct_pressures(fit: Mapping[str, Any]) -> Any:
    """N distinct pressures from the single shared regression (ISO 9972 project count)."""
    return fit["n_distinct_pressures"]


def calculate_mean_log_pressure(fit: Mapping[str, Any]) -> Any:
    """Mean log pressure from the single shared regression (ISO 9972 C.2)."""
    return fit["mean_log_pressure"]


def calculate_mean_log_flow(fit: Mapping[str, Any]) -> Any:
    """Mean log flow from the single shared regression (ISO 9972 C.3)."""
    return fit["mean_log_flow"]


def calculate_variance_log_pressure(fit: Mapping[str, Any]) -> Any:
    """Variance log pressure from the single shared regression (ISO 9972 C.4)."""
    return fit["variance_log_pressure"]


def calculate_variance_log_flow(fit: Mapping[str, Any]) -> Any:
    """Variance log flow from the single shared regression (ISO 9972 C.5)."""
    return fit["variance_log_flow"]


def calculate_covariance_log_pressure_flow(fit: Mapping[str, Any]) -> Any:
    """Covariance log pressure flow from the single shared regression (ISO 9972 C.6)."""
    return fit["covariance_log_pressure_flow"]


def calculate_n(fit: Mapping[str, Any]) -> Any:
    """N from the single shared regression (ISO 9972 C.7)."""
    return fit["n"]


def calculate_log_c_env(fit: Mapping[str, Any]) -> Any:
    """Log c env from the single shared regression (ISO 9972 C.8)."""
    return fit["log_c_env"]


def calculate_c_env(fit: Mapping[str, Any]) -> Any:
    """C env from the single shared regression (ISO 9972 C.9)."""
    return fit["c_env"]


def calculate_r_squared(fit: Mapping[str, Any]) -> Any:
    """R squared from the single shared regression (ISO 9972 §6.2)."""
    return fit["r_squared"]


def calculate_rss(fit: Mapping[str, Any]) -> Any:
    """Rss from the single shared regression (ISO 9972 conditional OLS extension of Annex C)."""
    return fit["rss"]


def calculate_degrees_of_freedom(fit: Mapping[str, Any]) -> Any:
    """Degrees of freedom from the single shared regression (ISO 9972 Annex C, N−2)."""
    return fit["degrees_of_freedom"]


def calculate_s_n(fit: Mapping[str, Any]) -> Any:
    """S n from the single shared regression (ISO 9972 C.10)."""
    return fit["s_n"]


def calculate_s_log_c_env(fit: Mapping[str, Any]) -> Any:
    """S log c env from the single shared regression (ISO 9972 C.11)."""
    return fit["s_log_c_env"]


def calculate_cov_log_c_n(fit: Mapping[str, Any]) -> Any:
    """Cov log c n from the single shared regression (ISO 9972 conditional OLS extension of Annex C)."""
    return fit["cov_log_c_n"]


def calculate_t_critical(fit: Mapping[str, Any]) -> Any:
    """T critical from the single shared regression (ISO 9972 table C.1)."""
    return fit["t_critical"]


def calculate_n_ci_low(fit: Mapping[str, Any]) -> Any:
    """N ci low from the single shared regression (ISO 9972 C.13)."""
    return fit["n_ci_low"]


def calculate_n_ci_high(fit: Mapping[str, Any]) -> Any:
    """N ci high from the single shared regression (ISO 9972 C.13)."""
    return fit["n_ci_high"]


def calculate_c_env_ci_low(fit: Mapping[str, Any]) -> Any:
    """C env ci low from the single shared regression (ISO 9972 C.12, C.14)."""
    return fit["c_env_ci_low"]


def calculate_c_env_ci_high(fit: Mapping[str, Any]) -> Any:
    """C env ci high from the single shared regression (ISO 9972 C.12, C.14)."""
    return fit["c_env_ci_high"]


def calculate_log_flow_reference_se(fit: Mapping[str, Any]) -> Any:
    """Log flow reference se from the single shared regression (ISO 9972 C.15)."""
    return fit["log_flow_reference_se"]


def calculate_flow_reference_ci_low(fit: Mapping[str, Any]) -> Any:
    """Flow reference ci low from the single shared regression (ISO 9972 C.16–C.17)."""
    return fit["flow_reference_ci_low"]


def calculate_flow_reference_ci_high(fit: Mapping[str, Any]) -> Any:
    """Flow reference ci high from the single shared regression (ISO 9972 C.16–C.17)."""
    return fit["flow_reference_ci_high"]


def _regression_columns(fit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_observations": calculate_n_observations(fit),
        "n_distinct_pressures": calculate_n_distinct_pressures(fit),
        "mean_log_pressure": calculate_mean_log_pressure(fit),
        "mean_log_flow": calculate_mean_log_flow(fit),
        "variance_log_pressure": calculate_variance_log_pressure(fit),
        "variance_log_flow": calculate_variance_log_flow(fit),
        "covariance_log_pressure_flow": calculate_covariance_log_pressure_flow(
            fit
        ),
        "n": calculate_n(fit),
        "log_c_env": calculate_log_c_env(fit),
        "c_env": calculate_c_env(fit),
        "r_squared": calculate_r_squared(fit),
        "rss": calculate_rss(fit),
        "degrees_of_freedom": calculate_degrees_of_freedom(fit),
        "s_n": calculate_s_n(fit),
        "s_log_c_env": calculate_s_log_c_env(fit),
        "cov_log_c_n": calculate_cov_log_c_n(fit),
        "t_critical": calculate_t_critical(fit),
        "n_ci_low": calculate_n_ci_low(fit),
        "n_ci_high": calculate_n_ci_high(fit),
        "c_env_ci_low": calculate_c_env_ci_low(fit),
        "c_env_ci_high": calculate_c_env_ci_high(fit),
        "log_flow_reference_se": calculate_log_flow_reference_se(fit),
        "flow_reference_ci_low": calculate_flow_reference_ci_low(fit),
        "flow_reference_ci_high": calculate_flow_reference_ci_high(fit),
    }


CONDITIONAL_COLUMNS = [
    "s_n",
    "s_log_c_env",
    "cov_log_c_n",
    "t_critical",
    "n_ci_low",
    "n_ci_high",
    "c_env_ci_low",
    "c_env_ci_high",
    "log_flow_reference_se",
    "flow_reference_ci_low",
    "flow_reference_ci_high",
]


def calculate_n_candidate_observations(group: pd.DataFrame) -> int:
    """Count candidate instrument observations (project diagnostic)."""
    return int(group["fit_candidate"].sum())


def calculate_n_usable_observations(group: pd.DataFrame) -> int:
    """Count usable log-space observations (project diagnostic)."""
    return int(group["eligible_for_fit"].sum())


def calculate_check_zero_before(group: pd.DataFrame) -> str:
    """Aggregate before-period baseline evidence (§5.3.3)."""
    return _baseline_check(group, "before")


def calculate_check_zero_after(group: pd.DataFrame) -> str:
    """Aggregate after-period baseline evidence (§5.3.3)."""
    return _baseline_check(group, "after")


def calculate_check_zero_offset(group: pd.DataFrame) -> str:
    """Aggregate sign-specific baseline limits (§5.3.3)."""
    return _check_summary(
        group[[f"baseline_{p}_check_sign_means" for p in ("before", "after")]]
        .fillna("unknown")
        .to_numpy()
        .ravel()
        .tolist()
    )


def calculate_check_environment_available(group: pd.DataFrame) -> str:
    """Availability of the density correction (§6.2, equations 3–4)."""
    return (
        "pass" if group["envelope_density_factor"].notna().any() else "unknown"
    )


def calculate_check_opening_covered() -> str:
    """Opening coverage cannot be inferred from labels (§5.3.3)."""
    return "unknown"


def calculate_check_manufacturer_flow_conditions() -> str:
    """Recorded flow conditions remain unverified (§6.2 equation 2)."""
    return "unknown"


def calculate_uncertainty_basis() -> str:
    """Conditional regression intervals exclude paired dependence (§8, Annex C)."""
    return "conditional OLS; paired instruments may be dependent"


def calculate_overall_uncertainty_status() -> str:
    """No invented instrument uncertainty (§8)."""
    return "unavailable: measurement uncertainty and paired-instrument dependence not quantified"


def calculate_check_zero_periods(row: Mapping[str, Any]) -> str:
    """Aggregate before/after evidence (§5.3.3)."""
    return _check_summary([row["check_zero_before"], row["check_zero_after"]])


def calculate_iso_status(row: Mapping[str, Any]) -> str:
    """Evidence-limited status; unverified field conditions prevent compliance claims."""
    return (
        "requirements not met"
        if any(v == "fail" for k, v in row.items() if k.startswith("check_"))
        else "incomplete evidence"
    )


def calculate_regression_status(row: Mapping[str, Any]) -> str:
    """Distinguish calculability and regression criteria (§5.3.4 and §6.2)."""
    if not isfinite(float(row["c_env"])):
        return "unavailable"
    if row["n_nominal_levels"] < 5:
        return "exploratory"
    if "fail" in (row["check_exponent"], row["check_r_squared"]):
        return "ISO regression criteria not met"
    if row["check_exponent"] == row["check_r_squared"] == "pass":
        return "ISO regression criteria met"
    return "undetermined"


def _curve_columns(
    group: pd.DataFrame, config_data: pd.DataFrame
) -> dict[str, Any]:
    row = {
        "n_candidate_observations": calculate_n_candidate_observations(group),
        "n_usable_observations": calculate_n_usable_observations(group),
        "check_zero_before": calculate_check_zero_before(group),
        "check_zero_after": calculate_check_zero_after(group),
        "check_zero_offset": calculate_check_zero_offset(group),
        "check_environment_available": calculate_check_environment_available(
            group
        ),
        "check_opening_covered": calculate_check_opening_covered(),
        "check_manufacturer_flow_conditions": calculate_check_manufacturer_flow_conditions(),
        "uncertainty_basis": calculate_uncertainty_basis(),
        "overall_uncertainty_status": calculate_overall_uncertainty_status(),
        "duplicate_timestamp_count": calculate_duplicate_timestamp_count(
            config_data
        ),
    }
    row["check_zero_periods"] = calculate_check_zero_periods(row)
    return row


def calculate_reference_pressure_pa(value: float) -> float:
    """Validate reference pressure (§6.2)."""
    if not isfinite(value) or value <= 0:
        raise ValueError("Reference pressure must be finite and positive")
    return value


def calculate_ela_pressure_pa(value: float) -> float:
    """Validate ela reference pressure (§6.3.5)."""
    if not isfinite(value) or value <= 0:
        raise ValueError("ELA reference pressure must be finite and positive")
    return value


def calculate_confidence(value: float) -> float:
    """Validate two-sided conditional confidence (Annex C)."""
    if not isfinite(value) or not 0 < value < 1:
        raise ValueError("Confidence must be strictly between zero and one")
    return value


from .metrics import (
    effective_leakage_area,
    leakage_rate,
    normalized_leakage,
    standard_coefficient,
)


def calculate_c_l(row: Mapping[str, Any], building: pd.Series) -> float:
    """Standard-condition coefficient (§6.2, equations 6–7)."""
    return float(
        standard_coefficient(
            row["c_env"],
            row["n"],
            row["mode"],
            float(building["rho_int"]),
            float(building["rho_ext"]),
            float(building["rho_ref"]),
        )
    )


def calculate_q_pr_m3h(row: Mapping[str, Any]) -> float:
    """Leakage at chosen reference pressure (§6.2, equation 8)."""
    return leakage_rate(row["c_l"], row["n"], row["reference_pressure_pa"])


def calculate_q50_m3h(row: Mapping[str, Any]) -> float:
    """Leakage at 50 Pa (§6.2, equation 8)."""
    return leakage_rate(row["c_l"], row["n"], 50.0)


def calculate_n_pr_h(row: Mapping[str, Any], building: pd.Series) -> float:
    """Air change at reference pressure (§6.3.2, equation 9)."""
    return float(_ratio(row["q_pr_m3h"], _number(building, "bldg_vol")))


def calculate_n50_h(row: Mapping[str, Any], building: pd.Series) -> float:
    """Air change at 50 Pa (§6.3.2, equation 9)."""
    return float(_ratio(row["q50_m3h"], _number(building, "bldg_vol")))


def calculate_q_envelope(row: Mapping[str, Any], building: pd.Series) -> float:
    """Leakage per envelope area (§6.3.3, equation 10)."""
    return float(_ratio(row["q_pr_m3h"], _number(building, "bldg_env_area")))


def calculate_q_floor(row: Mapping[str, Any], building: pd.Series) -> float:
    """Leakage per floor area (§6.3.4, equation 11)."""
    return float(_ratio(row["q_pr_m3h"], _number(building, "bldg_floor_area")))


def calculate_ela_pr_m2(row: Mapping[str, Any], building: pd.Series) -> float:
    """Effective leakage area at chosen pressure (§6.3.5, equation 12)."""
    return effective_leakage_area(
        row["c_l"],
        row["n"],
        float(building["rho_ref"]),
        row["ela_pressure_pa"],
    )


def calculate_ela10_m2(row: Mapping[str, Any], building: pd.Series) -> float:
    """Effective leakage area at 10 Pa (§6.3.5, equation 12)."""
    return effective_leakage_area(
        row["c_l"], row["n"], float(building["rho_ref"]), 10.0
    )


def calculate_ela_envelope(
    row: Mapping[str, Any], building: pd.Series
) -> float:
    """Effective leakage area per envelope area (§6.3.6, equation 13)."""
    return float(_ratio(row["ela_pr_m2"], _number(building, "bldg_env_area")))


def calculate_ela_floor(row: Mapping[str, Any], building: pd.Series) -> float:
    """Effective leakage area per floor area (§6.3.7, equation 14)."""
    return float(
        _ratio(row["ela_pr_m2"], _number(building, "bldg_floor_area"))
    )


def calculate_q_pr_conditional_ci_low(
    row: Mapping[str, Any], building: pd.Series
) -> float:
    """Lower standard-flow bound (conditional covariance extension of Annex C)."""
    return float(
        row["q_pr_m3h"] * np.exp(-_standard_half_interval(row, building))
    )


def calculate_q_pr_conditional_ci_high(
    row: Mapping[str, Any], building: pd.Series
) -> float:
    """Upper standard-flow bound (conditional covariance extension of Annex C)."""
    return float(
        row["q_pr_m3h"] * np.exp(_standard_half_interval(row, building))
    )


def _leakage_columns(
    source: Mapping[str, Any], building: pd.Series
) -> dict[str, Any]:
    row = dict(source)
    row["c_l"] = calculate_c_l(row, building)
    row["q_pr_m3h"] = calculate_q_pr_m3h(row)
    row["q50_m3h"] = calculate_q50_m3h(row)
    row["n_pr_h"] = calculate_n_pr_h(row, building)
    row["n50_h"] = calculate_n50_h(row, building)
    row["q_envelope"] = calculate_q_envelope(row, building)
    row["q_floor"] = calculate_q_floor(row, building)
    row["ela_pr_m2"] = calculate_ela_pr_m2(row, building)
    row["ela10_m2"] = calculate_ela10_m2(row, building)
    row["ela_envelope"] = calculate_ela_envelope(row, building)
    row["ela_floor"] = calculate_ela_floor(row, building)
    row["q_pr_conditional_ci_low"] = calculate_q_pr_conditional_ci_low(
        row, building
    )
    row["q_pr_conditional_ci_high"] = calculate_q_pr_conditional_ci_high(
        row, building
    )
    return row


def _mean_present(row: pd.Series, names: tuple[str, str]) -> float:
    values = pd.to_numeric(
        pd.Series([row.get(name) for name in names]), errors="coerce"
    ).dropna()
    return float(values.mean()) if len(values) else float("nan")


def _input_check(
    row: pd.Series, names: tuple[str, ...], minimum: float, maximum: float
) -> str:
    raw = [row.get(name) for name in names]
    present = [value for value in raw if pd.notna(value)]
    if not present:
        return "unknown"
    converted = pd.to_numeric(pd.Series(present), errors="coerce")
    if (
        converted.isna().any()
        or not np.isfinite(converted).all()
        or not converted.between(minimum, maximum).all()
    ):
        return "fail"
    return "pass"


def _geometry_check(row: pd.Series, key: str) -> str:
    number = pd.to_numeric(row.get(key), errors="coerce")
    return (
        "unknown"
        if pd.isna(number)
        else "pass"
        if np.isfinite(number) and number > 0
        else "fail"
    )
