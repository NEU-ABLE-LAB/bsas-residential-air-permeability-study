"""Three additive Pandera model families: buildings, measurements, curves."""

from datetime import datetime
from typing import ClassVar, Self

import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame, Series

from itba_infiltration_calcs.data._validation import inherited_field_options
from itba_infiltration_calcs.data.flow_outcomes import FLOW_OUTCOMES, NO_ERROR
from itba_infiltration_calcs.data.gsheets.data import FAN_RANGES
from itba_infiltration_calcs.data.gsheets.metadata import TestMetadata


class EnvironmentCalculationInputs(TestMetadata):
    """Physical constraints applied when calculating, not when caching sources.

    See also:
        * [itba_infiltration_calcs.data.gsheets.metadata.TestMetadata][]
    """

    test_start_int_temp: Series[float] = pa.Field(
        gt=-273.15, lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_start_int_temp"),
    )

    test_end_int_temp: Series[float] = pa.Field(
        gt=-273.15, lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_end_int_temp"),
    )

    test_start_ext_temp: Series[float] = pa.Field(
        gt=-273.15, lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_start_ext_temp"),
    )

    test_end_ext_temp: Series[float] = pa.Field(
        gt=-273.15, lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_end_ext_temp"),
    )

    test_start_int_rh: Series[float] = pa.Field(
        ge=0, le=100,
        **inherited_field_options(TestMetadata, "test_start_int_rh"),
    )

    test_end_int_rh: Series[float] = pa.Field(
        ge=0, le=100,
        **inherited_field_options(TestMetadata, "test_end_int_rh"),
    )

    test_start_ext_rh: Series[float] = pa.Field(
        ge=0, le=100,
        **inherited_field_options(TestMetadata, "test_start_ext_rh"),
    )

    test_end_ext_rh: Series[float] = pa.Field(
        ge=0, le=100,
        **inherited_field_options(TestMetadata, "test_end_ext_rh"),
    )

    test_start_air_pressure: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_start_air_pressure"),
    )

    test_end_air_pressure: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_end_air_pressure"),
    )

    bldg_vol: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(TestMetadata, "bldg_vol"),
    )

    bldg_env_area: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(TestMetadata, "bldg_env_area"),
    )

    bldg_floor_area: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(TestMetadata, "bldg_floor_area"),
    )

    bldg_height: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        **inherited_field_options(TestMetadata, "bldg_height"),
    )

    test_start_ext_wind_speed: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_start_ext_wind_speed"),
    )

    test_end_ext_wind_speed: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        **inherited_field_options(TestMetadata, "test_end_ext_wind_speed"),
    )


class BuildingEnvironment(EnvironmentCalculationInputs):
    """Building inputs plus representative environmental conditions.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.EnvironmentCalculationInputs][]
    """

    id: Series[pd.StringDtype] = pa.Field(
        **inherited_field_options(TestMetadata, "id")
    )

    @pa.dataframe_check
    @classmethod
    def unique_configurations(cls, frame: pd.DataFrame) -> bool:
        return not frame[["id", "bldg_config"]].duplicated().any()

    @classmethod
    def empty(cls, *args: object) -> DataFrame[Self]:
        """Retain the metadata ID index in empty building-stage frames."""
        return cls.validate(
            super().empty(*args).set_index(["id", "bldg_config"], drop=False)
        )

    @pa.dataframe_check
    @classmethod
    def consistent_vapour_pressure(cls, frame: pd.DataFrame) -> pd.Series:
        valid = pd.Series(True, index=frame.index)
        for side in ("int", "ext"):
            vapor = frame[f"vapor_pressure_{side}_pa"]
            valid &= vapor.isna() | vapor.lt(frame["barometric_pressure_pa"])
            valid &= frame[f"temp_{side}_k"].isna() | frame[f"rho_{side}"].notna()
        return valid

    rho_int: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Indoor air density (ISO 9972 Annex B, B.1–B.3)",
        metadata={"unit": "kg/m³", "symbol": "$\\rho_{int}$", "iso": "B.1"},
        title="Rho Int",
    )
    rho_ext: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Outdoor air density (ISO 9972 Annex B, B.1–B.3)",
        metadata={"unit": "kg/m³", "symbol": "$\\rho_e$", "iso": "B.1"},
        title="Rho Ext",
    )
    rho_ref: Series[float] = pa.Field(
        lt=float("inf"),
        gt=0,
        description="Air density at standard conditions (ISO 9972 §6.2 and Annex B)",
        metadata={"unit": "kg/m³", "symbol": "$\\rho_0$"},
        title="Rho Ref",
    )
    temp_int_k: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Mean indoor absolute temperature",
        metadata={"unit": "K", "symbol": "$T_{int}$"},
        title="Temp Int K",
    )
    temp_ext_k: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Mean outdoor absolute temperature",
        metadata={"unit": "K", "symbol": "$T_e$"},
        title="Temp Ext K",
    )
    stack_indicator_km: Series[float] = pa.Field(
        ge=0, lt=float("inf"),
        nullable=True,
        description="Absolute indoor-outdoor temperature difference times building height (ISO 9972 §5.1.1, note 2)",
        metadata={"unit": "K·m"},
        title="Stack Indicator Km",
    )
    saturation_vapor_pressure_int_pa: Series[float] = pa.Field(
        ge=0, lt=float("inf"),
        nullable=True,
        description="Indoor saturation vapour pressure (ISO 9972 Annex B, B.3)",
        metadata={"unit": "Pa", "symbol": "$p_{vs}$"},
        title="Saturation Vapor Pressure Int Pa",
    )
    saturation_vapor_pressure_ext_pa: Series[float] = pa.Field(
        ge=0, lt=float("inf"),
        nullable=True,
        description="Outdoor saturation vapour pressure (ISO 9972 Annex B, B.3)",
        metadata={"unit": "Pa", "symbol": "$p_{vs}$"},
        title="Saturation Vapor Pressure Ext Pa",
    )
    vapor_pressure_int_pa: Series[float] = pa.Field(
        ge=0, lt=float("inf"),
        nullable=True,
        description="Indoor partial water vapour pressure (ISO 9972 Annex B, B.2)",
        metadata={"unit": "Pa", "symbol": "$p_v$"},
        title="Vapor Pressure Int Pa",
    )
    vapor_pressure_ext_pa: Series[float] = pa.Field(
        ge=0, lt=float("inf"),
        nullable=True,
        description="Outdoor partial water vapour pressure (ISO 9972 Annex B, B.2)",
        metadata={"unit": "Pa", "symbol": "$p_v$"},
        title="Vapor Pressure Ext Pa",
    )
    rh_int_percent: Series[float] = pa.Field(
        ge=0, le=100,
        nullable=True,
        description="Mean indoor relative humidity",
        metadata={"unit": "%", "symbol": "$\\phi$"},
        title="Rh Int Percent",
    )
    rh_ext_percent: Series[float] = pa.Field(
        ge=0, le=100,
        nullable=True,
        description="Mean outdoor relative humidity",
        metadata={"unit": "%", "symbol": "$\\phi$"},
        title="Rh Ext Percent",
    )
    barometric_pressure_pa: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Mean uncorrected local barometric pressure",
        metadata={"unit": "Pa", "symbol": "$p_{bar}$"},
        title="Barometric Pressure Pa",
    )
    temp_diff_k: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Temp Diff K",
        description="Mean indoor minus outdoor temperature (project convention)",
        metadata={"unit": "K"},
    )
    environment_assumptions: Series[str] = pa.Field(
        nullable=False,
        title="Environment Assumptions",
        description="Assumptions used for missing environmental inputs (ISO 9972 §6.2; project averaging convention)",
    )


class BuildingChecks(BuildingEnvironment):
    """Environmental calculations plus building-level evidence checks.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.BuildingEnvironment][]
    """

    check_density_int: Series[str] = pa.Field(
        isin=["pass", "fail", "unknown"],
        title="Indoor density check",
        description="Indoor density availability and physical consistency (Annex B)",
    )
    check_density_ext: Series[str] = pa.Field(
        isin=["pass", "fail", "unknown"],
        title="Outdoor density check",
        description="Outdoor density availability and physical consistency (Annex B)",
    )
    density_int_issue: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Indoor density issue",
        description="Reason indoor density is unavailable; recorded units are preserved",
    )
    density_ext_issue: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Outdoor density issue",
        description="Reason outdoor density is unavailable; recorded units are preserved",
    )

    n_measurements: Series[int] = pa.Field(
        nullable=False,
        title="N Measurements",
        description="Number of source rows (project diagnostic)",
        ge=0,
    )
    n_configurations: Series[int] = pa.Field(
        nullable=False,
        title="N Configurations",
        description="Number of configurations including missing (project diagnostic)",
        ge=0,
    )
    duplicate_timestamp_count: Series[int] = pa.Field(
        nullable=False,
        title="Duplicate Timestamp Count",
        description="Repeated source timestamps (project diagnostic)",
        ge=0,
    )
    check_volume: Series[str] = pa.Field(
        nullable=False,
        title="Check Volume",
        description="Availability or validity of volume (ISO 9972 §6.1.1)",
    )
    check_envelope_area: Series[str] = pa.Field(
        nullable=False,
        title="Check Envelope Area",
        description="Availability or validity of envelope area (ISO 9972 §6.1.2)",
    )
    check_floor_area: Series[str] = pa.Field(
        nullable=False,
        title="Check Floor Area",
        description="Availability or validity of floor area (ISO 9972 §6.1.3)",
    )
    check_height: Series[str] = pa.Field(
        nullable=False,
        title="Check Height",
        description="Availability or validity of height (ISO 9972 §5.1.1)",
    )
    check_temperature: Series[str] = pa.Field(
        nullable=False,
        title="Check Temperature",
        description="Availability or validity of temperature (ISO 9972 §5.3.2)",
    )
    check_humidity: Series[str] = pa.Field(
        nullable=False,
        title="Check Humidity",
        description="Availability or validity of humidity (ISO 9972 Annex B)",
    )
    check_barometric_pressure: Series[str] = pa.Field(
        nullable=False,
        title="Check Barometric Pressure",
        description="Availability or validity of barometric pressure (ISO 9972 §6.2)",
    )
    check_test_times: Series[str] = pa.Field(
        nullable=False,
        title="Check Test Times",
        description="Availability or validity of test times (ISO 9972 §7)",
    )
    check_measurements_present: Series[str] = pa.Field(
        nullable=False,
        title="Check Measurements Present",
        description="Availability or validity of measurements present (ISO 9972 §7)",
    )
    check_stack_conditions: Series[str] = pa.Field(
        nullable=False,
        title="Check Stack Conditions",
        description="Availability or validity of stack conditions (ISO 9972 §5.1.1, note 2)",
    )
    check_wind_conditions: Series[str] = pa.Field(
        nullable=False,
        title="Check Wind Conditions",
        description="Availability or validity of wind conditions (ISO 9972 §5.1.1, note 3)",
    )
    test_method: Series[str] = pa.Field(
        nullable=False,
        title="Test Method",
        description="Recorded test-method assumption (ISO 9972 §5.2.1)",
    )
    report_omissions: Series[str] = pa.Field(
        nullable=False,
        title="Report Omissions",
        description="Report evidence requiring review (ISO 9972 §7)",
    )


class InstrumentMeasurement(pa.DataFrameModel):
    """One row per observed instrument, including baselines and missing inputs."""

    @pa.dataframe_check
    @classmethod
    def successful_flow_available(cls, frame: pd.DataFrame) -> pd.Series:
        return frame["error_message"].ne(NO_ERROR) | frame["flow_cfm"].notna()

    @pa.dataframe_check
    @classmethod
    def shared_source_context(cls, frame: pd.DataFrame) -> bool:
        """Paired instruments must describe the same original observation."""
        return all(
            frame.groupby("row_number", sort=False)[column]
            .nunique(dropna=False).eq(1).all()
            for column in (
                "ts", "target_pr", "bldg_config", "fan_range_real", "dm32_flow"
            )
        )

    ts: Series[datetime] = pa.Field(description="Measurement time", title="Ts")
    row_number: Series[int] = pa.Field(
        ge=0, description="Zero-based source row position", title="Row Number"
    )
    instrument: Series[str] = pa.Field(
        isin=["dm32", "testo"],
        description="Instrument supplying the flow",
        title="Instrument",
    )
    target_pr: Series[pd.StringDtype] = pa.Field(
        nullable=True, description="Target pressure label", title="Target Pr"
    )
    bldg_config: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        description="Building configuration",
        title="Bldg Config",
    )
    fan_range_real: Series[pd.CategoricalDtype] = pa.Field(
        nullable=True,
        dtype_kwargs={"categories": FAN_RANGES, "ordered": False},
        description="Installed fan ring for input diagnostics",
        title="Fan Range Real",
    )
    pressure_raw_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Building pressure read by this instrument before fallback",
        metadata={"unit": "Pa"},
        title="Pressure Raw Pa",
    )
    fan_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Fan pressure",
        description="Testo port-B reading or reconstructed DM32 port-B pressure",
        metadata={"unit": "Pa"},
    )
    pressure_measured_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Building pressure selected for this instrument",
        metadata={"unit": "Pa"},
        title="Pressure Measured Pa",
    )
    pressure_source: Series[str] = pa.Field(
        isin=["dm32_pr_a", "testo_pr_a"],
        description="Source column supplying the building pressure",
        title="Pressure Source",
    )
    dm32_flow: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Raw DM32 flow used to identify near-zero baseline candidates",
        metadata={"unit": "CFM"},
        title="Dm32 Flow",
    )
    flow_cfm: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Calculated flow from this instrument",
        metadata={"unit": "CFM"},
        title="Flow Cfm",
    )
    error_message: Series[pd.CategoricalDtype] = pa.Field(
        dtype_kwargs={"categories": FLOW_OUTCOMES, "ordered": False},
        description="No error or Not applicable (missing inputs or skipped)",
        title="Calculation outcome",
    )
    error_detail: Series[pd.StringDtype] = pa.Field(
        isin=[None],
        nullable=True,
        description="Compatibility column; always null in validated results",
        title="Error detail",
    )

    class Config:
        strict = False
        coerce = False
        unique: ClassVar[list[str]] = ["row_number", "instrument"]


class CheckedMeasurements(InstrumentMeasurement):
    """All instrument rows with input checks and pressure-level provenance.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.InstrumentMeasurement][]
    """

    check_pressure: Series[str] = pa.Field(
        description="Pressure availability and validity",
        title="Check Pressure",
    )
    check_flow: Series[str] = pa.Field(
        description="Flow availability and validity", title="Check Flow"
    )
    check_fan_ring: Series[str] = pa.Field(
        description="Fan ring availability and validity",
        title="Check Fan Ring",
    )
    labelled_zero_candidate: Series[bool] = pa.Field(
        description="Baseline indicated by the target label",
        title="Labelled Zero Candidate",
    )
    near_zero_candidate: Series[bool] = pa.Field(
        description="Baseline candidate from near-zero readings",
        title="Near Zero Candidate",
    )
    duplicate_timestamp: Series[bool] = pa.Field(
        description="Whether the timestamp is repeated",
        title="Duplicate Timestamp",
    )
    pressure_sign_disagreement: Series[bool] = pa.Field(
        description="Whether DM32 and Testo pressures have opposite signs",
        title="Pressure Sign Disagreement",
    )
    mode: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Mode",
        description="Pressure direction from signed measured pressure (ISO 9972 §6.2)",
        isin=["pressurization", "depressurization"],
    )
    nominal_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Pressure level parsed or inferred for grouping",
        metadata={"unit": "Pa"},
        title="Nominal Pressure Pa",
    )
    nominal_pressure_source: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Nominal Pressure Source",
        description="Basis of the nominal pressure level (project convention)",
    )
    flow_measured_m3h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Flow Measured M3H",
        description="Instrument flow converted from CFM to m³/h (unit conversion; manufacturer conditions required by ISO 9972 §6.2 equation 2)",
        metadata={"unit": "m³/h", "symbol": "$q_m$"},
    )
    testo_minus_dm32_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Testo minus DM32 measured pressure",
        metadata={"unit": "Pa"},
        title="Testo Minus Dm32 Pressure Pa",
    )
    testo_minus_dm32_flow_cfm: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Testo minus corrected DM32 flow",
        metadata={"unit": "CFM"},
        title="Testo Minus Dm32 Flow Cfm",
    )
    relative_flow_difference: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Flow difference divided by corrected DM32 flow",
        title="Relative Flow Difference",
    )

    class Config:
        coerce = False


class CorrectedMeasurements(CheckedMeasurements):
    """All rows plus source-specific baselines and ISO pressure/flow corrections.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.CheckedMeasurements][]
    """

    pressure_induced_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Baseline-corrected pressure (ISO 9972 §6.2, equation 1)",
        metadata={"unit": "Pa", "symbol": "$\\Delta p$", "iso": "1"},
        title="Pressure Induced Pa",
    )
    pressure_abs_pa: Series[float] = pa.Field(
        ge=0, lt=float("inf"),
        nullable=True,
        description="Magnitude of induced pressure (ISO 9972 §6.2, equation 1)",
        metadata={"unit": "Pa", "symbol": "$|\\Delta p|$"},
        title="Pressure Abs Pa",
    )
    flow_envelope_m3h: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Density-corrected envelope flow (ISO 9972 §6.2, equations 3–4)",
        metadata={"unit": "m³/h", "symbol": "$q_{env}$", "iso": "3, 4"},
        title="Flow Envelope M3H",
    )
    envelope_density_factor: Series[float] = pa.Field(
        gt=0, lt=float("inf"),
        nullable=True,
        description="Density ratio used for envelope flow (ISO 9972 §6.2, equations 3–4)",
        title="Envelope Density Factor",
    )
    log_pressure: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Logarithm of induced pressure magnitude (ISO 9972 Annex C)",
        title="Log Pressure",
    )
    log_flow: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Logarithm of envelope flow (ISO 9972 Annex C)",
        title="Log Flow",
    )
    baseline_before_sample_count: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Sample Count",
        description="Before baseline sample count (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_duration_s: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Duration S",
        description="Before baseline duration s (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "s"},
    )
    baseline_before_mean_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Mean Pa",
        description="Before baseline mean pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_before_mean_positive_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Mean Positive Pa",
        description="Before baseline mean positive pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_before_mean_negative_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Mean Negative Pa",
        description="Before baseline mean negative pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_before_std_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Std Pa",
        description="Before baseline std pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_before_start_row_number: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before Start Row Number",
        description="Before baseline start row number (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_end_row_number: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Before End Row Number",
        description="Before baseline end row number (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_start_ts: Series[datetime] = pa.Field(
        nullable=True,
        title="Baseline Before Start Ts",
        description="Before baseline start ts (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_end_ts: Series[datetime] = pa.Field(
        nullable=True,
        title="Baseline Before End Ts",
        description="Before baseline end ts (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_candidate_basis: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline Before Candidate Basis",
        description="Before baseline candidate basis (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_check_count: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline Before Check Count",
        description="Before baseline check count (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_check_duration: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline Before Check Duration",
        description="Before baseline check duration (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_check_sign_means: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline Before Check Sign Means",
        description="Before baseline check sign means (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_before_check_opening_covered: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline Before Check Opening Covered",
        description="Before baseline check opening covered (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_sample_count: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Sample Count",
        description="After baseline sample count (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_duration_s: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Duration S",
        description="After baseline duration s (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "s"},
    )
    baseline_after_mean_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Mean Pa",
        description="After baseline mean pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_after_mean_positive_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Mean Positive Pa",
        description="After baseline mean positive pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_after_mean_negative_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Mean Negative Pa",
        description="After baseline mean negative pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_after_std_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Std Pa",
        description="After baseline std pa (ISO 9972 §5.3.3; block selection is a project convention)",
        metadata={"unit": "Pa"},
    )
    baseline_after_start_row_number: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After Start Row Number",
        description="After baseline start row number (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_end_row_number: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline After End Row Number",
        description="After baseline end row number (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_start_ts: Series[datetime] = pa.Field(
        nullable=True,
        title="Baseline After Start Ts",
        description="After baseline start ts (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_end_ts: Series[datetime] = pa.Field(
        nullable=True,
        title="Baseline After End Ts",
        description="After baseline end ts (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_candidate_basis: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline After Candidate Basis",
        description="After baseline candidate basis (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_check_count: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline After Check Count",
        description="After baseline check count (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_check_duration: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline After Check Duration",
        description="After baseline check duration (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_check_sign_means: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline After Check Sign Means",
        description="After baseline check sign means (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_after_check_opening_covered: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline After Check Opening Covered",
        description="After baseline check opening covered (ISO 9972 §5.3.3; block selection is a project convention)",
    )
    baseline_offset_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Offset Pa",
        description="Applied zero-flow offset (ISO 9972 §6.2, equation 1; missing-period fallback is provisional)",
        metadata={"unit": "Pa", "symbol": "$\\Delta p_0$"},
    )
    baseline_drift_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Baseline Drift Pa",
        description="After minus before baseline mean (project diagnostic)",
        metadata={"unit": "Pa"},
    )
    baseline_assumption: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Baseline Assumption",
        description="Evidence and assumptions for the baseline offset (ISO 9972 §5.3.3 and §6.2)",
    )
    manufacturer_flow_conditions: Series[str] = pa.Field(
        nullable=False,
        title="Manufacturer Flow Conditions",
        description="Manufacturer flow reference conditions remain unverified (ISO 9972 §6.2, equation 2)",
    )
    flow_at_level_std_m3h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Flow At Level Std M3H",
        description="Flow standard deviation at nominal level and instrument (project diagnostic)",
        metadata={"unit": "m³/h"},
    )
    fit_candidate: Series[bool] = pa.Field(
        nullable=False,
        title="Fit Candidate",
        description="Finite nonbaseline pressure/flow observation (project fit selection)",
    )
    eligible_for_fit: Series[bool] = pa.Field(
        nullable=False,
        title="Eligible For Fit",
        description="Observation has valid positive log-space fit inputs (project fit selection)",
    )
    fit_exclusion_reason: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Fit Exclusion Reason",
        description="Reason the observation is excluded from regression (project diagnostic)",
    )


class FittedMeasurements(CorrectedMeasurements):
    """Corrected rows with predictions and residuals from the pooled fits.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.CorrectedMeasurements][]
    """

    fit_diagnostic_reason: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Fit diagnostic reason",
        description="Final observation exclusion reason, including an unavailable curve fit",
    )

    predicted_flow_m3h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Fitted envelope flow (ISO 9972 §6.2, equation 5)",
        metadata={"unit": "m³/h", "symbol": "$q_{env}$"},
        title="Predicted Flow M3H",
    )
    log_residual: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Log Residual",
        description="Observed minus predicted log flow (ISO 9972 Annex C, equation C.1)",
    )
    relative_flow_residual: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Relative Flow Residual",
        description="Observed minus predicted flow divided by predicted flow (project diagnostic)",
    )
    used_in_fit: Series[bool] = pa.Field(
        nullable=False,
        title="Used In Fit",
        description="Observation participated in a calculable regression (project diagnostic)",
    )


class CurveGroups(pa.DataFrameModel):
    """One pooled instrument dataset per configuration and pressure direction."""

    bldg_config: Series[pd.StringDtype] = pa.Field(
        nullable=True,
        title="Bldg Config",
        description="Building configuration; missing configurations stay distinct",
    )
    mode: Series[str] = pa.Field(
        nullable=False,
        title="Mode",
        description="Pressure direction (ISO 9972 §6.2)",
        isin=["pressurization", "depressurization"],
    )
    n_candidate_observations: Series[int] = pa.Field(
        nullable=False,
        title="N Candidate Observations",
        description="N candidate observations (project diagnostic)",
        ge=0,
    )
    n_usable_observations: Series[int] = pa.Field(
        nullable=False,
        title="N Usable Observations",
        description="N usable observations (project diagnostic)",
        ge=0,
    )
    duplicate_timestamp_count: Series[int] = pa.Field(
        nullable=False,
        title="Duplicate Timestamp Count",
        description="Duplicate timestamp count (project diagnostic)",
        ge=0,
    )
    n_nominal_levels: Series[int] = pa.Field(
        nullable=False,
        title="N Nominal Levels",
        description="N nominal levels (project diagnostic)",
        ge=0,
    )
    min_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Min Pressure Pa",
        description="Min pressure pa (ISO 9972 §5.3.4)",
        metadata={"unit": "Pa"},
    )
    max_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Max Pressure Pa",
        description="Max pressure pa (ISO 9972 §5.3.4)",
        metadata={"unit": "Pa"},
    )
    min_required_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Min Required Pressure Pa",
        description="Min required pressure pa (ISO 9972 §5.3.4)",
        metadata={"unit": "Pa"},
    )
    min_pressure_deviation_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Min Pressure Deviation Pa",
        description="Min pressure deviation pa (ISO 9972 §5.3.4)",
        metadata={"unit": "Pa"},
    )
    max_nominal_gap_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Max Nominal Gap Pa",
        description="Max nominal gap pa (ISO 9972 §5.3.4)",
        metadata={"unit": "Pa"},
    )
    nominal_gap_range_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Nominal Gap Range Pa",
        description="Nominal gap range pa (ISO 9972 §5.3.4)",
        metadata={"unit": "Pa"},
    )
    check_min_fit_levels: Series[str] = pa.Field(
        nullable=False,
        title="Check Min Fit Levels",
        description="Min fit levels evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_iso_min_levels: Series[str] = pa.Field(
        nullable=False,
        title="Check Iso Min Levels",
        description="Iso min levels evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_pressure_spacing: Series[str] = pa.Field(
        nullable=False,
        title="Check Pressure Spacing",
        description="Pressure spacing evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_min_pressure: Series[str] = pa.Field(
        nullable=False,
        title="Check Min Pressure",
        description="Min pressure evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_max_pressure: Series[str] = pa.Field(
        nullable=False,
        title="Check Max Pressure",
        description="Max pressure evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_zero_periods: Series[str] = pa.Field(
        nullable=False,
        title="Check Zero Periods",
        description="Zero periods evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_zero_before: Series[str] = pa.Field(
        nullable=False,
        title="Check Zero Before",
        description="Zero before evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_zero_after: Series[str] = pa.Field(
        nullable=False,
        title="Check Zero After",
        description="Zero after evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_zero_offset: Series[str] = pa.Field(
        nullable=False,
        title="Check Zero Offset",
        description="Zero offset evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_opening_covered: Series[str] = pa.Field(
        nullable=False,
        title="Check Opening Covered",
        description="Opening covered evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_manufacturer_flow_conditions: Series[str] = pa.Field(
        nullable=False,
        title="Check Manufacturer Flow Conditions",
        description="Manufacturer flow conditions evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )
    check_environment_available: Series[str] = pa.Field(
        nullable=False,
        title="Check Environment Available",
        description="Environment available evidence (ISO 9972 §§5.3.3–5.3.4 and §6.2)",
    )

    class Config:
        strict = False
        coerce = True
        unique: ClassVar[list[str]] = ["bldg_config", "mode"]


class FitResults(CurveGroups):
    """Regression parameters, checks, and conditional uncertainty.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.CurveGroups][]
    """

    mean_log_pressure: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Mean log pressure (ISO 9972 Annex C, equation C.2)",
        title="Mean Log Pressure",
    )
    mean_log_flow: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Mean log flow (ISO 9972 Annex C, equation C.3)",
        title="Mean Log Flow",
    )
    variance_log_pressure: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Sample variance of log pressure (ISO 9972 Annex C, equation C.4)",
        title="Variance Log Pressure",
    )
    variance_log_flow: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Sample variance of log flow (ISO 9972 Annex C, equation C.5)",
        title="Variance Log Flow",
    )
    covariance_log_pressure_flow: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Sample covariance of log pressure and log flow (ISO 9972 Annex C, equation C.6)",
        title="Covariance Log Pressure Flow",
    )
    log_c_env: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Log envelope coefficient (ISO 9972 Annex C, equation C.8)",
        title="Log C Env",
    )
    r_squared: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Coefficient of determination for the log-log fit (ISO 9972 §6.2)",
        metadata={"symbol": "$r^2$"},
        title="R Squared",
    )
    s_n: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Standard error of the exponent (ISO 9972 Annex C, equation C.10)",
        metadata={"symbol": "$s_n$"},
        title="S N",
    )
    s_log_c_env: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Standard error of the log coefficient (ISO 9972 Annex C, equation C.11)",
        title="S Log C Env",
    )
    t_critical: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Two-sided Student t critical value (ISO 9972 Annex C, table C.1)",
        title="T Critical",
    )
    n_ci_low: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Lower conditional confidence limit for the exponent (ISO 9972 Annex C, equation C.13)",
        title="N Ci Low",
    )
    n_ci_high: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Upper conditional confidence limit for the exponent (ISO 9972 Annex C, equation C.13)",
        title="N Ci High",
    )
    c_env_ci_low: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Lower conditional confidence limit for the envelope coefficient (ISO 9972 Annex C, equations C.12 and C.14)",
        title="C Env Ci Low",
    )
    c_env_ci_high: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Upper conditional confidence limit for the envelope coefficient (ISO 9972 Annex C, equations C.12 and C.14)",
        title="C Env Ci High",
    )
    log_flow_reference_se: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Standard error of fitted log flow at reference pressure (ISO 9972 Annex C, equation C.15)",
        title="Log Flow Reference Se",
    )
    flow_reference_ci_low: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Lower conditional mean envelope-flow limit (ISO 9972 Annex C, equations C.16–C.17)",
        metadata={"unit": "m³/h"},
        title="Flow Reference Ci Low",
    )
    flow_reference_ci_high: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Upper conditional mean envelope-flow limit (ISO 9972 Annex C, equations C.16–C.17)",
        metadata={"unit": "m³/h"},
        title="Flow Reference Ci High",
    )
    c_env: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Envelope air flow coefficient (ISO 9972 §6.2, equation 5 and Annex C)",
        metadata={"unit": "m³/(h·Paⁿ)", "symbol": "$C_{env}$", "iso": "5"},
        title="C Env",
    )
    n: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Air flow exponent (ISO 9972 §6.2, equation 5 and Annex C)",
        metadata={"symbol": "$n$", "iso": "5"},
        title="N",
    )
    iso_status: Series[str] = pa.Field(
        description="Overall evidence-limited test status", title="Iso Status"
    )
    n_observations: Series[int] = pa.Field(
        nullable=False,
        title="N Observations",
        description="N observations (project diagnostic)",
        ge=0,
    )
    n_distinct_pressures: Series[int] = pa.Field(
        nullable=False,
        title="N Distinct Pressures",
        description="N distinct pressures (project diagnostic)",
        ge=0,
    )
    degrees_of_freedom: Series[int] = pa.Field(
        nullable=False,
        title="Degrees Of Freedom",
        description="Degrees of freedom (project diagnostic)",
        ge=0,
    )
    rss: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Rss",
        description="Rss (conditional OLS extension of ISO 9972 Annex C)",
    )
    cov_log_c_n: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Cov Log C N",
        description="Cov log c n (conditional OLS extension of ISO 9972 Annex C)",
    )
    check_exponent: Series[str] = pa.Field(
        nullable=False,
        title="Check Exponent",
        description="Regression exponent criterion (ISO 9972 §6.2)",
    )
    check_r_squared: Series[str] = pa.Field(
        nullable=False,
        title="Check R Squared",
        description="Regression r_squared criterion (ISO 9972 §6.2)",
    )
    regression_status: Series[str] = pa.Field(
        nullable=False,
        title="Regression Status",
        description="Regression status (ISO 9972 §8; conditional OLS does not quantify measurement uncertainty)",
    )
    uncertainty_basis: Series[str] = pa.Field(
        nullable=False,
        title="Uncertainty Basis",
        description="Uncertainty basis (ISO 9972 §8; conditional OLS does not quantify measurement uncertainty)",
    )
    overall_uncertainty_status: Series[str] = pa.Field(
        nullable=False,
        title="Overall Uncertainty Status",
        description="Overall uncertainty status (ISO 9972 §8; conditional OLS does not quantify measurement uncertainty)",
    )
    reference_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=False,
        title="Reference Pressure Pa",
        description="Reference pressure used for fitted-mean intervals (ISO 9972 §6.2)",
        metadata={"unit": "Pa"},
    )
    confidence: Series[float] = pa.Field(
        nullable=False,
        title="Confidence",
        description="Conditional two-sided OLS confidence level (ISO 9972 Annex C)",
        gt=0,
        lt=1,
    )


class LeakageResults(FitResults):
    """Fitted curves plus standard-condition leakage metrics.

    See also:
        * [itba_infiltration_calcs.data.iso9972.models.FitResults][]
    """

    c_l: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Standard-condition air leakage coefficient (ISO 9972 §6.2, equations 6–7)",
        metadata={"unit": "m³/(h·Paⁿ)", "symbol": "$C_L$", "iso": "6, 7"},
        title="C L",
    )
    q_pr_m3h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Air leakage rate at the chosen reference pressure (ISO 9972 §6.2, equation 8)",
        metadata={"unit": "m³/h", "symbol": "$q_{pr}$"},
        title="Q Pr M3H",
    )
    q50_m3h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Air leakage rate at 50 Pa (ISO 9972 §6.2, equation 8)",
        metadata={"unit": "m³/h", "symbol": "$q_{50}$"},
        title="Q50 M3H",
    )
    n_pr_h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Air change rate at the reference pressure (ISO 9972 §6.3.2, equation 9)",
        metadata={"unit": "h⁻¹", "symbol": "$n_{pr}$"},
        title="N Pr H",
    )
    n50_h: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Air change rate at 50 Pa (ISO 9972 §6.3.2, equation 9)",
        metadata={"unit": "h⁻¹", "symbol": "$n_{50}$"},
        title="N50 H",
    )
    q_envelope: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Leakage rate per envelope area (ISO 9972 §6.3.3, equation 10)",
        metadata={"unit": "m³/(h·m²)", "symbol": "$q_{Epr}$"},
        title="Q Envelope",
    )
    q_floor: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Leakage rate per floor area (ISO 9972 §6.3.4, equation 11)",
        metadata={"unit": "m³/(h·m²)", "symbol": "$q_{Fpr}$"},
        title="Q Floor",
    )
    ela_pr_m2: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Effective leakage area at the chosen ELA pressure (ISO 9972 §6.3.5, equation 12)",
        metadata={"unit": "m²", "symbol": "$ELA_{pr}$"},
        title="Ela Pr M2",
    )
    ela10_m2: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Effective leakage area at 10 Pa (ISO 9972 §6.3.5, equation 12)",
        metadata={"unit": "m²", "symbol": "$ELA_{10}$"},
        title="Ela10 M2",
    )
    ela_envelope: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Effective leakage area per envelope area (ISO 9972 §6.3.6, equation 13)",
        metadata={"unit": "m²/m²", "symbol": "$ELA_{Epr}$"},
        title="Ela Envelope",
    )
    ela_floor: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        description="Effective leakage area per floor area (ISO 9972 §6.3.7, equation 14)",
        metadata={"unit": "m²/m²", "symbol": "$ELA_{Fpr}$"},
        title="Ela Floor",
    )
    q_pr_conditional_ci_low: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Q Pr Conditional Ci Low",
        description="Standard-condition mean-flow confidence bound (covariance propagation extending ISO 9972 Annex C; density treated as fixed)",
        metadata={"unit": "m³/h"},
    )
    q_pr_conditional_ci_high: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=True,
        title="Q Pr Conditional Ci High",
        description="Standard-condition mean-flow confidence bound (covariance propagation extending ISO 9972 Annex C; density treated as fixed)",
        metadata={"unit": "m³/h"},
    )
    ela_pressure_pa: Series[float] = pa.Field(
        gt=-float("inf"), lt=float("inf"),
        nullable=False,
        title="Ela Pressure Pa",
        description="Reference pressure for effective leakage area (ISO 9972 §6.3.5)",
        metadata={"unit": "Pa"},
    )
