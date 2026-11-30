"""Physical input constraints belong to the calculation-stage schemas."""

from datetime import datetime

import pandas as pd
import pytest
from pandera.errors import SchemaError

from itba_infiltration_calcs.data.iso9972.analysis import (
    calculate_iso_building_environment,
    calculate_iso_buildings,
    check_iso_measurements,
    correct_iso_measurements,
)
from itba_infiltration_calcs.data.iso9972.models import (
    BuildingEnvironment,
    InstrumentMeasurement,
)


@pytest.mark.parametrize("field,value", [
    ("test_start_int_temp", -273.15),
    ("test_end_ext_temp", float("inf")),
    ("test_start_int_rh", -1.0),
    ("test_end_ext_rh", 101.0),
    ("test_start_air_pressure", 0.0),
    ("test_end_air_pressure", float("inf")),
    ("bldg_vol", -1.0),
    ("bldg_env_area", 0.0),
    ("bldg_floor_area", float("inf")),
    ("bldg_height", -1.0),
])
def test_invalid_environment_is_rejected_at_calculation(metadata_frame, field, value):
    # Raw metadata can still be parsed and cached.
    metadata = metadata_frame([{"id": "ABCD", field: value}])
    original = metadata.copy(deep=True)
    with pytest.raises(SchemaError):
        calculate_iso_building_environment(metadata)
    pd.testing.assert_frame_equal(metadata, original)


def test_missing_environment_remains_supported(metadata_frame):
    result = calculate_iso_buildings(metadata_frame([{"id": "ABCD"}]), {})
    assert pd.isna(result.iloc[0].rho_int)
    assert result.iloc[0].check_density_int == "unknown"


@pytest.mark.parametrize("field,value", [
    ("rho_int", float("inf")),
    ("rho_ext", -1.0),
    ("vapor_pressure_int_pa", 200000.0),
])
def test_environment_outputs_are_validated(metadata_frame, field, value):
    result = calculate_iso_building_environment(metadata_frame([{
        "id": "ABCD", "test_start_int_temp": 20.0,
        "test_start_ext_temp": 20.0,
    }]))
    result[field] = value
    with pytest.raises(SchemaError):
        BuildingEnvironment.validate(result)


def test_schema_checks_shared_context_directly(instrument_frame):
    frame = instrument_frame([{
        "ts": datetime(2026, 1, 1), "dm32_pr_a": 20.0,
        "testo_pr_a": 20.0,
    }])
    frame.loc[frame.instrument.eq("testo"), "target_pr"] = "different"
    with pytest.raises(SchemaError, match="shared_source_context"):
        InstrumentMeasurement.validate(frame)


@pytest.mark.parametrize("density", [-1.0, float("inf")])
def test_direct_correction_validates_building_row(
    metadata_frame, instrument_frame, density,
):
    metadata = metadata_frame([{"id": "ABCD"}])
    observations = instrument_frame([{
        "ts": datetime(2026, 1, 1), "dm32_pr_a": 20.0,
        "dm32_flow_corrected": 100.0,
    }])
    building = calculate_iso_buildings(metadata, {"ABCD": observations}).iloc[0]
    building = building.copy()
    building["rho_int"] = density
    with pytest.raises(SchemaError):
        correct_iso_measurements(check_iso_measurements(observations), building)
