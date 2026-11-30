"""Configuration validation and rejection of invalid calculation rows."""

from datetime import datetime

import pandas as pd
import pytest
from pandera.errors import SchemaError
from pydantic import ValidationError

from itba_infiltration_calcs.data.fan_correction import (
    CorrectedTestData,
    DM32CalculationInputs,
    correct_all_dm32_data,
    correct_dm32_data,
)
from itba_infiltration_calcs.data.gsheets import _cache, metadata
from itba_infiltration_calcs.data.gsheets.data import (
    TestData as RawDataModel,
)
from itba_infiltration_calcs.data.gsheets.data import (
    _load_data_cache,
    data_dataframe,
)
from itba_infiltration_calcs.data.gsheets.notebook import _environment_ids
from itba_infiltration_calcs.data.iso9972.models import (
    EnvironmentCalculationInputs,
)
from itba_infiltration_calcs.data.testo_flow_calc import (
    TestoCalculationInputs as FlowInputs,
)
from itba_infiltration_calcs.data.testo_flow_calc import (
    TestoFlowData as FlowModel,
)
from itba_infiltration_calcs.data.testo_flow_calc import calculate_testo_flow


def raw_frame(**overrides):
    return data_dataframe([{
        "ts": datetime(2026, 1, 1),
        "fan_range_real": "C8",
        "fan_range_dm32": "C8",
        "dm32_pr_a": -25.0,
        "dm32_flow": 1300.0,
        "testo_pr_b": 300.0,
        **overrides,
    }])


@pytest.mark.parametrize("value", [None, True, 1, "AUTO", []])
def test_source_types_and_choices_are_strict(value):
    with pytest.raises(ValidationError) as caught:
        _cache.validate_source(value)
    assert caught.value.errors()[0]["type"] == "literal_error"


@pytest.mark.parametrize("value", [1, True, None, "bad\n", "", "a/b"])
def test_id_types_and_full_matches_are_strict(value):
    with pytest.raises(ValidationError) as caught:
        _cache.validate_spreadsheet_ids(iter(["ABCD-first", value]))
    assert caught.value.errors()[0]["loc"] == (1,)


def test_late_invalid_generator_id_fails_before_io(monkeypatch, tmp_path):
    monkeypatch.setattr(
        metadata.requests, "get", lambda *a, **k: pytest.fail("network I/O")
    )
    with pytest.raises(_cache.PublicDataError):
        metadata.read_metadata_dataframe(
            iter(["ABCD-first", "bad/"]), output_dir=tmp_path
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ['[]', '[12345]', '["ABCD"]', '{}'])
def test_private_ids_fail_without_leaking_values(monkeypatch, value):
    monkeypatch.setenv("ITBA_SPREADSHEET_IDS", value)
    with pytest.raises(ValueError) as caught:
        _environment_ids()
    assert caught.value.__context__ is None
    assert value not in str(caught.value)


def test_failure_identifies_position_with_duplicate_indexes():
    frame = pd.concat([raw_frame(), raw_frame(dm32_flow=10)])
    frame.index = ["duplicate", "duplicate"]
    original = frame.copy(deep=True)
    with pytest.raises(SchemaError) as caught:
        correct_dm32_data(frame)
    assert "source position 1" in str(caught.value)
    assert "duplicate" in str(caught.value)
    assert caught.value.failure_cases.source_position.tolist() == [1]
    pd.testing.assert_frame_equal(frame, original)


def test_calculation_failure_preserves_raw_cache(tmp_path):
    path = tmp_path / "source.csv"
    raw_frame(dm32_flow=float("inf")).to_csv(path, index=False)
    original = path.read_bytes()
    cached = _load_data_cache(path)
    with pytest.raises(SchemaError, match="less_than"):
        correct_dm32_data(cached)
    assert path.read_bytes() == original


@pytest.mark.parametrize("model", [CorrectedTestData, FlowModel])
def test_calculated_models_reject_failure_details(model):
    frame = calculate_testo_flow(correct_dm32_data(raw_frame()))
    if model is CorrectedTestData:
        frame = frame.loc[:, list(model.to_schema().columns)]
    field = (
        "dm32_flow_error_detail" if model is CorrectedTestData
        else "testo_flow_error_detail"
    )
    frame[field] = pd.array(["retained failure"], dtype="string")
    with pytest.raises(SchemaError):
        model.validate(frame)


@pytest.mark.parametrize("field", ["dm32_pr_b_est", "dm32_flow_corrected"])
def test_calculated_models_reject_nonfinite_results(field):
    frame = correct_dm32_data(raw_frame())
    frame[field] = float("inf")
    with pytest.raises(SchemaError, match="less_than"):
        CorrectedTestData.validate(frame)


def test_empty_batches_still_validate_thresholds():
    with pytest.raises(ValueError, match="pressure_zero_threshold"):
        correct_all_dm32_data([], pressure_zero_threshold=-1)


@pytest.mark.parametrize("label", ["0 Pa", "baseline", "zero-flow"])
def test_labelled_baselines_are_not_fan_calculation_failures(label):
    frame = raw_frame(
        target_pr=label, dm32_pr_a=0.0, dm32_flow=0.0,
        testo_pr_a=0.0, testo_pr_b=0.0,
    )
    result = calculate_testo_flow(correct_dm32_data(frame))
    for instrument in ("dm32", "testo"):
        assert result.iloc[0][f"{instrument}_flow_error_message"] == (
            "Not applicable"
        )
        assert result[f"{instrument}_flow_error_detail"].isna().all()


def test_unavailable_result_cannot_be_reported_as_success(monkeypatch):
    frame = correct_dm32_data(raw_frame())
    monkeypatch.setattr(
        "itba_infiltration_calcs.data.testo_flow_calc.fan_flow",
        lambda *args: float("nan"),
    )
    with pytest.raises(SchemaError, match="successful_testo_flow_available"):
        calculate_testo_flow(frame)


@pytest.mark.parametrize("model,base", [
    (DM32CalculationInputs, RawDataModel),
    (FlowInputs, CorrectedTestData),
    (EnvironmentCalculationInputs, metadata.TestMetadata),
])
def test_field_overrides_preserve_source_documentation(model, base):
    inherited = base.to_schema().columns
    overridden = model.to_schema().columns
    for name, original in inherited.items():
        field = overridden[name]
        assert field.nullable == original.nullable
        assert field.title == original.title
        assert field.description == original.description
        assert field.metadata == original.metadata
