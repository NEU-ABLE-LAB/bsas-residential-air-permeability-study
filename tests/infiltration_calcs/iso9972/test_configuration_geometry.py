"""Geometry is configuration-specific; zero-flow pressures can be shared."""

from datetime import datetime, timedelta

import pytest


@pytest.mark.parametrize("baseline_config", ["Baseline", None])
def test_configuration_geometry_and_shared_baselines(
    metadata_frame, instrument_frame, iso_pipeline, baseline_config
):
    metadata = metadata_frame(
        [
            {
                "id": "ABCD",
                "bldg_config": config,
                "geometry_label": config,
                "geometry_count": 2,
                "bldg_vol": volume,
                "bldg_env_area": volume / 2,
                "bldg_floor_area": volume / 4,
                "bldg_height": height,
                "test_start_int_temp": 24.0,
                "test_start_ext_temp": 20.0,
            }
            for config, volume, height in [
                ("closed", 100.0, 5.0),
                ("open", 200.0, 10.0),
            ]
        ]
    )
    t0 = datetime(2026, 1, 1, 9)
    rows = []
    for start in [0, 150]:
        rows.extend(
            {
                "ts": t0 + timedelta(seconds=start + 4 * i),
                "target_pr": "0 Pa baseline",
                "bldg_config": baseline_config,
                "dm32_pr_a": 0.5,
            }
            for i in range(10)
        )
    for config, start in [("closed", 50), ("open", 100)]:
        rows.extend(
            {
                "ts": t0 + timedelta(seconds=start + i * 5),
                "target_pr": f"{pressure} Pa",
                "bldg_config": config,
                "dm32_pr_a": pressure + 0.5,
                "dm32_flow_corrected": 10 * pressure**0.65,
            }
            for i, pressure in enumerate([20.0, 30.0, 40.0, 50.0, 60.0])
        )
    rows.sort(key=lambda row: row["ts"])
    buildings, points, fits = iso_pipeline(
        metadata, {"ABCD": instrument_frame(rows)}
    )
    assert buildings.loc[("ABCD", "closed"), "stack_indicator_km"] == 20.0
    assert buildings.loc[("ABCD", "open"), "stack_indicator_km"] == 40.0
    used = points["ABCD"].loc[points["ABCD"].used_in_fit]
    assert used.baseline_before_sample_count.eq(10).all()
    assert used.baseline_after_sample_count.eq(10).all()
    assert used.baseline_offset_pa.eq(0.5).all()
    assert used.baseline_before_start_row_number.nunique() == 1
    assert used.baseline_after_start_row_number.nunique() == 1
    assert not used.bldg_config.eq("Baseline").any()
    result = fits["ABCD"].set_index("bldg_config")
    assert result.loc["closed", "q50_m3h"] == pytest.approx(
        result.loc["open", "q50_m3h"]
    )
    for name in [
        "n50_h",
        "q_envelope",
        "q_floor",
        "ela_envelope",
        "ela_floor",
    ]:
        assert result.loc["closed", name] == pytest.approx(
            2 * result.loc["open", name]
        )
