"""Summarize zero-flow pressure samples under ISO 9972 §5.3.3."""

from collections.abc import Sequence
from math import isfinite

import numpy as np
import pandas as pd
from pandera.typing import DataFrame

from .measurements import is_baseline_label, nominal_pressure
from .models import InstrumentMeasurement


def summarize_zero_flow(
    timestamps: Sequence[object], pressures_pa: Sequence[float]
) -> dict[str, object]:
    """Summarize one candidate baseline period (§5.3.3).

    A baseline annotation or low readings do not prove that the fan opening
    was covered. Undefined sign-specific means remain null. Sample count and
    duration use finite pressures. Timestamps must be valid and timezone-naive.

    Args:
        timestamps: Reading times for the period.
        pressures_pa: Corresponding signed zero-flow pressures in Pa.

    Raises:
        ValueError: If the input lengths differ or timestamps are invalid.
    """
    if len(timestamps) != len(pressures_pa):
        raise ValueError("Timestamps and pressures must have equal lengths")
    try:
        times = pd.to_datetime(list(timestamps), errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Timestamps must be valid and timezone-naive"
        ) from exc
    if times.isna().any() or times.tz is not None:
        raise ValueError("Timestamps must be valid and timezone-naive")
    frame = pd.DataFrame(
        {
            "ts": times,
            "pressure": pd.to_numeric(list(pressures_pa), errors="coerce"),
        }
    )
    frame = frame.loc[np.isfinite(frame["pressure"])].copy()
    values = frame["pressure"]
    count = len(values)
    duration = (
        (frame["ts"].max() - frame["ts"].min()).total_seconds()
        if count
        else float("nan")
    )
    pos = (
        float(values[values > 0].mean())
        if (values > 0).any()
        else float("nan")
    )
    neg = (
        float(values[values < 0].mean())
        if (values < 0).any()
        else float("nan")
    )
    defined = [x for x in (pos, neg) if isfinite(x)]
    return {
        "sample_count": count,
        "duration_s": duration,
        "mean_pa": float(values.mean()) if count else float("nan"),
        "mean_positive_pa": pos,
        "mean_negative_pa": neg,
        "std_pa": float(values.std(ddof=1)) if count > 1 else float("nan"),
        "check_count": (
            "unknown" if count == 0 else "pass" if count >= 10 else "fail"
        ),
        "check_duration": (
            "unknown" if not count else "pass" if duration >= 30 else "fail"
        ),
        "check_sign_means": (
            "unknown"
            if not defined
            else "fail"
            if any(abs(x) > 5 for x in defined)
            else "pass"
        ),
        "check_opening_covered": "unknown",
    }


def baseline_offset(before: float, after: float) -> tuple[float, str]:
    """Return signed offset and evidence status (§6.2 equation 1).

    One observed period is provisional; zero is assumed when neither exists.
    The availability of both means does not establish sampling compliance.
    """
    available = [value for value in (before, after) if isfinite(value)]
    if len(available) == 2:
        return (before + after) / 2, "both periods available"
    if available:
        return available[0], "provisional: one period available"
    return 0.0, "provisional: zero offset assumed"


def baseline_period(
    data: DataFrame[InstrumentMeasurement],
    mode_points: pd.DataFrame,
    pressure_source: str,
    instrument: str,
    period: str,
) -> dict[str, object]:
    """Use the closest contiguous, labelled baseline block, not a time span across blocks."""
    source_instrument = "dm32" if pressure_source == "dm32_pr_a" else "testo"
    frame = (
        data.loc[data["instrument"].eq(source_instrument)]
        .sort_values("row_number", kind="stable")
        .copy()
        .reset_index(drop=True)
    )
    labels = frame["target_pr"].fillna("").astype(str)
    labelled = labels.map(is_baseline_label) | frame["bldg_config"].eq(
        "Baseline"
    ).fillna(False)
    source_pressures = data.loc[
        data["instrument"].eq(source_instrument)
    ].set_index("row_number")["pressure_raw_pa"]
    pressures = pd.to_numeric(
        frame["row_number"].map(source_pressures), errors="coerce"
    )
    frame["_baseline_pressure"] = pressures
    raw_flow = pd.to_numeric(frame["dm32_flow"], errors="coerce")
    raw_flow = raw_flow.fillna(
        pd.to_numeric(frame["flow_cfm"], errors="coerce")
    )
    # These are heuristics, not ISO acceptance thresholds. Explicit nonzero
    # target labels take priority over a near-zero reading.
    near = pressures.abs().le(5) & raw_flow.abs().le(10)
    for index in frame.index[near & ~labelled]:
        value, source = nominal_pressure(
            labels.loc[index], float(pressures.loc[index])
        )
        if source == "target_pr" and value != 0:
            near.loc[index] = False
    candidate = labelled | near
    blocks = (
        candidate.ne(candidate.shift(fill_value=False))
        | labels.ne(labels.shift())
        | frame["row_number"].diff().gt(1)
    ).cumsum()
    bound = (
        mode_points["ts"].min()
        if period == "before"
        else mode_points["ts"].max()
    )
    choices: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    for _, block in frame.loc[candidate].groupby(
        blocks[candidate], sort=False
    ):
        times = pd.to_datetime(block["ts"], errors="coerce")
        if times.isna().all():
            continue
        if period == "before" and times.max() < bound:
            choices.append((times.max(), block))
        elif period == "after" and times.min() > bound:
            choices.append((times.min(), block))
    if not choices:
        return {
            **summarize_zero_flow([], []),
            "candidate_basis": "none",
            "start_row_number": float("nan"),
            "end_row_number": float("nan"),
            "start_ts": pd.NaT,
            "end_ts": pd.NaT,
        }
    chosen = (max if period == "before" else min)(choices, key=lambda x: x[0])[
        1
    ]
    pressure = chosen["_baseline_pressure"]
    basis = (
        "label"
        if labelled.loc[chosen.index].all()
        else (
            "near-zero heuristic"
            if not labelled.loc[chosen.index].any()
            else "label and near-zero heuristic"
        )
    )
    return {
        **summarize_zero_flow(chosen["ts"].tolist(), pressure.tolist()),
        "candidate_basis": basis,
        "start_row_number": int(chosen["row_number"].min()),
        "end_row_number": int(chosen["row_number"].max()),
        "start_ts": chosen["ts"].min(),
        "end_ts": chosen["ts"].max(),
    }
