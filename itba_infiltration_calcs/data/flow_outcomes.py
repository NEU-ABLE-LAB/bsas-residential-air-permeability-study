"""Shared categorical outcomes for the instrument flow calculations."""

import pandas as pd

NO_ERROR = "No error"
NOT_APPLICABLE = "Not applicable"
# Valid calculated frames contain successes or unavailable observations.
FLOW_OUTCOMES = (NO_ERROR, NOT_APPLICABLE)
FLOW_OUTCOME_DTYPE = pd.CategoricalDtype(FLOW_OUTCOMES, ordered=False)


def flow_failure_mask(outcomes: pd.Series) -> pd.Series:
    """Select attempted calculations that failed, excluding unavailable rows."""
    return outcomes.notna() & ~outcomes.isin([NO_ERROR, NOT_APPLICABLE])
