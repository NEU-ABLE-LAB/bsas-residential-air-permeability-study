"""Shared selectors keep complete case lists and serializable browser links."""

from datetime import date

import ipywidgets as widgets
import pandas as pd
import pytest

from itba_infiltration_calcs.data.gsheets.metadata import metadata_dataframe
from itba_infiltration_calcs.display.metadata import (
    display_bldg_metadata,
    display_test_metadata,
)
from itba_infiltration_calcs.display.selection import ResultSelector


def test_metadata_catalog_and_reused_building_panels(monkeypatch):
    metadata = metadata_dataframe(
        [
            {
                "spreadsheet_id": key + "-source",
                "bldg_config": config,
                "test_date": date(2026, 1, 1),
                "notes": {},
            }
            for key, config in [
                ("ABCD", "Closet closed"),
                ("ABCD", "Closet unknown"),
                ("EFGH", None),
            ]
        ]
    )
    original = metadata.copy(deep=True)
    selector = ResultSelector.from_metadata(metadata)
    shown = []
    monkeypatch.setattr(
        "itba_infiltration_calcs.display.metadata.display", shown.append
    )
    display_bldg_metadata(metadata, selector=selector)
    display_test_metadata(metadata, selector=selector)
    try:
        assert selector.labels == (
            "ABCD (Closet closed)",
            "ABCD (Closet unknown)",
            "EFGH",
        )
        assert (
            shown[0].children[0] is shown[1].children[0] is selector.dropdown
        )
        assert shown[1].stack.children[0] is shown[1].stack.children[1]
        assert shown[0].stack.children[0] is not shown[0].stack.children[1]
        pd.testing.assert_frame_equal(metadata, original)
    finally:
        selector.close()


def test_browser_links_survive_widget_state_and_new_views_preserve_selection():
    selector = ResultSelector(
        [("ABCD", "Closed"), ("ABCD", "Open"), ("EFGH", None)]
    )
    table = widgets.Label("Same building result")
    first = selector.view({"ABCD": table})
    selector.dropdown.index = 1
    second = selector.view({("ABCD", "Open"): widgets.Label("Open plot")})
    try:
        assert selector.dropdown.index == second.stack.selected_index == 1
        assert first.stack.children[0] is first.stack.children[1] is table
        assert "No results" in first.stack.children[2].value
        state = widgets.Widget.get_manager_state()["state"]
        for view in [first, second]:
            model = state[view._link.model_id]
            assert model["model_name"] == "DirectionalLinkModel"
            assert model["state"]["source"] == [
                "IPY_MODEL_" + selector.dropdown.model_id,
                "index",
            ]
            assert model["state"]["target"] == [
                "IPY_MODEL_" + view.stack.model_id,
                "selected_index",
            ]
        first.close()
        assert selector.dropdown.comm is not None
        assert second.stack.comm is not None
        selector.dropdown.index = 2
        third = selector.view({})
        assert third.stack.selected_index == 2
    finally:
        selector.close()
    assert selector.dropdown.comm is None
    with pytest.raises(ValueError, match="new ResultSelector"):
        selector.view({})


def test_empty_selector_is_disabled_and_has_no_selected_panel():
    selector = ResultSelector([])
    view = selector.view({})
    try:
        assert selector.dropdown.disabled
        assert selector.dropdown.index is None
        assert view.stack.selected_index is None
        assert view.stack.children == ()
    finally:
        selector.close()
