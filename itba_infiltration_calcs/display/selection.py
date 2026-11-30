"""Shared, browser-linked selectors for live and embedded notebook results."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TypeAlias

import ipywidgets as widgets
import pandas as pd

from itba_infiltration_calcs.data.gsheets.metadata import (
    TestMetadata,
    configuration_rows,
)

# Retain Python 3.11 syntax for the project's mypy target.
ResultKey: TypeAlias = tuple[str, str | None]  # noqa: UP040


def result_key(building_id: object, configuration: object) -> ResultKey:
    """Keep identity separate from the human-readable dropdown label."""
    return str(building_id), (
        None if pd.isna(configuration) else str(configuration)
    )


def result_title(key: ResultKey) -> str:
    return key[0] if key[1] is None else f"{key[0]} ({key[1]})"


def _close_tree(widget: widgets.Widget, seen: set[int]) -> None:
    if id(widget) in seen:
        return
    seen.add(id(widget))
    for child in getattr(widget, "children", ()):
        _close_tree(child, seen)
    widget.close()


class ResultSelector:
    """One selection shared by every result view in a notebook.

    Build this once from metadata and pass it as ``selector=`` to display and
    plot functions. Every output renders another view of the same Dropdown
    model. Browser-side links switch its Stack, including in saved HTML without
    a kernel. Closing a result view leaves the shared selector available.
    """

    def __init__(self, keys: Iterable[ResultKey]) -> None:
        self.keys = tuple(dict.fromkeys(keys))
        self.dropdown = widgets.Dropdown(
            options=[(result_title(key), key) for key in self.keys],
            description="Building/configuration:",
            style={"description_width": "initial"},
            layout=widgets.Layout(width="100%", max_width="100%"),
            disabled=not self.keys,
        )
        self._views: list[ResultView] = []
        self._closed = False

    @property
    def labels(self) -> tuple[str, ...]:
        """Full labels in the shared dropdown's order."""
        return tuple(result_title(key) for key in self.keys)

    @classmethod
    def from_metadata(cls, metadata: pd.DataFrame) -> ResultSelector:
        """Use distinct metadata configurations in their first appearance order."""
        frame = TestMetadata.validate(metadata)
        return cls(
            result_key(row["id"], row["bldg_config"])
            for _, row in frame.iterrows()
            if pd.isna(row["bldg_config"]) or row["bldg_config"] != "Baseline"
        )

    @classmethod
    def from_frames(cls, frames: Mapping[str, pd.DataFrame]) -> ResultSelector:
        """Derive a local selector for standalone display calls."""
        keys: list[ResultKey] = []
        for building_id, frame in frames.items():
            source = (
                configuration_rows(frame)
                if {"target_pr", "bldg_config"}.issubset(frame.columns)
                else frame
            )
            configs = (
                source["bldg_config"].drop_duplicates().tolist()
                if "bldg_config" in source
                else []
            )
            configs = [c for c in configs if pd.isna(c) or c != "Baseline"]
            keys.extend(result_key(building_id, c) for c in configs or [None])
        return cls(keys)

    def view(
        self, panels: Mapping[ResultKey | str, widgets.Widget]
    ) -> ResultView:
        """Reuse building-level panels and fill unavailable cases explicitly."""
        if self._closed:
            raise ValueError("Create a new ResultSelector after closing it")
        children = []
        for key in self.keys:
            panel = panels.get(key)
            if panel is None:
                panel = panels.get(key[0])
            if panel is None:
                panel = widgets.HTML(
                    value="<p>No results are available for this building configuration.</p>"
                )
            children.append(panel)
        view = ResultView(self, children)
        self._views.append(view)
        return view

    def close(self) -> None:
        """Release this notebook's views and links without affecting other selectors."""
        if self._closed:
            return
        for view in list(self._views):
            view.close()
        self.dropdown.close()
        self._closed = True


class ResultView(widgets.VBox):  # type: ignore[misc]
    """A full-width Dropdown and Stack linked entirely in the browser."""

    def __init__(
        self, selector: ResultSelector, children: list[widgets.Widget]
    ) -> None:
        self.selector = selector
        self.stack = widgets.Stack(
            children=children,
            selected_index=selector.dropdown.index,
            layout=widgets.Layout(width="100%", min_width="0"),
        )
        self._link = widgets.jsdlink(
            (selector.dropdown, "index"), (self.stack, "selected_index")
        )
        super().__init__(
            children=[selector.dropdown, self.stack],
            layout=widgets.Layout(width="100%", min_width="0"),
        )

    def close(self) -> None:
        link = getattr(self, "_link", None)
        if link is not None:
            link.unlink()
            link.close()
            self._link = None
            _close_tree(self.stack, set())
            if self in self.selector._views:
                self.selector._views.remove(self)
        super().close()
