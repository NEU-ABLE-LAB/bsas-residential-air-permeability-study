"""Prepare and render dataframe-model field descriptions as Markdown."""

from collections.abc import Mapping, Sequence

import pandas as pd
import pandera.pandas as pa
from IPython.display import Markdown, display
from pandera.typing import DataFrame, Series


class ModelDescriptions(pa.DataFrameModel):
    """Presentation metadata for selected dataframe-model fields."""

    title: Series[str] = pa.Field(alias="Title")
    variable: Series[str] = pa.Field(alias="Variable")
    symbol: Series[str] = pa.Field(alias="Symbol")
    units: Series[str] = pa.Field(alias="Units")
    description: Series[str] = pa.Field(alias="Description")

    class Config:
        strict = True
        coerce = True


def describe_df_model(
    model: type[pa.DataFrameModel],
    columns: Sequence[str],
    *,
    extra_details: Mapping[str, tuple[str, str]] | None = None,
) -> DataFrame[ModelDescriptions]:
    """Describe selected fields in order, including optional extra columns.

    ``extra_details`` describes columns allowed by a non-strict model but not
    declared in its schema. Unknown extra fields receive readable fallback
    descriptions; declared fields retain their own metadata.
    """
    schema = model.to_schema().columns
    rows = []
    for name in columns:
        column = schema.get(name)
        metadata = (column.metadata or {}) if column else {}
        detail, detail_unit = (extra_details or {}).get(name, ("", ""))
        if column:
            title = column.title or metadata.get("sheet_label")
            description = column.description or detail
            if extra_details is not None:
                title = title or name.replace("_", " ").title()
                description = (
                    description or name.replace("_", " ").capitalize()
                )
        else:
            label = name.replace("_", " ")
            title = label.title()
            description = detail or (
                f"Status of {name[6:].replace('_', ' ')}"
                if name.startswith("check_")
                else label.capitalize()
            )
        unit = metadata.get("unit") or detail_unit
        if not unit and extra_details is not None:
            unit = next(
                (
                    value
                    for suffix, value in (
                        ("_pa", "Pa"),
                        ("_m3h", "m³/h"),
                        ("_m2", "m²"),
                        ("_cfm", "CFM"),
                        ("_percent", "%"),
                        ("_s", "s"),
                    )
                    if name.endswith(suffix)
                ),
                "",
            )
        rows.append(
            {
                "Title": title or "",
                "Variable": name,
                "Symbol": metadata.get("symbol") or "",
                "Units": unit or "",
                "Description": description or "",
            }
        )
    return ModelDescriptions.validate(
        pd.DataFrame(
            rows,
            columns=["Title", "Variable", "Symbol", "Units", "Description"],
        )
    )


def display_df_model(
    model: type[pa.DataFrameModel],
    columns: Sequence[str],
    *,
    extra_details: Mapping[str, tuple[str, str]] | None = None,
) -> None:
    """Display selected schema descriptions, preserving math and escaping Markdown."""
    descriptions = describe_df_model(
        model, columns, extra_details=extra_details
    )
    display_descriptions(descriptions)


def display_descriptions(descriptions: DataFrame[ModelDescriptions]) -> None:
    """Render prepared field descriptions, also reusable in a CSV export cell."""
    ModelDescriptions.validate(descriptions)

    def cell(value: object) -> str:
        return (
            ("" if value is None else str(value))
            .replace("|", r"\|")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\n", "<br>")
        )

    rows = [
        "| Title | Variable | Symbol | Units | Description |",
        "| --- | --- | --- | --- | --- |",
    ]
    for title, variable, symbol, unit, description in descriptions.itertuples(
        index=False, name=None
    ):
        values = (title, f"`{variable}`", symbol, unit, description)
        rows.append("| " + " | ".join(map(cell, values)) + " |")
    display(Markdown("\n".join(rows)))  # type: ignore[no-untyped-call]
