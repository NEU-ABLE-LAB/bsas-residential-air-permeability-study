"""Inherited field options and contextual errors for calculation stages."""

from typing import Any

import pandas as pd
import pandera.pandas as pa


def inherited_field_options(
    model: type[pa.DataFrameModel], name: str
) -> dict[str, Any]:
    """Preserve nullability and documentation when overriding a Field."""
    column = model.to_schema().columns[name]
    return {
        "nullable": column.nullable,
        "title": column.title,
        "description": column.description,
        "metadata": column.metadata,
    }


def calculation_error(
    schema: pa.DataFrameSchema,
    frame: pd.DataFrame,
    position: int,
    stage: str,
    error: Exception,
) -> pa.errors.SchemaError:
    """Identify the source position even when index labels repeat."""
    index = frame.index[position]
    return pa.errors.SchemaError(  # type: ignore[no-untyped-call]
        schema=schema,
        data=frame,
        message=(
            f"{stage} failed at source position {position}, "
            f"index={index!r}: {error}"
        ),
        failure_cases=pd.DataFrame(
            {
                "index": [index],
                "source_position": [position],
                "failure_case": [str(error)],
            }
        ),
        check=stage,
    )
