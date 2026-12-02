"""Write disposable analysis results independently of notebook rendering.

``output_dir`` is the root containing the raw input cache. These writers only
write ``processed/`` and ``figures/``; they never read results or prune old
files. Corresponding files are replaced atomically on subsequent calls.
"""

from .files import (
    result_filename,
    save_dataframe,
    save_dataframes,
    save_figure,
    save_tables,
)

__all__ = [
    "result_filename",
    "save_dataframe",
    "save_dataframes",
    "save_figure",
    "save_tables",
]
