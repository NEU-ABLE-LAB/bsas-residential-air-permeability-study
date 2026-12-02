"""Colab notices and guards for rendering already-exported results."""

from collections import Counter
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import ParamSpec, cast

from IPython.display import Markdown, display

from itba_infiltration_calcs import colab

P = ParamSpec("P")


def display_unsupported_notice(paths: Sequence[Path]) -> None:
    """Describe existing exported files without implying skipped calculations."""
    available = list(dict.fromkeys(path for path in paths if path.is_file()))
    if not available:
        files = (
            "No exported files are available for this display. Run its CSV "
            "export cell first. Plots without usable data generate no images."
        )
    elif len(available) <= 5:
        files = "Generated results:\n\n" + "\n".join(
            f"- `{path.as_posix()}`" for path in available
        )
    else:
        counts = Counter(path.parent for path in available)
        files = (
            f"{len(available)} generated tables or figures:\n\n"
            + "\n".join(
                f"- `{directory.as_posix()}/`: {count} files"
                for directory, count in counts.items()
            )
        )
    display(  # type: ignore[no-untyped-call]
        Markdown(  # type: ignore[no-untyped-call]
            "**Interactive display unavailable in Google Colab.**\n\n"
            "Only interactive rendering is skipped; scientific calculations "
            "and separate CSV export cells remain available.\n\n"
            f"{files}\n\n"
            "Open the **Files** panel to view or download these outputs. "
            "Run the notebook locally or visit the "
            "[project documentation](https://neu-able-lab.github.io/"
            "bsas-residential-air-permeability-study/analysis/) "
            "to explore interactive results."
        )
    )


def requires_interactive_widgets(  # noqa: UP047 - Python 3.11 mypy target
    func: Callable[P, None],
) -> Callable[P, None]:
    """Skip only rendering; CSV exports belong in separate notebook cells.

    Renderers accept an optional keyword-only ``exported_paths`` argument.
    The guard lists only existing files supplied by successful export calls.
    """

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        if colab.in_colab():
            paths = cast(Sequence[Path], kwargs.get("exported_paths", ()))
            display_unsupported_notice(paths)
            return
        func(*args, **kwargs)

    return wrapper
