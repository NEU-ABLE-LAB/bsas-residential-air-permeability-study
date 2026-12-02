"""Configure public cached notebook inputs and optional private IDs in Colab."""

import os
import sys
from importlib import import_module
from importlib.resources import as_file, files
from os import PathLike
from pathlib import Path

from .data.gsheets._cache import PublicDataError, safe_errors, write_csv_atomic
from .data.gsheets.data import _load_data_cache
from .data.gsheets.metadata import _load_metadata_cache, _save_metadata_cache

_SECRET_NAME = "ITBA_SPREADSHEET_IDS"


def in_colab() -> bool:
    """Return whether execution is occurring in Google Colab."""
    return "google.colab" in sys.modules


@safe_errors("Could not initialize the public CSV cache")
def seed_public_cache(output_dir: str | PathLike[str] = "output") -> None:
    """Copy validated bundled CSVs into missing local cache files only.

    Wheels contain the reviewed CSVs as package resources. Editable installs
    use the repository copy. Existing local cache files are never replaced.
    """
    resource = files("itba_infiltration_calcs").joinpath("_public_cache")
    if not resource.is_dir():
        resource = files("itba_infiltration_calcs").joinpath("../output/raw")
    with as_file(resource) as root:
        metadata = _load_metadata_cache(root / "metadata.csv")
        frames = {
            key: _load_data_cache(root / f"{key}.csv")
            for key in metadata["id"].drop_duplicates()
        }
        for key, frame in frames.items():
            if (
                not frame["ts"]
                .dt.date.eq(
                    metadata.loc[metadata["id"].eq(key), "test_date"].iloc[0]
                )
                .all()
            ):
                raise PublicDataError(
                    "Bundled measurement dates do not match metadata"
                )
        destination = Path(output_dir) / "raw"
        for key, frame in frames.items():
            path = destination / f"{key}.csv"
            if not path.exists():
                serialized = frame.copy()
                serialized["ts"] = serialized["ts"].map(
                    lambda value: value.isoformat()
                )
                write_csv_atomic(path, serialized)
        if not (destination / "metadata.csv").exists():
            _save_metadata_cache(destination / "metadata.csv", metadata)


def configure_colab() -> None:
    """Seed public inputs and optionally load private spreadsheet IDs.

    Private Secrets are optional for cached runs. Outside Colab this function
    does nothing and preserves local configuration. Interactive widget-backed
    displays are skipped separately when called in Colab.
    """
    try:
        import_module("google.colab")
    except ModuleNotFoundError as error:
        if error.name in {"google", "google.colab"}:
            return
        raise
    seed_public_cache()
    secret = None
    try:
        secret = import_module("google.colab.userdata").get(_SECRET_NAME)
    except Exception:  # noqa: BLE001 - optional private configuration
        secret = None
    if isinstance(secret, str) and secret.strip():
        os.environ[_SECRET_NAME] = secret
