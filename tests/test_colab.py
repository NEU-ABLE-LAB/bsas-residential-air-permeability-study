"""Colab setup must preserve local execution and private notebook inputs."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from itba_infiltration_calcs import colab

SECRET_NAME = "ITBA_SPREADSHEET_IDS"
PRIVATE_IDS = '["ABCD_private_source_id", "EFGH_private_source_id"]'


@pytest.fixture
def colab_runtime(monkeypatch):
    google = ModuleType("google")
    google.__path__ = []
    runtime = ModuleType("google.colab")
    runtime.__path__ = []
    userdata = ModuleType("google.colab.userdata")
    userdata.get = Mock(return_value=PRIVATE_IDS)
    output = ModuleType("google.colab.output")
    output.enable_custom_widget_manager = Mock()
    for module in (google, runtime, userdata, output):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delenv(SECRET_NAME, raising=False)
    seed = Mock()
    monkeypatch.setattr(colab, "seed_public_cache", seed)
    return SimpleNamespace(userdata=userdata, output=output, seed=seed)


def setup_cell():
    path = Path(__file__).resolve().parents[1] / "infiltration_calcs.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "".join(cell["source"]).startswith("# Set up Google Colab")
    )


def run_setup():
    # Execute the repository's actual bootstrap without network installation.
    exec(setup_cell(), {})  # noqa: S102 - trusted notebook under test


def test_local_configuration_preserves_environment(monkeypatch):
    def unavailable(name):
        raise ModuleNotFoundError(name="google.colab")

    monkeypatch.setattr(colab, "import_module", unavailable)
    monkeypatch.setenv(SECRET_NAME, PRIVATE_IDS)
    assert colab.configure_colab() is None
    assert os.environ[SECRET_NAME] == PRIVATE_IDS


def test_configure_and_rerun_without_displaying_secrets(colab_runtime, capsys):
    colab.configure_colab()
    assert os.environ[SECRET_NAME] == PRIVATE_IDS
    replacement = '["IJKL_other_private_source"]'
    colab_runtime.userdata.get.return_value = replacement
    colab.configure_colab()
    assert os.environ[SECRET_NAME] == replacement
    colab_runtime.userdata.get.assert_called_with(SECRET_NAME)
    assert colab_runtime.output.enable_custom_widget_manager.call_count == 2
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("failure", ["missing", "denied", "timeout"])
def test_secret_failures_discard_private_exception_details(
    colab_runtime, failure, capsys
):
    colab_runtime.userdata.get.side_effect = RuntimeError(
        f"{failure}: {PRIVATE_IDS}"
    )
    colab.configure_colab()
    assert SECRET_NAME not in os.environ
    colab_runtime.output.enable_custom_widget_manager.assert_called_once()
    colab_runtime.seed.assert_called_once()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("value", [None, "", "   "])
def test_empty_secrets_allow_public_cache(colab_runtime, value):
    colab_runtime.userdata.get.return_value = value
    colab.configure_colab()
    assert SECRET_NAME not in os.environ
    colab_runtime.output.enable_custom_widget_manager.assert_called_once()


def test_local_notebook_skips_installation_and_colab_setup(monkeypatch):
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    install = Mock()
    configure = Mock()
    monkeypatch.setattr(subprocess, "check_call", install)
    monkeypatch.setattr(colab, "configure_colab", configure)
    run_setup()
    install.assert_not_called()
    configure.assert_not_called()


def test_notebook_installs_into_kernel_before_configuration(
    colab_runtime, monkeypatch
):
    events = Mock()
    monkeypatch.setattr(subprocess, "check_call", events.install)
    monkeypatch.setattr(colab, "configure_colab", events.configure)
    run_setup()
    command = events.install.call_args.args[0]
    assert command[:4] == [sys.executable, "-m", "pip", "install"]
    assert command[-1] == (
        "git+https://github.com/NEU-ABLE-LAB/"
        "bsas-residential-air-permeability-study.git@main"
    )
    assert [call[0] for call in events.mock_calls] == ["install", "configure"]


def test_unsupported_python_stops_before_install(colab_runtime, monkeypatch):
    install = Mock()
    monkeypatch.setattr(subprocess, "check_call", install)
    with monkeypatch.context() as context:
        context.setattr(sys, "version_info", (3, 12, 0))
        with pytest.raises(RuntimeError, match="Python 3.13"):
            run_setup()
    install.assert_not_called()


def test_install_failure_stops_before_configuration(
    colab_runtime, monkeypatch
):
    install = Mock(side_effect=subprocess.CalledProcessError(1, "pip"))
    configure = Mock()
    monkeypatch.setattr(subprocess, "check_call", install)
    monkeypatch.setattr(colab, "configure_colab", configure)
    with pytest.raises(subprocess.CalledProcessError):
        run_setup()
    configure.assert_not_called()
