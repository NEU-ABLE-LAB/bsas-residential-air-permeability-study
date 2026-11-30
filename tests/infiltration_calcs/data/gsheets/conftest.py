"""Isolate default output paths and prevent accidental real HTTP requests."""

import pytest


@pytest.fixture(autouse=True)
def isolate_spreadsheet_readers(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def unexpected_request(*args, **kwargs):
        raise AssertionError("Tests must mock all Google Sheets requests")

    monkeypatch.setattr("requests.get", unexpected_request)
