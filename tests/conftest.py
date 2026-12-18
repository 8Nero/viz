"""Configure rendercanvas before any test opens the first fastplotlib figure."""

import logging

import pytest


@pytest.fixture
def offscreen(monkeypatch, caplog):
    monkeypatch.setenv("RENDERCANVAS_FORCE_OFFSCREEN", "1")
    yield
    # Rendercanvas catches draw and input exceptions. A successful data read
    # alone is no guarantee that the overlays were ever drawn.
    errors = [
        record.getMessage()
        for phase in ("setup", "call", "teardown")
        for record in caplog.get_records(phase)
        if record.name == "rendercanvas" and record.levelno >= logging.ERROR
    ]
    assert not errors, errors
