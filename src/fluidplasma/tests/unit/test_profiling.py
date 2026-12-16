"""The scope-profiler regions: off by default, recorded when the tag is enabled."""

from __future__ import annotations

import pytest
import scope_profiler as sp


@pytest.fixture(autouse=True)
def fresh_profiler(monkeypatch):
    """No profiling state leaks into or out of a test."""
    monkeypatch.delenv("SCOPE_PROFILER_ENABLE_TAGS", raising=False)
    sp.reset()
    yield
    sp.reset()


def test_the_opt_in_tag_has_an_entry_point():
    """``scope-profiler tags`` finds the tag through the package's entry point."""
    from importlib.metadata import entry_points

    from fluidplasma._profiling import _PROFILE_TAGS

    found = {
        entry_point.name: entry_point.value
        for entry_point in entry_points(group="scope_profiler.opt_in_tags")
    }
    assert found.get("fluidplasma") == "fluidplasma"
    assert "fluidplasma" in _PROFILE_TAGS
