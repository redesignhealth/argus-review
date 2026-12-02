"""The stored ``subagent_model`` names the model the bulk reviewers actually ran on."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from argus import bench, graph


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    for var in ("ARGUS_SPECIALIST_MODEL", "ARGUS_SPECIALIST_PLATFORM", "ARGUS_BENCH_FILE"):
        monkeypatch.delenv(var, raising=False)
    bench.clear_cache()
    yield
    bench.clear_cache()


def _settings(**kw: Any) -> MagicMock:
    s = MagicMock()
    s.ARGUS_NO_BENCH_OVERRIDES = True
    s.ARGUS_BENCH_FILE = None
    s.ARGUS_SPECIALIST_MODEL = None
    s.ARGUS_SPECIALIST_PLATFORM = None
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def _label(settings: MagicMock) -> str | None:
    with patch("argus.graph.get_settings", return_value=settings):
        return graph._bulk_reviewer_model_label()


def test_packaged_default_records_the_gemini_model() -> None:
    assert _label(_settings()) == "gemini-3.8-flash"


def test_specialist_model_alone_records_claude_default() -> None:
    from argus.llm.models import CLAUDE_DEFAULT

    assert _label(_settings(ARGUS_SPECIALIST_MODEL="claude-x")) == CLAUDE_DEFAULT


def test_router_records_platform_and_opaque_id() -> None:
    s = _settings(
        ARGUS_SPECIALIST_PLATFORM="openai-router", ARGUS_SPECIALIST_MODEL="some-router-model"
    )
    assert _label(s) == "openai-router:some-router-model"


def test_unresolvable_bench_records_no_model_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    s = _settings(ARGUS_SPECIALIST_PLATFORM="openai-router")  # model missing -> bench ValueError
    with caplog.at_level(logging.WARNING, logger="argus.graph"):
        assert _label(s) is None
    assert any(
        "Could not resolve the bulk reviewer model" in r.getMessage() and r.exc_info
        for r in caplog.records
    )
