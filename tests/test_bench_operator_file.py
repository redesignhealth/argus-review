"""``ARGUS_OPERATOR_BENCH_FILE``: an operator overlay honoured under ``ARGUS_NO_BENCH_OVERRIDES``.

No network and no real keys.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from argus import bench
from argus.config import clear_cache as clear_settings_cache
from argus.graph import _detect_bench_config_routing_lines

OPERATOR = "ARGUS_OPERATOR_BENCH_FILE"
BULK_ROLES = sorted(bench.BULK_ROLE_PROMPTS)


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for var in (
        "ARGUS_NO_BENCH_OVERRIDES",
        "ARGUS_BENCH_FILE",
        OPERATOR,
        "ARGUS_SPECIALIST_MODEL",
        "ARGUS_SPECIALIST_PLATFORM",
    ):
        monkeypatch.delenv(var, raising=False)
    clear_settings_cache()
    bench.clear_cache()
    yield
    bench.clear_cache()


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    bench.clear_cache()
    return path


def _operator(content: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = _write(Path.cwd().parent / "operator.toml", content)
    monkeypatch.setenv(OPERATOR, str(path))
    return path


def _plant_other_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    """User-global, repo-local and ARGUS_BENCH_FILE layers that all set bulk and a role."""
    xdg = Path.cwd() / "xdg" / "argus" / "bench.toml"
    _write(xdg, '[bulk_reviewer]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n')
    _write(
        Path.cwd() / ".argus" / "bench.toml",
        '[roles.specialist-sql]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n',
    )
    explicit = _write(
        Path.cwd().parent / "explicit.toml",
        '[roles.specialist-infra]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n',
    )
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(explicit))


def _snapshot() -> dict[str, Any]:
    return {role: bench.resolve(role) for role in BULK_ROLES}


def test_unset_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_other_layers(monkeypatch)
    before = bench.load_bench()
    monkeypatch.setenv(OPERATOR, "")  # empty counts as unset
    bench.clear_cache()
    assert bench.load_bench() == before
    monkeypatch.delenv(OPERATOR)
    bench.clear_cache()
    assert bench.load_bench() == before


def test_unset_with_switch_is_packaged_default_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_other_layers(monkeypatch)
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    bench.clear_cache()
    assert bench.load_bench() == bench._load_packaged_default()


def test_set_with_switch_off_applies_after_every_other_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plant_other_layers(monkeypatch)
    _operator(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\n\n'
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n',
        monkeypatch,
    )
    assert bench.resolve("specialist-security").model == "claude-mini"  # beats user-global
    assert bench.resolve("specialist-sql").model == "claude-opus"  # beats repo-local role table
    # A role set only by a lower layer keeps that layer's sparse values.
    assert bench.resolve("specialist-infra").platform == "openai-responses"


def test_set_with_switch_on_is_the_only_file_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_other_layers(monkeypatch)
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    _operator(
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n', monkeypatch
    )
    sec = bench.resolve("specialist-security")
    assert (sec.platform, sec.model) == ("claude-sdk", "claude-opus")
    for role in BULK_ROLES:
        if role != "specialist-security":
            e = bench.resolve(role)
            assert (e.platform, e.model) == ("gemini", "gemini-mini"), role


def test_switch_still_skips_bench_file_when_operator_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = _write(
        Path.cwd().parent / "explicit.toml",
        '[bulk_reviewer]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n',
    )
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(explicit))
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    _operator(
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "low"\n',
        monkeypatch,
    )
    assert bench.resolve("specialist-security").platform == "gemini"
    assert bench.resolve("specialist-sql").effort == "low"


def test_operator_wins_over_bench_file_for_the_same_key(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = _write(
        Path.cwd().parent / "explicit.toml",
        '[bulk_reviewer]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n',
    )
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(explicit))
    _operator('[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\n', monkeypatch)
    assert bench.resolve("specialist-sql").platform == "claude-sdk"


def test_group_flags_beat_operator_bulk_but_role_table_beats_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    _operator(
        '[bulk_reviewer]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n\n'
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n',
        monkeypatch,
    )
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "gemini")
    bench.clear_cache()
    assert bench.resolve("specialist-sql").platform == "gemini"  # flag beats operator group
    sec = bench.resolve("specialist-security")
    assert (sec.platform, sec.model) == ("claude-sdk", "claude-opus")  # role table beats flag


def test_role_tables_sparse_merge_across_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    _write(
        Path.cwd() / ".argus" / "bench.toml",
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "low"\n',
    )
    _operator('[roles.specialist-sql]\neffort = "high"\n', monkeypatch)
    sql = bench.resolve("specialist-sql")
    assert (sql.platform, sql.model, sql.effort) == ("claude-sdk", "claude-opus", "high")


def test_missing_file_is_a_hard_error_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for switch in (None, "1"):
        if switch:
            monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", switch)
        monkeypatch.setenv(OPERATOR, str(Path.cwd() / "nope.toml"))
        bench.clear_cache()
        with pytest.raises(ValueError, match=OPERATOR):
            bench.load_bench()


def test_directory_path_is_a_hard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPERATOR, str(Path.cwd()))
    with pytest.raises(ValueError, match=OPERATOR):
        bench.load_bench()


def test_malformed_toml_is_a_hard_error_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _operator("[bulk_reviewer\nnot toml", monkeypatch)
    with pytest.raises(ValueError, match=OPERATOR):
        bench.load_bench()


def test_unreadable_file_is_a_hard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    path = _operator('[bulk_reviewer]\neffort = "low"\n', monkeypatch)
    path.chmod(0)
    try:
        if path.open("rb"):  # running as root can still read it; nothing to assert then
            pytest.skip("file readable despite mode 0")
    except PermissionError:
        pass
    try:
        with pytest.raises(ValueError, match=OPERATOR):
            bench.load_bench()
    finally:
        path.chmod(0o600)


def test_schema_validation_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    _operator('[roles.specialist-sql]\nplatform = "nonsense"\n', monkeypatch)
    with pytest.raises(ValueError, match="nonsense|specialist-sql"):
        bench.load_bench()
    _operator("surprise = 1\n", monkeypatch)
    with pytest.raises(ValueError, match="surprise"):
        bench.load_bench()


def test_changed_path_is_not_served_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    a = _write(
        Path.cwd().parent / "a.toml",
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "low"\n',
    )
    b = _write(
        Path.cwd().parent / "b.toml",
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "high"\n',
    )
    monkeypatch.setenv(OPERATOR, str(a))
    assert bench.resolve("specialist-sql").effort == "low"
    monkeypatch.setenv(OPERATOR, str(b))  # no explicit cache clear
    assert bench.resolve("specialist-sql").effort == "high"
    monkeypatch.delenv(OPERATOR)
    assert bench.resolve("specialist-sql").effort is None


def test_injected_settings_cannot_supply_or_suppress_it(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = MagicMock()
    settings.ARGUS_NO_BENCH_OVERRIDES = True
    settings.ARGUS_BENCH_FILE = None
    settings.ARGUS_SPECIALIST_MODEL = None
    settings.ARGUS_SPECIALIST_PLATFORM = None
    settings.ARGUS_OPERATOR_BENCH_FILE = str(Path.cwd() / "ignored.toml")
    assert bench.load_bench(settings) == bench._load_packaged_default()
    _operator(
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "low"\n',
        monkeypatch,
    )
    assert bench.load_bench(settings)["roles"]["specialist-sql"]["effort"] == "low"


def test_routing_guard_flags_added_operator_variable_lines() -> None:
    diff = "+export ARGUS_OPERATOR_BENCH_FILE=/x/bench.toml\n"
    assert _detect_bench_config_routing_lines(diff) == [
        "export ARGUS_OPERATOR_BENCH_FILE=/x/bench.toml"
    ]
