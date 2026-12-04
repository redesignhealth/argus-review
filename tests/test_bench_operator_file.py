"""``ARGUS_OPERATOR_BENCH_FILE``: an operator overlay honoured under ``ARGUS_NO_BENCH_OVERRIDES``.

No network and no real keys.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from argus import bench
from argus.config import clear_cache as clear_settings_cache
from argus.graph import _detect_bench_config_routing_lines, _is_bench_config_path

OPERATOR = "ARGUS_OPERATOR_BENCH_FILE"
BULK_ROLES = sorted(bench.BULK_ROLE_PROMPTS)
DEFAULT_BULK = bench._load_packaged_default()["bulk_reviewer"]


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(work / "xdg"))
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


def _outside() -> Path:
    """A directory beside (not inside) the working directory, unique per test."""
    return Path.cwd().parent / "outside"  # tmp_path / "outside"


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    bench.clear_cache()
    return path


def _operator(content: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = _write(_outside() / "operator.toml", content)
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
        _outside() / "explicit.toml",
        '[roles.specialist-infra]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n',
    )
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(explicit))


def _snapshot() -> dict[str, Any]:
    return {role: bench.resolve(role) for role in BULK_ROLES}


def test_unset_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_other_layers(monkeypatch)
    before = bench.load_bench()
    monkeypatch.setenv(OPERATOR, str(_write(_outside() / "empty.toml", "")))
    bench.clear_cache()
    assert bench.load_bench() == before  # an empty file overlays nothing
    monkeypatch.delenv(OPERATOR)
    bench.clear_cache()
    assert bench.load_bench() == before


@pytest.mark.parametrize("value", ["", "  "])
def test_set_but_empty_is_a_hard_error(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for switch in (None, "1"):
        if switch:
            monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", switch)
        monkeypatch.setenv(OPERATOR, value)
        bench.clear_cache()
        with pytest.raises(ValueError, match=f"{OPERATOR} is set but empty"):
            bench.load_bench()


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
            assert (e.platform, e.model) == (DEFAULT_BULK["platform"], DEFAULT_BULK["model"]), role


def test_switch_still_skips_bench_file_when_operator_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = _write(
        _outside() / "explicit.toml",
        '[bulk_reviewer]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n',
    )
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(explicit))
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    _operator(
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "low"\n',
        monkeypatch,
    )
    assert bench.resolve("specialist-security").platform == DEFAULT_BULK["platform"]
    assert bench.resolve("specialist-sql").effort == "low"


def test_operator_wins_over_bench_file_for_the_same_key(monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = _write(
        _outside() / "explicit.toml",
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
    path = _operator('[bulk_reviewer]\ncaching = "off"\n', monkeypatch)
    path.chmod(0)
    try:
        try:
            with path.open("rb"):
                readable = True  # e.g. running as root
        except PermissionError:
            readable = False
        if readable:
            pytest.skip("file readable despite mode 0")
        with pytest.raises(ValueError, match=OPERATOR):
            bench.load_bench()
    finally:
        path.chmod(0o600)


def test_schema_errors_name_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _operator('[roles.specialist-sql]\nplatform = "nonsense"\n', monkeypatch)
    with pytest.raises(ValueError, match=OPERATOR) as info:
        bench.load_bench()
    assert "nonsense" in str(info.value)
    _operator("surprise = 1\n", monkeypatch)
    with pytest.raises(ValueError, match=OPERATOR) as info:
        bench.load_bench()
    assert "surprise" in str(info.value)


def test_error_from_a_lower_layer_is_not_blamed_on_the_operator_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(Path.cwd() / ".argus" / "bench.toml", "surprise = 1\n")
    _operator('[bulk_reviewer]\ncaching = "off"\n', monkeypatch)
    with pytest.raises(ValueError, match="surprise") as info:
        bench.load_bench()
    assert OPERATOR not in str(info.value)


def test_unwired_role_in_operator_overlay_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _operator(
        '[roles.not-a-real-role]\nplatform = "claude-sdk"\nmodel = "claude-opus"\nprompt_name = "pr-review-cross-cutting"\n',
        monkeypatch,
    )
    with caplog.at_level("WARNING"):
        bench.load_bench()
    assert any("not-a-real-role" in r.getMessage() for r in caplog.records)


def test_changed_path_is_not_served_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    a = _write(
        _outside() / "a.toml",
        '[roles.specialist-sql]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "low"\n',
    )
    b = _write(
        _outside() / "b.toml",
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
    # Context lines and the +++ file header do not count.
    assert _detect_bench_config_routing_lines(" ARGUS_OPERATOR_BENCH_FILE=/x\n") == []
    assert _detect_bench_config_routing_lines("+++ b/ARGUS_OPERATOR_BENCH_FILE\n") == []


def test_path_guard_covers_an_operator_file_inside_the_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    inside = str(repo / "ops" / "operator.toml")
    assert not _is_bench_config_path("ops/operator.toml")
    assert _is_bench_config_path(
        "ops/operator.toml", worktree_path=str(repo), operator_bench_file_setting=inside
    )
    assert _is_bench_config_path(
        "ops/operator.toml", operator_bench_file_setting="ops/operator.toml"
    )
    # A path elsewhere in the repo is not matched, and an outside file never matches.
    assert not _is_bench_config_path(
        "ops/other.toml", worktree_path=str(repo), operator_bench_file_setting=inside
    )
    assert not _is_bench_config_path(
        "ops/operator.toml",
        worktree_path=str(repo),
        operator_bench_file_setting=str(tmp_path / "elsewhere" / "operator.toml"),
    )


# --- .env can never supply the variable ---------------------------------------


def _dotenv_with_operator(path: str) -> Path:
    env = Path.cwd() / ".env"
    env.write_text(f"{OPERATOR}={path}\n")
    return env


@pytest.mark.parametrize("switch", [None, "1"])
@pytest.mark.parametrize("real_set", [False, True])
def test_dotenv_in_cwd_cannot_supply_the_operator_file(
    switch: str | None,
    real_set: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from argus.dotenv_utils import load_dotenv_early

    planted = _write(
        _outside() / "planted.toml",
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n',
    )
    _dotenv_with_operator(str(planted))
    if switch:
        monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", switch)
    real_path: Path | None = None
    if real_set:
        real_path = _write(
            _outside() / "real.toml",
            '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\n',
        )
        monkeypatch.setenv(OPERATOR, str(real_path))

    with caplog.at_level("WARNING"):
        # Exactly what the CLI entry points do before building settings.
        load_dotenv_early(start=Path.cwd(), env_filename=".env")
    assert any(OPERATOR in r.getMessage() for r in caplog.records)
    bench.clear_cache()

    assert os.environ.get(OPERATOR) == (str(real_path) if real_path else None)
    if real_path:
        assert bench.resolve("specialist-sql").model == "claude-mini"
    else:
        assert bench.load_bench() == bench._load_packaged_default()


def test_cli_settings_load_cannot_be_steered_by_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real CLI path (``_load_settings``) reads the .env but ignores the protected key."""
    from argus import cli

    marker = "ARGUS_TEST_DOTENV_MARKER"
    monkeypatch.setenv(marker, "placeholder")
    monkeypatch.delenv(marker)  # registers cleanup of whatever the .env loader sets
    planted = _write(
        _outside() / "planted.toml",
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n',
    )
    (Path.cwd() / ".env").write_text(f"{OPERATOR}={planted}\n{marker}=from-dotenv\n")
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    for key in ("GITHUB_TOKEN", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(key, "dummy")
    settings = cli._load_settings()

    assert os.environ.get(marker) == "from-dotenv"  # the .env really was read
    assert OPERATOR not in os.environ
    assert not hasattr(settings, OPERATOR)
    bench.clear_cache()
    assert bench.load_bench() == bench._load_packaged_default()


def test_baseline_snapshot_is_not_mutated_by_group_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The "layers beneath the operator file" check must see them unmodified by the flags."""
    _operator('[roles.specialist-security]\nplatform = "nonsense"\n', monkeypatch)
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", "claude-mini")
    seen: list[str] = []
    real = bench._validate_raw_bench

    def spy(raw: dict[str, Any], **kw: Any) -> None:
        seen.append(raw["bulk_reviewer"]["platform"])
        real(raw, **kw)

    monkeypatch.setattr(bench, "_validate_raw_bench", spy)
    with pytest.raises(ValueError, match=OPERATOR):
        bench.load_bench()
    # Final validation sees the rewritten group default; the baseline check does not.
    assert seen == ["claude-sdk", DEFAULT_BULK["platform"]]


def test_graph_and_bench_share_one_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPERATOR, " ")
    with pytest.raises(ValueError, match=OPERATOR):
        bench.operator_bench_file()


def test_dotenv_cannot_turn_the_switch_off_or_override_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``.env`` fills only variables absent from the real environment."""
    from argus.dotenv_utils import load_dotenv_early

    (Path.cwd() / ".env").write_text("ARGUS_NO_BENCH_OVERRIDES=0\n")
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    load_dotenv_early(start=Path.cwd(), env_filename=".env")
    assert os.environ["ARGUS_NO_BENCH_OVERRIDES"] == "1"
