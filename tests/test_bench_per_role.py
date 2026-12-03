"""Per-role overrides of the bulk reviewers: ``[roles.<bulk role>]`` tables and ``effort``.

Covers resolution, inheritance from ``[bulk_reviewer]``, layer and group-flag
precedence, validation (messages name the role), runner/model actually used per
role, ``effort`` pass-through, and the per-role ``reviewer_models`` report.
No network and no real keys.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from argus import bench, graph
from argus import runners as runners_module
from argus.config import clear_cache as clear_settings_cache
from argus.llm.models import resolve as resolve_alias
from argus.pipeline_models import SystemGroup

BULK_ROLES = sorted(bench.BULK_ROLE_PROMPTS)


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for var in (
        "ARGUS_NO_BENCH_OVERRIDES",
        "ARGUS_BENCH_FILE",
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


def _repo_local(content: str) -> Path:
    return _write(Path.cwd() / ".argus" / "bench.toml", content)


def _settings(**kw: Any) -> MagicMock:
    s = MagicMock()
    s.ARGUS_NO_BENCH_OVERRIDES = False
    s.ARGUS_BENCH_FILE = None
    s.ARGUS_SPECIALIST_MODEL = None
    s.ARGUS_SPECIALIST_PLATFORM = None
    for k, v in kw.items():
        setattr(s, k, v)
    return s


# --- resolution and inheritance ----------------------------------------------


def test_without_role_tables_every_bulk_role_equals_the_group_default() -> None:
    for role in BULK_ROLES:
        e = bench.resolve(role)
        assert (e.platform, e.model, e.caching, e.effort) == ("gemini", "gemini-mini", "auto", None)


def test_role_table_changes_only_that_role() -> None:
    _repo_local('[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n')
    sec = bench.resolve("specialist-security")
    assert (sec.platform, sec.model) == ("claude-sdk", "claude-opus")  # platform given explicitly
    assert sec.prompt_name == "pr-review-specialist-security"  # built-in prompt kept
    for role in BULK_ROLES:
        if role != "specialist-security":
            assert bench.resolve(role).platform == "gemini"


def test_unspecified_keys_inherit_from_bulk_reviewer() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n'
        'caching = "off"\neffort = "low"\n\n[roles.specialist-sql]\neffort = "high"\n'
    )
    sql = bench.resolve("specialist-sql")
    assert (sql.platform, sql.model, sql.caching, sql.effort) == (
        "openai-responses",
        "gpt-mini",
        "off",
        "high",
    )
    other = bench.resolve("specialist-infra")
    assert (other.caching, other.effort) == ("off", "low")


def test_system_generalist_and_tests_and_docs_accept_tables() -> None:
    _repo_local(
        '[roles.system-generalist]\nplatform = "claude-sdk"\nmodel = "claude-mini"\n\n'
        '[roles.tests-and-docs]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n'
    )
    assert bench.resolve("system-generalist").platform == "claude-sdk"
    assert bench.resolve("tests-and-docs").platform == "openai-responses"
    assert bench.resolve("specialist-sql").platform == "gemini"


def test_router_role_needs_explicit_platform_and_valid_id() -> None:
    _repo_local(
        '[roles.specialist-sql]\nplatform = "openai-router"\nmodel = "vendor/some-model:1"\n'
    )
    e = bench.resolve("specialist-sql")
    assert (e.platform, e.model) == ("openai-router", "vendor/some-model:1")


def test_layers_merge_per_role_key_with_bench_file_winning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        tmp_path / "xdg" / "argus" / "bench.toml",
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-mini"\ncaching = "off"\n',
    )
    _repo_local('[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n')
    e = bench.resolve("specialist-security")
    assert (e.model, e.caching) == ("claude-opus", "off")  # repo-local beats user-global per key
    explicit = _write(
        tmp_path / "explicit.toml",
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-default"\n',
    )
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(explicit))
    bench.clear_cache()
    e = bench.resolve("specialist-security")
    assert (e.model, e.caching) == ("claude-default", "off")


# --- group flags ---------------------------------------------------------------


def test_group_flag_sets_bulk_default_and_per_role_table_still_wins(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _repo_local('[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n')
    s = _settings(ARGUS_SPECIALIST_PLATFORM="openai-responses", ARGUS_SPECIALIST_MODEL="gpt-mini")
    with caplog.at_level(logging.INFO, logger="argus.bench"):
        sec = bench.resolve("specialist-security", settings=s)
        sql = bench.resolve("specialist-sql", settings=s)
    assert (sec.platform, sec.model) == ("claude-sdk", "claude-opus")
    assert (sql.platform, sql.model) == ("openai-responses", "gpt-mini")
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(info) == 1
    assert "specialist-security=claude-sdk:claude-opus" in info[0]
    assert "specialist-sql" not in info[0]


def test_group_flag_info_log_names_group_default_and_differing_roles(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _repo_local(
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n\n'
        '[roles.specialist-sql]\nplatform = "openai-responses"\nmodel = "gpt-mini"\n'
    )
    s = _settings(ARGUS_SPECIALIST_PLATFORM="openai-responses", ARGUS_SPECIALIST_MODEL="gpt-mini")
    with caplog.at_level(logging.INFO, logger="argus.bench"):
        bench.load_bench(settings=s)
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(info) == 1
    assert "group default to openai-responses:gpt-mini" in info[0]
    assert info[0].endswith("specialist-security=claude-sdk:claude-opus")
    assert "specialist-sql" not in info[0]  # same as the group default: not listed


def test_group_flag_suffix_only_on_platform_model_mismatch() -> None:
    s = _settings(ARGUS_SPECIALIST_MODEL="claude-x")
    _repo_local("[roles.specialist-sql]\nbogus = 1\n")
    with pytest.raises(ValueError, match="Unknown key") as exc:
        bench.resolve("specialist-sql", settings=s)
    assert "checked against the final group default" not in str(exc.value)
    _repo_local('[roles.specialist-sql]\ncaching = "maybe"\n')
    with pytest.raises(ValueError) as exc2:
        bench.resolve("specialist-sql", settings=s)
    assert "checked against the final group default" not in str(exc2.value)


def test_malformed_bulk_reviewer_with_group_flags_raises_the_named_error() -> None:
    _repo_local('bulk_reviewer = "oops"\n')
    for s in (
        _settings(ARGUS_SPECIALIST_MODEL="claude-x"),
        _settings(ARGUS_SPECIALIST_PLATFORM="gemini"),
    ):
        with pytest.raises(ValueError, match=r"\[bulk_reviewer\] must be a table"):
            bench.load_bench(settings=s)


def test_group_flag_without_role_tables_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    s = _settings(ARGUS_SPECIALIST_MODEL="claude-x")
    with caplog.at_level(logging.INFO, logger="argus.bench"):
        for role in BULK_ROLES:
            assert bench.resolve(role, settings=s).platform == "claude-sdk"
    assert not [r for r in caplog.records if r.levelno == logging.INFO]


def test_group_flag_applies_to_every_bulk_role_when_overrides_disabled() -> None:
    _repo_local(
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n'
    )  # ignored
    s = _settings(
        ARGUS_NO_BENCH_OVERRIDES=True,
        ARGUS_SPECIALIST_PLATFORM="openai-router",
        ARGUS_SPECIALIST_MODEL="router-model",
    )
    for role in BULK_ROLES:
        e = bench.resolve(role, settings=s)
        assert (e.platform, e.model) == ("openai-router", "router-model")


def test_model_only_role_table_inherits_the_group_platform_never_infers() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "openai-router"\nmodel = "vendor/base"\n\n'
        '[roles.specialist-sql]\nmodel = "gpt-oss-120b"\n'  # a gpt-* id would infer openai-responses
    )
    e = bench.resolve("specialist-sql")
    assert (e.platform, e.model) == ("openai-router", "gpt-oss-120b")
    assert bench.resolve("specialist-infra").model == "vendor/base"


def test_model_only_role_table_with_incompatible_group_platform_fails_naming_the_role() -> None:
    _repo_local('[roles.specialist-sql]\nmodel = "claude-mini"\n')  # group default is gemini
    with pytest.raises(ValueError, match=r"\[roles\.specialist-sql\]: model 'claude-mini' is not"):
        bench.load_bench()


def test_individual_role_tables_still_infer_the_platform() -> None:
    assert (
        bench._infer_platforms_for_overlay({"roles": {"cross-cutting": {"model": "claude-mini"}}})[
            "roles"
        ]["cross-cutting"]["platform"]
        == "claude-sdk"
    )
    out = bench._infer_platforms_for_overlay(
        {"roles": {"specialist-sql": {"model": "claude-mini"}}}
    )
    assert "platform" not in out["roles"]["specialist-sql"]


def test_platform_only_role_table_is_validated_against_the_flag_rewritten_group() -> None:
    _repo_local('[roles.specialist-sql]\nplatform = "gemini"\n')  # fine against the gemini default
    assert bench.resolve("specialist-sql").platform == "gemini"
    s = _settings(ARGUS_SPECIALIST_MODEL="claude-x")  # group becomes claude-sdk:claude-default
    with pytest.raises(ValueError) as exc:
        bench.resolve("specialist-sql", settings=s)
    msg = str(exc.value)
    assert "[roles.specialist-sql]" in msg and "model is required" in msg
    assert "--specialist-platform/--specialist-model rewrote [bulk_reviewer] to claude-sdk" in msg


def test_model_only_role_table_is_validated_against_the_flag_rewritten_group() -> None:
    _repo_local('[roles.specialist-sql]\nmodel = "gemini-mini"\n')
    s = _settings(ARGUS_SPECIALIST_MODEL="claude-x")
    with pytest.raises(ValueError, match=r"\[roles\.specialist-sql\]: model 'gemini-mini' is not"):
        bench.resolve("specialist-sql", settings=s)


# --- validation (errors name the role) --------------------------------------------


@pytest.mark.parametrize(
    ("toml", "match"),
    [
        (
            '[roles.specialist-infra]\nprompt_name = "pr-review-subagent"\n',
            r"\[roles\.specialist-infra\]: prompt_name is not configurable",
        ),
        (
            "[roles.specialist-infra]\nbogus = 1\n",
            r"Unknown key\(s\) in \[roles\.specialist-infra\]",
        ),
        (
            '[roles.specialist-infra]\nplatform = "claude-sdk"\n',
            r"\[roles\.specialist-infra\]: platform 'claude-sdk' differs .* model is required",
        ),
        (
            '[roles.specialist-infra]\nplatform = "gemini"\nmodel = "claude-mini"\n',
            r"\[roles\.specialist-infra\]: model 'claude-mini' is not compatible",
        ),
        (
            '[roles.specialist-infra]\nplatform = "nope"\nmodel = "x"\n',
            r"\[roles\.specialist-infra\]: platform must be one of",
        ),
        (
            '[roles.specialist-infra]\ncaching = "maybe"\n',
            r"\[roles\.specialist-infra\]: caching must be one of",
        ),
        (
            '[roles.specialist-infra]\nplatform = "openai-router"\nmodel = "-bad id"\n',
            r"\[roles\.specialist-infra\]: router model id",
        ),
        (
            '[roles.specialist-infra]\nmodel = "not-an-alias"\n',
            r"\[roles\.specialist-infra\]: model 'not-an-alias' is not a known model alias",
        ),
        (
            '[roles.specialist-infra]\neffort = "low"\n',
            r"\[roles\.specialist-infra\]: effort is not supported on platform 'gemini'",
        ),
        ('[roles.specialist-typo]\nmodel = "claude-mini"\n', r"not a bulk reviewer role"),
    ],
)
def test_invalid_role_tables_fail_at_load_naming_the_role(toml: str, match: str) -> None:
    _repo_local(toml)
    with pytest.raises(ValueError, match=match):
        bench.load_bench()


# --- effort ------------------------------------------------------------------------


def test_effort_defaults_to_unset_everywhere() -> None:
    assert all(e.effort is None for e in bench.resolved_roles().values())


def test_effort_accepted_on_claude_and_openai_bulk_and_individual_roles() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "low"\n\n'
        '[roles.specialist-security]\neffort = "high"\n\n'
        '[roles.specialist-sql]\nplatform = "openai-responses"\nmodel = "gpt-mini"\neffort = "medium"\n\n'
        '[roles.cross-cutting]\neffort = "high"\n'
    )
    assert bench.resolve("specialist-security").effort == "high"
    assert bench.resolve("specialist-sql").effort == "medium"
    assert bench.resolve("specialist-infra").effort == "low"
    assert bench.resolve("cross-cutting").effort == "high"


def test_effort_rejected_on_gemini_and_for_bad_values() -> None:
    _repo_local('[bulk_reviewer]\neffort = "high"\n')
    with pytest.raises(ValueError, match=r"\[bulk_reviewer\]: effort is not supported"):
        bench.load_bench()
    _repo_local(
        '[roles.cross-cutting]\nplatform = "gemini"\nmodel = "gemini-mini"\neffort = "low"\n'
    )
    with pytest.raises(ValueError, match=r"\[roles\.cross-cutting\]: effort is not supported"):
        bench.load_bench()
    _repo_local('[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "max"\n')
    with pytest.raises(ValueError, match="effort must be one of"):
        bench.load_bench()


def test_effort_none_is_rejected_on_bulk_reviewer_and_non_bulk_roles() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "none"\n'
    )
    with pytest.raises(ValueError, match=r"\[bulk_reviewer\]: effort must be one of") as exc:
        bench.load_bench()
    assert "none" not in str(exc.value).split("got")[0]
    _repo_local(
        '[roles.cross-cutting]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "none"\n'
    )
    with pytest.raises(ValueError, match=r"\[roles\.cross-cutting\]: effort must be one of"):
        bench.load_bench()


def test_effort_none_role_opt_out_works_with_group_flags() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "low"\n\n'
        '[roles.specialist-sql]\neffort = "none"\n'
    )
    s = _settings(ARGUS_SPECIALIST_PLATFORM="gemini")  # group moves to gemini (no effort support)
    # the bulk default still carries effort from the file, so gemini rejects it ...
    with pytest.raises(ValueError, match=r"\[bulk_reviewer\]: effort is not supported"):
        bench.load_bench(settings=s)
    # ... while a role-level opt-out resolves cleanly under claude-sdk flags.
    s2 = _settings(ARGUS_SPECIALIST_PLATFORM="claude-sdk")
    assert bench.resolve("specialist-sql", settings=s2).effort is None
    assert bench.resolve("specialist-infra", settings=s2).effort == "low"


def test_effort_error_hint_mentions_none_only_for_bulk_role_tables() -> None:
    _repo_local('[roles.specialist-infra]\neffort = "low"\n')
    with pytest.raises(ValueError) as bulk_exc:
        bench.load_bench()
    assert "opt out" in str(bulk_exc.value)
    _repo_local('[bulk_reviewer]\neffort = "high"\n')
    with pytest.raises(ValueError) as group_exc:
        bench.load_bench()
    assert "opt out" not in str(group_exc.value)


def test_inherited_effort_is_rejected_when_a_role_moves_to_gemini() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "low"\n\n'
        '[roles.specialist-sql]\nplatform = "gemini"\nmodel = "gemini-mini"\n'
    )
    with pytest.raises(ValueError, match=r"\[roles\.specialist-sql\]: effort is not supported"):
        bench.load_bench()


def test_role_can_opt_out_of_an_inherited_effort_with_none() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "low"\n\n'
        '[roles.specialist-sql]\nplatform = "gemini"\nmodel = "gemini-mini"\neffort = "none"\n\n'
        '[roles.specialist-infra]\neffort = "none"\n'
    )
    assert bench.resolve("specialist-sql").effort is None
    assert bench.resolve("specialist-sql").platform == "gemini"
    assert bench.resolve("specialist-infra").effort is None
    assert bench.resolve("specialist-security").effort == "low"


def test_inherited_effort_error_names_the_opt_out() -> None:
    _repo_local(
        '[bulk_reviewer]\nplatform = "claude-sdk"\nmodel = "claude-mini"\neffort = "low"\n\n'
        '[roles.specialist-sql]\nplatform = "gemini"\nmodel = "gemini-mini"\n'
    )
    with pytest.raises(ValueError, match=r"effort = \'none\'"):
        bench.load_bench()


# --- which runner and model each role actually uses ---------------------------------


def _fake_session(model: str) -> MagicMock:
    return MagicMock(
        result_text='{"system_group": "g", "findings": [], "files_explored": []}',
        failure_reason=None,
        timed_out=False,
        cost_usd=0.0,
        tool_call_count=0,
        tool_names=[],
        context7_call_count=0,
        model=model,
        result_text_length=0,
        duration_seconds=1.0,
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        finished_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


@pytest.mark.asyncio
async def test_per_role_table_changes_runner_and_model_for_that_role_only() -> None:
    _repo_local(
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "high"\n'
    )
    group = SystemGroup(name="backend", files=["src/app.py"], conventions="", review_focus="")
    diff = "diff --git a/src/app.py b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n"
    settings = MagicMock(CONTEXT7_API_KEY=None)
    with (
        patch("argus.runners.fetch_prompt", new_callable=AsyncMock, return_value="p"),
        patch(
            "argus.runners._run_session_isolated",
            new_callable=AsyncMock,
            return_value=_fake_session("claude"),
        ) as claude,
        patch(
            "argus.gemini_runner.run_session_gemini",
            new_callable=AsyncMock,
            return_value=_fake_session("gemini"),
        ) as gemini,
    ):
        await runners_module.run_specialist_reviewer("security", group, diff, settings=settings)
        assert claude.call_count == 1 and gemini.call_count == 0
        assert claude.call_args.kwargs["model"] == resolve_alias("claude-opus")
        assert claude.call_args.kwargs["effort"] == "high"

        await runners_module.run_specialist_reviewer("sql", group, diff, settings=settings)
        assert claude.call_count == 1 and gemini.call_count == 1
        assert gemini.call_args.kwargs["entry"].model == "gemini-mini"


@pytest.mark.asyncio
async def test_claude_adapter_omits_effort_when_unset() -> None:
    entry = bench.BenchEntry(
        role="specialist-sql", platform="claude-sdk", model="claude-mini", prompt_name="x"
    )
    with patch(
        "argus.runners._run_session_isolated", new_callable=AsyncMock, return_value=MagicMock()
    ) as isolated:
        await bench._claude_sdk_runner(
            entry=entry, system_prompt="s", user_message="u", timeout_s=1, cwd=".", label="l"
        )
    assert "effort" not in isolated.call_args.kwargs


def test_effort_reaches_the_subprocess_worker_and_claude_options() -> None:
    import inspect

    mock_process = MagicMock()
    mock_process.is_alive.return_value = False
    recv = MagicMock()
    recv.poll.return_value = True
    recv.recv.return_value = _fake_session("claude")
    ctx = MagicMock()
    ctx.Pipe.return_value = (recv, MagicMock())
    ctx.Process.return_value = mock_process
    with patch("multiprocessing.get_context", return_value=ctx):
        runners_module._run_session_in_subprocess(
            model="m",
            system_prompt="s",
            user_message="u",
            anthropic_api_key="k",
            context7_key=None,
            cwd="/tmp/x",
            label="l",
            effort="medium",
        )
    params = list(inspect.signature(runners_module._validator_worker).parameters)[1:]
    sent = dict(zip(params, ctx.Process.call_args.kwargs["args"][1:]))
    assert sent["effort"] == "medium"


def test_claude_options_receive_effort() -> None:
    import asyncio

    from tests.test_runners_context_usage import _FakeClient, _settings as ctx_settings

    for effort in ("high", None):
        with (
            patch("argus.runners.ClaudeSDKClient", return_value=_FakeClient([])),
            patch("argus.runners.ClaudeAgentOptions") as options,
        ):
            asyncio.run(
                runners_module._run_claude_session(
                    model="m",
                    system_prompt="s",
                    user_message="u",
                    settings=ctx_settings(),
                    label="l",
                    repo_root="/tmp/x",
                    effort=effort,
                )
            )
        assert options.call_args.kwargs["effort"] == effort


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["openai-responses", "openai-router"])
async def test_openai_runner_sends_reasoning_effort_only_when_set(
    platform: str, tmp_path: Path
) -> None:
    from argus.openai_runner import run_session_openai
    from tests.test_openai_runner import _make_fake_client, _make_response, _make_usage

    settings = MagicMock(
        OPENAI_API_KEY="k",
        OPENAI_BASE_URL=None,
        ARGUS_ROUTER_API_KEY="rk",
        ARGUS_ROUTER_BASE_URL="https://router.example/v1",
        ARGUS_SESSION_TIMEOUT=30,
    )
    sent: dict[str | None, dict[str, Any]] = {}
    for effort in ("high", None):
        entry = bench.BenchEntry(
            role="specialist-sql",
            platform=platform,
            model="gpt-mini" if platform == "openai-responses" else "router-model",
            prompt_name="x",
            effort=effort,
        )
        client = _make_fake_client([_make_response(calls=[], text="ok", usage=_make_usage(1, 1))])
        with patch("argus.openai_runner._build_client", return_value=client):
            await run_session_openai(
                entry=entry,
                system_prompt="s",
                user_message="u",
                settings=settings,
                repo_root=str(tmp_path),
            )
        sent[effort] = client.responses.create.call_args.kwargs
    assert sent["high"]["reasoning"] == {"effort": "high"}
    assert "reasoning" not in sent[None]


# --- reporting -------------------------------------------------------------------------


def test_reviewer_models_map_reports_each_role_truthfully() -> None:
    _repo_local(
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "high"\n\n'
        '[roles.specialist-sql]\nplatform = "openai-router"\nmodel = "vendor/model"\n'
    )
    with patch("argus.graph.get_settings", return_value=_settings()):
        m = graph._reviewer_models_map()
    assert set(m) == set(bench.resolved_roles(settings=_settings()))
    assert m["specialist-security"].model == resolve_alias("claude-opus")
    assert (m["specialist-security"].platform, m["specialist-security"].effort) == (
        "claude-sdk",
        "high",
    )
    assert (m["specialist-sql"].platform, m["specialist-sql"].model) == (
        "openai-router",
        "vendor/model",
    )
    assert m["specialist-infra"].model == resolve_alias("gemini-mini")
    assert m["specialist-infra"].effort is None


def test_subagent_model_stays_the_bulk_default_when_a_role_differs() -> None:
    _repo_local('[roles.system-generalist]\nplatform = "claude-sdk"\nmodel = "claude-opus"\n')
    with patch("argus.graph.get_settings", return_value=_settings()):
        assert graph._bulk_reviewer_model_label() == resolve_alias("gemini-mini")


def test_reviewer_models_map_is_empty_when_bench_cannot_resolve(
    caplog: pytest.LogCaptureFixture,
) -> None:
    s = _settings(ARGUS_SPECIALIST_PLATFORM="openai-router")  # router without a model id
    with patch("argus.graph.get_settings", return_value=s), caplog.at_level(logging.WARNING):
        assert graph._reviewer_models_map() == {}
    assert any(
        "Could not resolve the per-role reviewer models" in r.message for r in caplog.records
    )


def test_reviewer_models_map_tolerates_malformed_config_shape(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for exc in (TypeError("x"), AttributeError("x")):
        with (
            patch("argus.bench.resolved_roles", side_effect=exc),
            patch("argus.bench.load_bench", side_effect=exc),
            patch("argus.graph.get_settings", return_value=_settings()),
            caplog.at_level(logging.WARNING),
        ):
            assert graph._reviewer_models_map() == {}
            assert graph._bulk_reviewer_model_label() is None


def test_reviewer_models_map_follows_the_specialist_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", "vendor/router-model")
    clear_settings_cache()
    bench.clear_cache()
    m = graph._reviewer_models_map()  # real settings, read from the environment
    for role in ("specialist-infra", "system-generalist", "tests-and-docs"):
        assert (m[role].platform, m[role].model) == ("openai-router", "vendor/router-model")
    assert m["cross-cutting"].platform != "openai-router"


# --- halted and lite paths carry the field -------------------------------------------


async def test_halted_round_reports_no_reviewer_models() -> None:
    from argus.scope import halt_response
    from tests.run_review_helpers import HEAD, _run

    halted = halt_response("scope_split", "two behaviors", HEAD).model_dump()
    with patch("argus.graph.get_settings", return_value=_settings()):
        resp, backend, _ = await _run({"response": halted, "head_sha": HEAD, "findings": []})
    assert resp.halt is not None
    assert resp.reviewer_models == {}  # nothing was dispatched
    row = backend.upsert_completed_row.call_args.kwargs["row"]
    assert row.result_json["halt"]["code"] == "scope_split"
    assert row.result_json["reviewer_models"] == {}
    assert row.subagent_model == resolve_alias("gemini-mini")


@pytest.mark.parametrize("code", ["scope_unverified", "dispatch_budget_exceeded"])
async def test_every_pre_dispatch_halt_reports_no_reviewer_models(code: str) -> None:
    from argus.scope import halt_response
    from tests.run_review_helpers import HEAD, _run

    halted = halt_response(code, "d", HEAD).model_dump()  # type: ignore[arg-type]
    with patch("argus.graph.get_settings", return_value=_settings()):
        resp, _, _ = await _run({"response": halted, "head_sha": HEAD, "findings": []})
    assert resp.halt is not None and resp.halt.code == code
    assert resp.reviewer_models == {}


async def test_gap_fill_cap_halt_still_reports_reviewer_models() -> None:
    """Raised after the fan-out, so reviewers ran and the configured map is reported."""
    from argus.scope import halt_response
    from tests.run_review_helpers import HEAD, _run, _scope_dict

    halted = halt_response("gap_fill_cap_exceeded", "too many gaps", HEAD).model_dump()
    with patch("argus.graph.get_settings", return_value=_settings()):
        resp, backend, _ = await _run(
            {"response": halted, "head_sha": HEAD, "findings": [], "scope": _scope_dict()}
        )
    assert resp.halt is not None and resp.halt.code == "gap_fill_cap_exceeded"
    assert set(resp.reviewer_models) == set(bench.resolved_roles(settings=_settings()))
    stored = backend.upsert_completed_row.call_args.kwargs["row"].result_json
    assert stored["reviewer_models"]


async def test_degraded_coverage_halt_still_reports_reviewer_models() -> None:
    """Assigned after the map is resolved, so the map is present."""
    from argus.models import ReviewResponse, RiskLevel, Verdict
    from tests.run_review_helpers import HEAD, _run, _scope_dict

    blocking = ReviewResponse(
        verdict=Verdict.BLOCKING, risk_level=RiskLevel.HIGH, review_comment="x"
    ).model_dump()
    failed = [{"system_group": "specialist-sql", "findings": [], "failure_reason": "timeout"}]
    with patch("argus.graph.get_settings", return_value=_settings()):
        resp, _, _ = await _run(
            {"response": blocking, "head_sha": HEAD, "findings": failed, "scope": _scope_dict()}
        )
    assert resp.halt is not None and resp.halt.code == "degraded_coverage"
    assert set(resp.reviewer_models) == set(bench.resolved_roles(settings=_settings()))


async def test_full_review_populates_reviewer_models_from_the_bench() -> None:
    from argus.models import ReviewResponse, RiskLevel, Verdict
    from tests.run_review_helpers import HEAD, _run, _scope_dict

    _repo_local(
        '[roles.specialist-security]\nplatform = "claude-sdk"\nmodel = "claude-opus"\neffort = "high"\n'
    )
    full = ReviewResponse(
        verdict=Verdict.APPROVE, risk_level=RiskLevel.LOW, review_comment="ok"
    ).model_dump()
    with patch("argus.graph.get_settings", return_value=_settings()):
        resp, backend, _ = await _run(
            {"response": full, "head_sha": HEAD, "findings": [], "scope": _scope_dict()}
        )
    assert set(resp.reviewer_models) == set(bench.resolved_roles(settings=_settings()))
    assert resp.reviewer_models["specialist-security"].effort == "high"
    stored = backend.upsert_completed_row.call_args.kwargs["row"].result_json["reviewer_models"]
    assert stored["specialist-security"]["platform"] == "claude-sdk"


async def test_lite_round_reports_an_empty_reviewer_models_map() -> None:
    from argus.models import ReviewResponse, RiskLevel, Verdict
    from tests.run_review_helpers import HEAD, _run, _scope_dict

    lite = ReviewResponse(
        verdict=Verdict.APPROVE, risk_level=RiskLevel.LOW, review_comment="ok", lite_mode=True
    ).model_dump()
    resp, backend, _ = await _run(
        {
            "response": lite,
            "head_sha": HEAD,
            "findings": [],
            "is_lite": True,
            "scope": _scope_dict(),
        }
    )
    assert resp.reviewer_models == {}
    assert backend.upsert_completed_row.call_args.kwargs["row"].result_json["reviewer_models"] == {}
