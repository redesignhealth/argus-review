"""Tests for the ``openai-router`` bench platform (bulk reviewers on an OpenAI-compatible router).

No network and no real keys: the OpenAI client is mocked exactly as in
``test_openai_runner.py``.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import OpenAIError

from argus import bench
from argus.bench import BenchEntry
from argus.cli import _MODEL_OVERRIDE_UNSET, _add_review_args, _check_settings
from argus.config import Settings
from argus.openai_runner import _client_credentials, run_session_openai
from tests.test_openai_runner import _make_fake_client, _make_response, _make_usage

ROUTER_MODEL = "some-router-model"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    for var in (
        "ARGUS_SPECIALIST_MODEL",
        "ARGUS_SPECIALIST_PLATFORM",
        "ARGUS_NO_BENCH_OVERRIDES",
        "ARGUS_BENCH_FILE",
    ):
        monkeypatch.delenv(var, raising=False)
    bench.clear_cache()
    yield
    bench.clear_cache()


def _settings(**overrides: Any) -> MagicMock:
    s = MagicMock()
    s.OPENAI_API_KEY = "direct-openai-key"
    s.OPENAI_BASE_URL = "https://direct.example/v1"
    s.ARGUS_ROUTER_API_KEY = "router-key"
    s.ARGUS_ROUTER_BASE_URL = "https://router.example/v1"
    s.ARGUS_SESSION_TIMEOUT = 300
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


def _entry(model: str = ROUTER_MODEL) -> BenchEntry:
    return BenchEntry(
        role="system-generalist",
        platform="openai-router",
        model=model,
        prompt_name="pr-review-subagent",
    )


# --- bench selection --------------------------------------------------------


def test_platform_and_model_select_router_with_overrides_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARGUS_NO_BENCH_OVERRIDES", "1")
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", ROUTER_MODEL)
    entry = bench.resolve("system-generalist")
    assert (entry.platform, entry.model) == ("openai-router", ROUTER_MODEL)
    assert bench.resolve("specialist-security").model == ROUTER_MODEL
    assert bench.resolve("tests-and-docs").platform == "openai-router"
    # Non-bulk roles are untouched.
    assert bench.resolve("cross-cutting").platform == "claude-sdk"
    assert bench.resolve("blocking-validator").platform == "claude-sdk"
    assert bench.runner_for(entry) is bench.PLATFORM_RUNNERS["openai-router"]


def test_platform_flag_beats_bench_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    f = tmp_path / "b.toml"
    f.write_text('[bulk_reviewer]\nplatform = "gemini"\nmodel = "gemini-mini"\n')
    monkeypatch.setenv("ARGUS_BENCH_FILE", str(f))
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", ROUTER_MODEL)
    assert bench.resolve("system-generalist").platform == "openai-router"


def test_existing_behaviour_unchanged_without_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    assert bench.resolve("system-generalist").platform == "gemini"
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", "claude-sonnet-5-5")
    bench.clear_cache()
    e = bench.resolve("system-generalist")
    assert (e.platform, e.model) == ("claude-sdk", "claude-default")


def test_router_requires_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    with pytest.raises(ValueError, match="requires a router model id"):
        bench.load_bench()


@pytest.mark.parametrize("bad", ["-rf", "a b", "a\nb", "", "x" * 129, "--flag", "a;b", "é"])
def test_router_model_shape_rejected(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", bad)
    with pytest.raises(ValueError):
        bench.load_bench()


@pytest.mark.parametrize("ok", ["some-router-model", "gpt-oss-120b", "org/model:v1.2", "auto"])
def test_router_model_shape_accepted_and_not_alias_checked(
    monkeypatch: pytest.MonkeyPatch, ok: str
) -> None:
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    monkeypatch.setenv("ARGUS_SPECIALIST_MODEL", ok)
    assert bench.resolve("system-generalist").model == ok


def test_unknown_platform_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "nope")
    with pytest.raises(ValueError, match="platform must be one of"):
        bench.load_bench()


def test_explicit_gemini_platform_without_model_uses_default_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "gemini")
    e = bench.resolve("system-generalist")
    assert (e.platform, e.model) == ("gemini", "gemini-mini")


# --- the writer / CLAUDE_DEFAULT must not follow the router model id --------


def _claude_default(env: dict[str, str]) -> str:
    out = subprocess.run(
        [sys.executable, "-c", "import argus.llm.models as m; print(m.CLAUDE_DEFAULT)"],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return out.stdout.strip()


def test_router_model_does_not_repoint_claude_default() -> None:
    base = _claude_default({"ARGUS_SPECIALIST_MODEL": "", "ARGUS_SPECIALIST_PLATFORM": ""})
    with_router = _claude_default(
        {"ARGUS_SPECIALIST_MODEL": ROUTER_MODEL, "ARGUS_SPECIALIST_PLATFORM": "openai-router"}
    )
    model_only = _claude_default(
        {"ARGUS_SPECIALIST_MODEL": "claude-x", "ARGUS_SPECIALIST_PLATFORM": ""}
    )
    claude_platform = _claude_default(
        {"ARGUS_SPECIALIST_MODEL": "claude-x", "ARGUS_SPECIALIST_PLATFORM": "claude-sdk"}
    )
    assert with_router == base
    assert model_only == "claude-x" == claude_platform


# --- credentials ------------------------------------------------------------


def test_router_credentials_never_fall_back_to_openai() -> None:
    assert _client_credentials(_entry(), _settings()) == (
        "router-key",
        "https://router.example/v1",
    )
    for missing in ("ARGUS_ROUTER_API_KEY", "ARGUS_ROUTER_BASE_URL"):
        with pytest.raises(OpenAIError, match=missing):
            _client_credentials(_entry(), _settings(**{missing: None}))


def test_openai_responses_credentials_unchanged() -> None:
    e = BenchEntry("system-generalist", "openai-responses", "gpt-mini", "pr-review-subagent")
    assert _client_credentials(e, _settings()) == (
        "direct-openai-key",
        "https://direct.example/v1",
    )


def test_settings_reads_router_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN_RO", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "direct")
    monkeypatch.setenv("ARGUS_ROUTER_API_KEY", "rk")
    monkeypatch.setenv("ARGUS_ROUTER_BASE_URL", "https://r.example/v1")
    monkeypatch.setenv("ARGUS_SPECIALIST_PLATFORM", "openai-router")
    s = Settings(_env_file=None)
    assert (s.ARGUS_ROUTER_API_KEY, s.ARGUS_ROUTER_BASE_URL) == ("rk", "https://r.example/v1")
    assert s.ARGUS_SPECIALIST_PLATFORM == "openai-router"
    assert s.OPENAI_API_KEY == "direct"


# --- runner -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_session_uses_router_client_raw_model_and_unknown_cost(
    tmp_path: Any,
) -> None:
    resp = _make_response(calls=[], text="ok", usage=_make_usage(1000, 500))
    client = _make_fake_client([resp])
    with patch("argus.openai_runner._build_client", return_value=client) as build:
        result = await run_session_openai(
            entry=_entry(),
            system_prompt="s",
            user_message="u",
            settings=_settings(ARGUS_SESSION_TIMEOUT=77),
            repo_root=str(tmp_path),
        )
    build.assert_called_once_with(
        api_key="router-key", base_url="https://router.example/v1", timeout=77
    )
    assert client.responses.create.call_args.kwargs["model"] == ROUTER_MODEL
    assert result.model == ROUTER_MODEL
    assert result.failure_reason is None
    assert result.cost_usd == 0.0


@pytest.mark.asyncio
async def test_router_session_does_not_price_lookup(tmp_path: Any) -> None:
    client = _make_fake_client([_make_response(calls=[], text="ok", usage=_make_usage(10, 10))])
    with (
        patch("argus.openai_runner._build_client", return_value=client),
        patch("argus.openai_runner.estimate_cost_usd") as price,
    ):
        await run_session_openai(
            entry=_entry("gpt-oss-120b"),
            system_prompt="s",
            user_message="u",
            settings=_settings(),
            repo_root=str(tmp_path),
        )
    price.assert_not_called()


@pytest.mark.asyncio
async def test_router_session_missing_settings_fails_without_building_client(
    tmp_path: Any,
) -> None:
    with patch("argus.openai_runner._build_client", new=MagicMock()) as build:
        result = await run_session_openai(
            entry=_entry(),
            system_prompt="s",
            user_message="u",
            settings=_settings(ARGUS_ROUTER_API_KEY=None),
            repo_root=str(tmp_path),
        )
    build.assert_not_called()
    assert result.failure_reason == "worker_crashed"


@pytest.mark.asyncio
async def test_router_session_timeout_honoured(tmp_path: Any) -> None:
    import asyncio

    async def slow(**_: Any) -> Any:
        await asyncio.sleep(5)

    client = MagicMock()
    client.responses.create = AsyncMock(side_effect=slow)
    client.close = AsyncMock()
    with patch("argus.openai_runner._build_client", return_value=client):
        result = await run_session_openai(
            entry=_entry(),
            system_prompt="s",
            user_message="u",
            settings=_settings(),
            repo_root=str(tmp_path),
            timeout_s=0.05,
        )
    assert result.failure_reason == "timeout"


# --- CLI --------------------------------------------------------------------


def test_cli_flag_default_is_unset_sentinel_and_parses() -> None:
    p = argparse.ArgumentParser()
    _add_review_args(p)
    assert p.parse_args(["--repo", "o/r", "--pr", "1"]).specialist_platform is _MODEL_OVERRIDE_UNSET
    ns = p.parse_args(
        [
            "--repo",
            "o/r",
            "--pr",
            "1",
            "--specialist-platform",
            "openai-router",
            "--specialist-model",
            ROUTER_MODEL,
        ]
    )
    assert (ns.specialist_platform, ns.specialist_model) == ("openai-router", ROUTER_MODEL)


def _cli_settings(**kw: Any) -> MagicMock:
    s = MagicMock()
    s.ANTHROPIC_API_KEY = "a"
    s.ANTHROPIC_AUTH_TOKEN = None
    s.GITHUB_TOKEN_RO = "g"
    s.OPENAI_API_KEY = "o"
    s.GOOGLE_API_KEY = None
    s.ARGUS_NO_BENCH_OVERRIDES = True
    s.ARGUS_BENCH_FILE = None
    s.ARGUS_SPECIALIST_MODEL = ROUTER_MODEL
    s.ARGUS_SPECIALIST_PLATFORM = "openai-router"
    s.ARGUS_ROUTER_API_KEY = "rk"
    s.ARGUS_ROUTER_BASE_URL = "https://router.example/v1"
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_check_settings_passes_with_router_config() -> None:
    _check_settings(_cli_settings())


@pytest.mark.parametrize("missing", ["ARGUS_ROUTER_API_KEY", "ARGUS_ROUTER_BASE_URL"])
def test_check_settings_fails_loudly_without_router_settings(
    missing: str, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        _check_settings(_cli_settings(**{missing: None}))
    assert missing in caplog.text


def test_check_settings_does_not_accept_openai_as_router_substitute() -> None:
    with pytest.raises(SystemExit):
        _check_settings(_cli_settings(ARGUS_ROUTER_API_KEY=None, OPENAI_API_KEY="present"))


def test_check_settings_rejects_non_http_router_url() -> None:
    with pytest.raises(SystemExit):
        _check_settings(_cli_settings(ARGUS_ROUTER_BASE_URL="router.example"))


def test_check_settings_does_not_require_router_keys_otherwise() -> None:
    _check_settings(
        _cli_settings(
            ARGUS_SPECIALIST_PLATFORM=None,
            ARGUS_SPECIALIST_MODEL="claude-sonnet-5-5",
            ARGUS_ROUTER_API_KEY=None,
            ARGUS_ROUTER_BASE_URL=None,
        )
    )


# --- stateless replay, cost and served models --------------------------------


def _reasoning_item(rid: str = "rs_1") -> Any:
    from openai.types.responses import ResponseReasoningItem

    return ResponseReasoningItem(id=rid, type="reasoning", summary=[])


def _resp_with_cost(response: Any, cost: Any = None, model: str | None = None) -> Any:
    if cost is not None:
        response.usage = _make_usage(10, 5).model_copy(update={"cost": cost})
    else:
        response.usage = _make_usage(10, 5)
    if model is not None:
        response.model = model
    return response


async def _run(entry: BenchEntry, responses: list[Any], tmp_path: Any) -> tuple[Any, MagicMock]:
    client = _make_fake_client(responses)
    with patch("argus.openai_runner._build_client", return_value=client):
        result = await run_session_openai(
            entry=entry,
            system_prompt="s",
            user_message="review it",
            settings=_settings(),
            repo_root=str(tmp_path),
        )
    return result, client


def _two_turns() -> list[Any]:
    first = _make_response(calls=[("glob_files", {"pattern": "*.py"})], resp_id="resp_1")
    first.output = [_reasoning_item(), *first.output]
    second = _make_response(calls=[("finish_review", {"files_explored": []})], resp_id="resp_2")
    return [first, second]


@pytest.mark.asyncio
async def test_router_replays_whole_conversation_statelessly(tmp_path: Any) -> None:
    _, client = await _run(_entry(), _two_turns(), tmp_path)
    calls = [c.kwargs for c in client.responses.create.call_args_list]
    assert len(calls) == 2
    for kw in calls:
        assert kw["store"] is False
        assert "previous_response_id" not in kw
        assert kw["instructions"] and kw["tools"]
    first_input = calls[0]["input"]
    assert first_input[0] == {"role": "user", "content": "review it"}
    second_input = calls[1]["input"]
    types = [i.get("type") or i.get("role") for i in second_input]
    # The bare reasoning item (no encrypted content) is not replayed.
    assert types == ["user", "function_call", "function_call_output"]
    assert second_input[1]["call_id"] == second_input[2]["call_id"]


@pytest.mark.asyncio
async def test_direct_openai_responses_stays_stateful(tmp_path: Any) -> None:
    entry = BenchEntry("system-generalist", "openai-responses", "gpt-mini", "pr-review-subagent")
    _, client = await _run(entry, _two_turns(), tmp_path)
    first, second = (c.kwargs for c in client.responses.create.call_args_list)
    assert first["input"] == "review it" and "store" not in first
    assert second["previous_response_id"] == "resp_1"
    assert [i["type"] for i in second["input"]] == ["function_call_output"]


@pytest.mark.asyncio
async def test_router_cost_summed_from_usage_cost(tmp_path: Any) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1, 0.25)
    _resp_with_cost(r2, 0.5)
    result, _ = await _run(_entry(), [r1, r2], tmp_path)
    assert result.cost_usd == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_router_cost_falls_back_to_zero_when_absent(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1)
    _resp_with_cost(r2, "n/a")
    with caplog.at_level(logging.WARNING, logger="argus.openai_runner"):
        result, _ = await _run(_entry(), [r1, r2], tmp_path)
    assert result.cost_usd == 0.0
    # Both turns lack a usable cost, but the session warns only once.
    assert sum("usage.cost" in m for m in caplog.messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), -0.5, "nan", "-1", True]
)
async def test_router_cost_rejects_invalid_values(
    bad: Any, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1, 0.25)
    _resp_with_cost(r2, bad)
    with caplog.at_level(logging.WARNING, logger="argus.openai_runner"):
        result, _ = await _run(_entry(), [r1, r2], tmp_path)
    assert result.cost_usd == pytest.approx(0.25)
    assert any("usage.cost" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_router_cost_accepts_numeric_string(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1, "0.25")
    _resp_with_cost(r2, " 0.5 ")
    with caplog.at_level(logging.WARNING, logger="argus.openai_runner"):
        result, _ = await _run(_entry(), [r1, r2], tmp_path)
    assert result.cost_usd == pytest.approx(0.75)
    assert not any("usage.cost" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_router_logs_distinct_served_models(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1, model="vendor/served-a")
    _resp_with_cost(r2, model="vendor/served-b")
    with caplog.at_level(logging.INFO, logger="argus.openai_runner"):
        await _run(_entry(), [r1, r2], tmp_path)
    line = next(m for m in caplog.messages if "served by" in m)
    assert "vendor/served-a, vendor/served-b" in line and ROUTER_MODEL in line


@pytest.mark.asyncio
async def test_router_served_model_is_sanitised_before_logging(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1, model="vendor/a\nFAKE LOG LINE\x1b[31m" + "x" * 500)
    _resp_with_cost(r2, model="vendor/a")
    with caplog.at_level(logging.INFO, logger="argus.openai_runner"):
        await _run(_entry(), [r1, r2], tmp_path)
    line = next(m for m in caplog.messages if "served by" in m)
    assert "\n" not in line and "\x1b" not in line
    served = line.split("served by: ", 1)[1]
    assert all(len(part) <= 120 for part in served.split(", "))


@pytest.mark.asyncio
async def test_router_keeps_reasoning_items_with_encrypted_content(tmp_path: Any) -> None:
    from openai.types.responses import ResponseReasoningItem

    r1, r2 = _two_turns()
    r1.output[0] = ResponseReasoningItem(
        id="rs_enc", type="reasoning", summary=[], encrypted_content="opaque"
    )
    _, client = await _run(_entry(), [r1, r2], tmp_path)
    second_input = client.responses.create.call_args_list[1].kwargs["input"]
    assert [i.get("type") or i.get("role") for i in second_input] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert "include" not in client.responses.create.call_args_list[1].kwargs


@pytest.mark.asyncio
async def test_router_replays_every_call_and_output_of_a_multi_call_turn(tmp_path: Any) -> None:
    first = _make_response(
        calls=[("glob_files", {"pattern": "*.py"}), ("glob_files", {"pattern": "*.md"})],
        resp_id="resp_1",
    )
    second = _make_response(calls=[("finish_review", {"files_explored": []})], resp_id="resp_2")
    _, client = await _run(_entry(), [first, second], tmp_path)
    second_input = client.responses.create.call_args_list[1].kwargs["input"]
    assert [i.get("type") or i.get("role") for i in second_input] == [
        "user",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert [i["call_id"] for i in second_input[1:3]] == [i["call_id"] for i in second_input[3:]]
    assert {i["call_id"] for i in second_input[1:3]} == {"call_1", "call_2"}


@pytest.mark.asyncio
async def test_router_finish_review_ends_session_without_another_request(tmp_path: Any) -> None:
    first = _make_response(
        calls=[
            ("glob_files", {"pattern": "*.py"}),
            ("finish_review", {"files_explored": ["a.py"]}),
        ],
        resp_id="resp_1",
    )
    unused = _make_response(calls=[("glob_files", {"pattern": "*"})], resp_id="resp_2")
    result, client = await _run(_entry(), [first, unused], tmp_path)
    assert client.responses.create.call_count == 1
    assert result.failure_reason is None
    assert "finish_review" in result.tool_names


@pytest.mark.asyncio
async def test_router_budget_nudge_follows_tool_outputs_in_history(tmp_path: Any) -> None:
    from argus.openai_runner import _MAX_TURNS_OPENAI
    from argus.runners import _NUDGE_TURNS_BEFORE_BUDGET, _TURN_BUDGET_NUDGE

    responses = [
        _make_response(calls=[("glob_files", {"pattern": "*.py"})], resp_id=f"r_{i}")
        for i in range(_MAX_TURNS_OPENAI)
    ]
    _, client = await _run(_entry(), responses, tmp_path)
    inputs = [c.kwargs["input"] for c in client.responses.create.call_args_list]
    nudge = {"role": "user", "content": _TURN_BUDGET_NUDGE}
    threshold = _MAX_TURNS_OPENAI - _NUDGE_TURNS_BEFORE_BUDGET
    assert nudge not in inputs[threshold - 1]
    first_with_nudge = inputs[threshold]
    assert first_with_nudge.count(nudge) == 1
    pos = first_with_nudge.index(nudge)
    # The nudge sits right after the previous turn's function_call_output.
    assert first_with_nudge[pos - 1]["type"] == "function_call_output"
    # The history is cumulative, so later turns keep it in the same place.
    assert inputs[threshold + 1][pos] == nudge


@pytest.mark.asyncio
async def test_router_warns_once_when_replayed_input_gets_large(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    responses = [
        _make_response(calls=[("glob_files", {"pattern": "*.py"})], resp_id=f"r_{i}")
        for i in range(3)
    ]
    responses.append(_make_response(calls=[("finish_review", {"files_explored": []})]))
    with (
        patch("argus.openai_runner._REPLAY_WARN_CHARS", 50),
        caplog.at_level(logging.WARNING, logger="argus.openai_runner"),
    ):
        await _run(_entry(), responses, tmp_path)
    assert sum("characters of input" in m for m in caplog.messages) == 1


@pytest.mark.asyncio
async def test_router_does_not_warn_about_replay_size_for_small_sessions(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="argus.openai_runner"):
        await _run(_entry(), _two_turns(), tmp_path)
    assert not any("characters of input" in m for m in caplog.messages)


# --- router base URL scheme --------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://router.example/v1",
        "http://localhost:8080/v1",
        "http://127.0.0.1:9000",
        "http://[::1]:9000/v1",
    ],
)
def test_router_base_url_accepted(url: str) -> None:
    key, base = _client_credentials(_entry(), _settings(ARGUS_ROUTER_BASE_URL=url))
    assert (key, base) == ("router-key", url)


@pytest.mark.parametrize(
    "url",
    [
        "http://router.example/v1",
        "router.example",
        "ftp://router.example",
        "https://",
        "http://",
        "https://user:pw@router.example/v1",
        "https://user@router.example/v1",
    ],
)
def test_router_base_url_rejected_in_client_credentials(url: str) -> None:
    with pytest.raises(OpenAIError, match="ARGUS_ROUTER_BASE_URL"):
        _client_credentials(_entry(), _settings(ARGUS_ROUTER_BASE_URL=url))


def test_check_settings_rejects_cleartext_remote_url_and_reports_everything(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(SystemExit):
        _check_settings(
            _cli_settings(
                ARGUS_ROUTER_BASE_URL="http://router.example/v1", ARGUS_ROUTER_API_KEY=None
            )
        )
    assert "ARGUS_ROUTER_API_KEY" in caplog.text
    assert "ARGUS_ROUTER_BASE_URL" in caplog.text and "https://" in caplog.text


def test_check_settings_allows_localhost_http() -> None:
    _check_settings(_cli_settings(ARGUS_ROUTER_BASE_URL="http://localhost:8080/v1"))


def test_client_credentials_use_the_stripped_url() -> None:
    _, base = _client_credentials(
        _entry(), _settings(ARGUS_ROUTER_BASE_URL="  https://router.example/v1\n")
    )
    assert base == "https://router.example/v1"


def test_client_credentials_blank_url_is_missing() -> None:
    with pytest.raises(OpenAIError, match="required"):
        _client_credentials(_entry(), _settings(ARGUS_ROUTER_BASE_URL="   "))


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("router.example", "must be an https:// URL"),
        ("ftp://router.example", "must be an https:// URL"),
        ("http://router.example/v1", "must use https://"),
        ("https://user:pw@router.example/v1", "must not contain credentials"),
    ],
)
def test_check_settings_reports_invalid_url_under_its_own_heading(
    url: str, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        _check_settings(_cli_settings(ARGUS_ROUTER_BASE_URL=url, ARGUS_ROUTER_API_KEY=None))
    assert "Invalid settings: ARGUS_ROUTER_BASE_URL " + reason in caplog.text
    assert "Missing required secrets: ARGUS_ROUTER_API_KEY." in caplog.text
    assert "BASE_URL" not in caplog.text.split("Missing required secrets:")[1]


def test_check_settings_accepts_url_with_surrounding_whitespace() -> None:
    _check_settings(_cli_settings(ARGUS_ROUTER_BASE_URL=" https://router.example/v1 "))


@pytest.mark.asyncio
async def test_router_logs_dropped_reasoning_once_at_debug(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="argus.openai_runner"):
        await _run(_entry(), _two_turns(), tmp_path)
    assert sum("drops reasoning items" in m for m in caplog.messages) == 1


@pytest.mark.asyncio
async def test_router_requested_model_is_sanitised_in_served_log(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    r1, r2 = _two_turns()
    _resp_with_cost(r1, model="vendor/a")
    _resp_with_cost(r2, model="vendor/a")
    with caplog.at_level(logging.INFO, logger="argus.openai_runner"):
        await _run(_entry("bad\nFAKE LOG"), [r1, r2], tmp_path)
    line = next(m for m in caplog.messages if "served by" in m)
    assert "\n" not in line and "badFAKE LOG" in line


def test_check_settings_treats_whitespace_only_url_as_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(SystemExit):
        _check_settings(_cli_settings(ARGUS_ROUTER_BASE_URL="   "))
    assert "Missing required secrets: ARGUS_ROUTER_BASE_URL." in caplog.text
    assert "Invalid settings" not in caplog.text


def test_check_settings_reports_missing_key_and_invalid_url_together(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(SystemExit):
        _check_settings(
            _cli_settings(ARGUS_ROUTER_API_KEY=None, ARGUS_ROUTER_BASE_URL="ftp://router.example")
        )
    assert "Invalid settings: ARGUS_ROUTER_BASE_URL must be an https:// URL" in caplog.text
    assert "Missing required secrets: ARGUS_ROUTER_API_KEY." in caplog.text


@pytest.mark.asyncio
async def test_router_replay_warning_counts_kept_items_and_fires_once(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from openai.types.responses import ResponseReasoningItem

    # Tiny user message and tiny function_call arguments, so only the kept
    # reasoning item and the tool outputs can cross the threshold. The dropped
    # reasoning item is huge: if it were counted, the warning would report 5000+.
    responses = []
    for i in range(3):
        r = _make_response(calls=[("glob_files", {"pattern": "*.nomatch"})], resp_id=f"r_{i}")
        r.output[0:0] = [
            ResponseReasoningItem(id="rs_drop_" + "d" * 5000, type="reasoning", summary=[]),
            ResponseReasoningItem(
                id=f"rs_{i}", type="reasoning", summary=[], encrypted_content="e" * 300
            ),
        ]
        responses.append(r)
    responses.append(_make_response(calls=[("finish_review", {"files_explored": []})]))
    client = _make_fake_client(responses)
    with (
        patch("argus.openai_runner._build_client", return_value=client),
        patch("argus.openai_runner._REPLAY_WARN_CHARS", 1000),
        caplog.at_level(logging.WARNING, logger="argus.openai_runner"),
    ):
        await run_session_openai(
            entry=_entry(),
            system_prompt="s",
            user_message="x",
            settings=_settings(),
            repo_root=str(tmp_path),
        )
    warnings = [m for m in caplog.messages if "characters of input" in m]
    assert len(warnings) == 1
    reported = int(re.search(r"replays (\d+) characters", warnings[0]).group(1))  # type: ignore[union-attr]
    assert 1000 < reported < 3000


@pytest.mark.asyncio
async def test_router_session_started_line_sanitises_model(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    resp = _make_response(calls=[], text="ok", usage=_make_usage(1, 1))
    client = _make_fake_client([resp])
    with (
        patch("argus.openai_runner._build_client", return_value=client),
        caplog.at_level(logging.INFO, logger="argus.openai_runner"),
    ):
        await run_session_openai(
            entry=_entry("bad\nFAKE LOG"),
            system_prompt="s",
            user_message="u",
            settings=_settings(),
            repo_root=str(tmp_path),
        )
    line = next(m for m in caplog.messages if "session started" in m)
    assert "\n" not in line and "badFAKE LOG" in line
