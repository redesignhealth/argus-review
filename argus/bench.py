"""Bench configuration: which platform/model a leaf reviewer runs on.

A "bench" is a lightweight, human-edited TOML config that decides which
LLM *platform* (Claude Agent SDK and Gemini have packaged defaults;
OpenAI Responses has a real runner too, see ``argus.openai_runner``;
opt-in; ``openai-router`` reuses that runner against an OpenAI-compatible
model router with its own credentials and opaque model ids) and *model* each leaf reviewer in the review pipeline runs on.
This is deliberately NOT a dynamic/adaptive routing system -- it is a static,
PR-reviewed config with a human-editable override chain, in the same
spirit as ``argus.prompts_runtime``'s prompt override chain.

Two kinds of config unit:

1. ``[bulk_reviewer]`` -- the shared platform+model+caching(+optional effort)
   default for every generalist-shaped leaf reviewer:
   ``run_system_reviewer`` (per system group, including gap-fill
   reviewers, which reuse the same code path), every named specialist, and
   the tests-and-docs reviewer. Each of these still resolves its OWN
   existing prompt file exactly as before (see ``BULK_ROLE_PROMPTS``) --
   only platform/model/caching/effort are configurable.
2. ``[roles.<name>]`` -- for the individual roles ``cross-cutting``,
   ``blocking-validator`` and ``feedback-verifier``: an independent
   platform+model+prompt_name+caching(+effort) config.

A ``[roles.<bulk role>]`` table (``system-generalist``, ``tests-and-docs``,
``specialist-<name>`` for each ``SpecialistName``) is also accepted and is a
SPARSE override of ``[bulk_reviewer]`` for that one role: any subset of
``platform``, ``model``, ``caching`` and ``effort``; every unspecified key is
inherited from ``[bulk_reviewer]``. ``prompt_name`` is rejected there (bulk
roles keep their built-in prompt). When a bulk role's table names a platform
other than the inherited one it must also name a ``model``. Validation runs on
the effective (inherited + overridden) values and names the role.

``effort`` (``low`` | ``medium`` | ``high``) is optional everywhere and absent
means today's behaviour exactly. It is honoured by ``claude-sdk``
(``ClaudeAgentOptions.effort``), ``openai-responses`` and ``openai-router``
(``reasoning={"effort": ...}`` on the Responses request) and rejected on
``gemini``, whose thinking control is model-specific. A ``[roles.<bulk role>]`` table
can opt out of an ``effort`` inherited from ``[bulk_reviewer]`` with ``effort = "none"``.

Override chain (mirrors ``argus.prompts_runtime`` exactly, including its
opt-out convention), lowest to highest priority:

1. Packaged ``argus/bench_default.toml`` -- the base. ``[bulk_reviewer]``
   defaults to ``platform="gemini"`` (``model="gemini-mini"``,
   ``caching="auto"``), while individual roles (``cross-cutting``,
   ``blocking-validator``, ``feedback-verifier``) default to ``claude-sdk``.
2. ``~/.config/argus/bench.toml`` (respecting ``XDG_CONFIG_HOME``) -- a
   user-global sparse overlay: only the keys it specifies are overridden;
   everything else falls through to the layer below.
3. ``./.argus/bench.toml`` -- a repo-local sparse overlay, same semantics.
4. ``ARGUS_BENCH_FILE`` env var -- an explicit override file, sparse-merged
   on top of everything below it, so it "wins outright" for any key it
   specifies. Raises if the path doesn't exist (the caller explicitly
   asked for it, so a typo should fail loudly, not silently fall through).
5. ``ARGUS_OPERATOR_BENCH_FILE`` env var -- an operator-supplied file with the
   same schema and validation, sparse-merged after every other file layer.
   Unlike layers 2-4 it is honoured even when ``ARGUS_NO_BENCH_OVERRIDES`` is
   set (then it is the only file layer applied). It is read from the process
   environment only, never from a settings object or the reviewed repository.
   A set-but-missing, unreadable or invalid file is a hard error naming the
   variable; there is no silent fallback.

``--specialist-platform`` / ``ARGUS_SPECIALIST_PLATFORM`` and
``--specialist-model`` / ``ARGUS_SPECIALIST_MODEL`` select the bulk reviewers'
group default from the CLI or environment. They are applied after every layer
above and write ``[bulk_reviewer]`` only, so they work with overrides disabled
(see ``_load_bench_cached``) and replace the group default that per-role tables
inherit from. An explicit ``[roles.<bulk role>]`` platform or model is a more
specific choice and still wins for that role; one INFO line lists the roles
where that happens. Net precedence for a bulk role, lowest to highest: packaged
default ``[bulk_reviewer]`` < user/repo overlays < ``ARGUS_BENCH_FILE`` <
``ARGUS_OPERATOR_BENCH_FILE`` (each sparse-merged, for ``[bulk_reviewer]`` and
``[roles.<role>]`` alike) <
CLI/env group flags (``[bulk_reviewer]`` only) < the role's own
``[roles.<role>]`` keys, where set. With ``ARGUS_NO_BENCH_OVERRIDES`` and no
operator file no per-role table exists, so the flags then apply to every bulk
role.

Setting ``ARGUS_NO_BENCH_OVERRIDES`` truthy skips layers 2-4 and forces
the packaged default only (plus the operator file, layer 5, if one is named)
-- for CI/official runs that must not pick up a developer's local override by
accident.

Validation happens once, at load time, not mid-review: unknown top-level
or per-table TOML keys, an unknown ``platform`` value, an unknown
``caching`` value, and a ``prompt_name`` that doesn't correspond to an
actual packaged file under ``argus/prompts/`` all raise a loud
``ValueError`` naming the offending key/file.

There is deliberately NO safety floor / minimum-tier guardrail here: the
bench is PR-reviewed for its defaults, and a caller who overrides it at
runtime is trusted to know what they're doing.

## Wiring status

All leaf-reviewer roles defined in this module are wired to their respective
runner functions in ``argus.runners`` via ``bench.resolve(role)`` and
``bench.runner_for(entry)(...)``:
- Bulk-reviewer roles (via ``[bulk_reviewer]``):
  - ``"system-generalist"``: ``run_system_reviewer`` (including gap-fill reviewers)
  - ``"tests-and-docs"``: ``run_tests_and_docs_reviewer``
  - ``"specialist-<name>"``: ``run_specialist_reviewer`` for each specialist
- Individual roles (via ``[roles.<name>]``):
  - ``"cross-cutting"``: ``run_cross_cutting_reviewer``
  - ``"blocking-validator"``: ``run_blocking_validator``
  - ``"feedback-verifier"``: ``run_feedback_verifier``

``resolve()`` logs a warning whenever a caller resolves a role outside
``_WIRED_ROLES``, ensuring any future or unmapped roles that are not wired
fail loudly rather than silently having no effect.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Final, Literal, get_args

from pydantic import TypeAdapter, ValidationError

from argus.llm import models as model_aliases
from argus.pipeline_models import ReasoningEffort, SpecialistName
from argus.prompts_runtime import known_packaged_prompts

logger = logging.getLogger(__name__)

_PACKAGE = "argus"
_DEFAULT_RESOURCE = "bench_default.toml"

Platform = Literal["claude-sdk", "gemini", "openai-responses", "openai-router"]

#: Platform whose ``model`` is an opaque, caller-chosen id (router model ids
#: are account-specific), so it bypasses the alias map and the model-family
#: compatibility check. Only its shape is validated (see ``validate_router_model_id``).
ROUTER_PLATFORM: Final = "openai-router"

_VALID_PLATFORMS: Final[frozenset[str]] = frozenset(get_args(Platform))
_VALID_CACHING: Final[frozenset[str]] = frozenset({"auto", "off", "on"})
_VALID_MODEL_ALIASES: Final[frozenset[str]] = frozenset(model_aliases.ALIAS_MAP) | frozenset(
    model_aliases.EXPERIMENTAL_MODELS
)

_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset({"bulk_reviewer", "roles"})
_BULK_KEYS: Final[frozenset[str]] = frozenset({"platform", "model", "caching", "effort"})
_ROLE_KEYS: Final[frozenset[str]] = frozenset(
    {"platform", "model", "prompt_name", "caching", "effort"}
)
# A ``[roles.<bulk role>]`` table is a sparse override of ``[bulk_reviewer]``: the
# prompt stays the role's built-in one, so ``prompt_name`` is not accepted.
_BULK_ROLE_TABLE_KEYS: Final[frozenset[str]] = frozenset({"platform", "model", "caching", "effort"})

#: Optional reasoning-effort levels, passed through where the platform supports them.
_VALID_EFFORT: Final[frozenset[str]] = frozenset(get_args(ReasoningEffort))
#: Platforms whose runner can honour ``effort`` (``claude-sdk`` via
#: ``ClaudeAgentOptions.effort``; the OpenAI Responses runner via
#: ``reasoning={"effort": ...}``). ``gemini`` cannot: its thinking control is
#: model-specific (``thinking_level`` vs ``thinking_budget``), so ``effort`` is rejected.
EFFORT_PLATFORMS: Final[frozenset[str]] = frozenset(
    {"claude-sdk", "openai-responses", ROUTER_PLATFORM}
)

# Conservative shape for an opaque router model id: starts with an
# alphanumeric (so it can never be mistaken for a CLI flag), then letters,
# digits and ``. _ : / @ + -``; no whitespace or control characters.
_ROUTER_MODEL_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}")


def validate_router_model_id(value: Any, where: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a plausibly shaped router model id."""
    if not isinstance(value, str) or _ROUTER_MODEL_ID_RE.fullmatch(value) is None:
        raise ValueError(
            f"{where}: router model id must be 1-128 characters, start with a letter or "
            f"digit, and contain only letters, digits and . _ : / @ + - (got {value!r})"
        )


_MODEL_FAMILY_TO_PLATFORM: Final[dict[str, Platform]] = {
    "claude": "claude-sdk",
    "gemini": "gemini",
    "gpt": "openai-responses",
}


def infer_platform_for_model(model: str) -> Platform | None:
    """Infer the execution platform from a model alias or model name.

    Returns the Platform matching the model family prefix ('claude-*' -> 'claude-sdk',
    'gemini-*' -> 'gemini', 'gpt-*' -> 'openai-responses'), or None if unknown.
    """
    family = model.lower().split("-", 1)[0]
    return _MODEL_FAMILY_TO_PLATFORM.get(family)


# Roles a runner function actually resolves via bench.resolve(). Every bulk
# role and every individual role is wired to its corresponding runner function.
_WIRED_ROLES: Final[frozenset[str]] = frozenset(
    {
        "system-generalist",
        "tests-and-docs",
        *(f"specialist-{name}" for name in get_args(SpecialistName)),
        "cross-cutting",
        "blocking-validator",
        "feedback-verifier",
    }
)

# The bulk-bucket role registry: role name -> the prompt file that role
# already resolves for itself (unchanged by the bench). Names mirror
# `runners._SPECIALIST_PROMPT_MAP` (derived from `SpecialistName` here to
# avoid a second hand-maintained copy drifting from it) plus the two
# non-specialist bulk-shaped reviewers. "system-generalist" also covers
# gap-fill reviewers, which dispatch through the exact same
# `run_system_reviewer` code path as the initial fan-out (see
# `graph._edge_fan_out_gap_fills`).
BULK_ROLE_PROMPTS: Final[dict[str, str]] = {
    "system-generalist": "pr-review-subagent",
    "tests-and-docs": "pr-review-tests-and-docs",
    **{f"specialist-{name}": f"pr-review-specialist-{name}" for name in get_args(SpecialistName)},
}


@dataclass(frozen=True)
class BenchEntry:
    """A single resolved role's platform+model+prompt+caching config."""

    role: str
    platform: Platform
    model: str
    prompt_name: str
    caching: str = "auto"
    effort: ReasoningEffort | None = None


RunnerFn = Callable[..., Awaitable[Any]]


# ---------------------------------------------------------------------------
# Loading + merging
# ---------------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto ``base``, overlay wins per-key.

    A nested dict value is merged recursively (sparse overlay: only the
    keys actually present in ``overlay`` are changed); any other value
    type replaces the base value outright.
    """
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_toml_bytes(data: bytes) -> dict[str, Any]:
    import tomllib

    return tomllib.loads(data.decode("utf-8"))


def _load_packaged_default() -> dict[str, Any]:
    resource = resources.files(_PACKAGE) / _DEFAULT_RESOURCE
    return _load_toml_bytes(resource.read_bytes())


def _load_toml_file(path: Path) -> dict[str, Any]:
    return _load_toml_bytes(path.read_bytes())


def _overlay_layers(settings_or_bench_file: Any = None) -> list[Path]:
    """Ordered overlay file paths, lowest to highest priority.

    Only existing files are included for the two standard locations
    (silently skipped when absent, like ``prompts_runtime.override_dirs``).
    ``ARGUS_BENCH_FILE`` is different: it names an explicit file the
    caller asked for, so a missing path raises instead of being skipped.
    """
    layers: list[Path] = []

    xdg_config_home = os.environ.get("XDG_CONFIG_HOME")
    config_home = Path(xdg_config_home) if xdg_config_home else Path.home() / ".config"
    user_global = config_home / "argus" / "bench.toml"
    if user_global.is_file():
        layers.append(user_global)

    repo_local = Path.cwd() / ".argus" / "bench.toml"
    if repo_local.is_file():
        layers.append(repo_local)

    bench_file: str | None = None
    if isinstance(settings_or_bench_file, (str, Path)):
        bench_file = str(settings_or_bench_file)
    elif settings_or_bench_file is not None and hasattr(settings_or_bench_file, "ARGUS_BENCH_FILE"):
        val = getattr(settings_or_bench_file, "ARGUS_BENCH_FILE", None)
        if isinstance(val, (str, Path)) and str(val):
            bench_file = str(val)

    if bench_file:
        bench_path = Path(bench_file)
        if not bench_path.is_file():
            raise ValueError(f"ARGUS_BENCH_FILE={bench_file!r} does not exist or is not a file")
        layers.append(bench_path)

    return layers


OPERATOR_BENCH_ENV: Final[str] = "ARGUS_OPERATOR_BENCH_FILE"


def operator_bench_file() -> str | None:
    """The operator overlay path, from the process environment only.

    Deliberately not a ``Settings`` field and never read from an injected settings
    object: those can be populated from a repo-local ``.env``. The dotenv loader
    (:func:`argus.dotenv_utils.load_dotenv_early`) also refuses to import this key
    into ``os.environ``, so a ``.env`` in the working directory (possibly the
    reviewed repository) cannot supply it. Unset means no operator layer; set but
    empty is a templating mistake and fails closed.
    """
    value = os.environ.get(OPERATOR_BENCH_ENV)
    if value is None:
        return None
    if not value.strip():
        raise ValueError(f"{OPERATOR_BENCH_ENV} is set but empty; unset it or name a bench file")
    return value


def _merge_overlay(merged: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Sparse-merge one parsed overlay file onto ``merged`` (shared by every file layer)."""
    roles = overlay.get("roles", {})
    if isinstance(roles, dict):
        for role in roles:
            _warn_if_not_wired(role)
    return _deep_merge(merged, _infer_platforms_for_overlay(overlay))


def _load_operator_overlay(path_str: str) -> dict[str, Any]:
    """Read the operator overlay; any failure is a hard error naming the variable."""
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"{OPERATOR_BENCH_ENV}={path_str!r} does not exist or is not a file")
    try:
        return _load_toml_file(path)
    except OSError as exc:
        raise ValueError(f"{OPERATOR_BENCH_ENV}={path_str!r} could not be read: {exc}") from exc
    except ValueError as exc:
        raise ValueError(
            f"{OPERATOR_BENCH_ENV}={path_str!r} is not a valid bench file: {exc}"
        ) from exc


def _infer_platforms_for_overlay(overlay: dict[str, Any]) -> dict[str, Any]:
    """Infer the compatible platform for any table that specifies `model` but omits `platform`.

    Prevents sparse model-only overrides (such as `model = "claude-mini"`) from inheriting
    an incompatible platform (like the default `platform = "gemini"`) from a lower layer.
    Applies to ``[bulk_reviewer]`` and individual ``[roles.<name>]`` tables, never to the
    bulk-role tables (``[roles.system-generalist]`` etc.), which inherit from ``[bulk_reviewer]``.
    """
    result = dict(overlay)
    if "bulk_reviewer" in result and isinstance(result["bulk_reviewer"], dict):
        bulk = dict(result["bulk_reviewer"])
        if "model" in bulk and isinstance(bulk["model"], str) and "platform" not in bulk:
            inferred = infer_platform_for_model(bulk["model"])
            if inferred is not None:
                bulk["platform"] = inferred
        result["bulk_reviewer"] = bulk
    if "roles" in result and isinstance(result["roles"], dict):
        roles = dict(result["roles"])
        for role_name, role_table in roles.items():
            # A bulk role's table is a sparse override of [bulk_reviewer]: a model-only table
            # must inherit the group platform (router model ids are opaque, so inferring
            # from a ``gpt-...`` id would silently move the role off the router). Never
            # infer for those; only full individual-role tables get inference.
            if isinstance(role_table, dict) and role_name not in BULK_ROLE_PROMPTS:
                r = dict(role_table)
                if "model" in r and isinstance(r["model"], str) and "platform" not in r:
                    inferred = infer_platform_for_model(r["model"])
                    if inferred is not None:
                        r["platform"] = inferred
                roles[role_name] = r
        result["roles"] = roles
    return result


_WARNED_ROLES: set[str] = set()
_WARNED_ROLES_LOCK: threading.Lock = threading.Lock()

_BOOL_ADAPTER: Final[TypeAdapter[bool]] = TypeAdapter(bool)


def _parse_bool(val: Any, var_name: str = "ARGUS_NO_BENCH_OVERRIDES") -> bool:
    """Parse a boolean value matching Pydantic's coercion rules.

    When val is None (i.e. env var unset), returns False default.
    Otherwise delegates directly to Pydantic's TypeAdapter(bool)
    and converts ValidationError to ValueError with a clear message.
    """
    if val is None:
        return False
    from unittest.mock import NonCallableMock

    if isinstance(val, NonCallableMock):
        return False
    try:
        return _BOOL_ADAPTER.validate_python(val)
    except ValidationError as exc:
        raise ValueError(
            f"Invalid boolean value for {var_name}: {val!r}. "
            f"Expected a valid boolean (e.g. true/false, yes/no, 1/0, on/off)."
        ) from exc


def _extract_bench_settings(settings: Any) -> tuple[bool, str | None, str | None]:
    """Extract (no_bench_overrides, bench_file, specialist_model) from a settings-like object.

    When settings is provided, its fields are authoritative and never fall back to
    ambient os.environ (preserving dependency injection). For unit test mocks
    (MagicMock), unconfigured attributes that were never set on the mock fall back to
    os.environ so ambient test fixtures can supply values.
    """
    from unittest.mock import NonCallableMock

    if isinstance(settings, NonCallableMock):
        if "ARGUS_NO_BENCH_OVERRIDES" in settings.__dict__:
            no_overrides = _parse_bool(
                settings.ARGUS_NO_BENCH_OVERRIDES, "ARGUS_NO_BENCH_OVERRIDES"
            )
        else:
            no_overrides = _parse_bool(
                os.environ.get("ARGUS_NO_BENCH_OVERRIDES"), "ARGUS_NO_BENCH_OVERRIDES"
            )

        if "ARGUS_BENCH_FILE" in settings.__dict__:
            bf = settings.ARGUS_BENCH_FILE
            bench_file = str(bf) if isinstance(bf, (str, Path)) and str(bf) else None
        else:
            bench_file = os.environ.get("ARGUS_BENCH_FILE") or None

        if "ARGUS_SPECIALIST_MODEL" in settings.__dict__:
            sm = settings.ARGUS_SPECIALIST_MODEL
            specialist_model = str(sm) if isinstance(sm, str) and sm else None
        else:
            specialist_model = os.environ.get("ARGUS_SPECIALIST_MODEL") or None

        return (no_overrides, bench_file, specialist_model)

    # Real Settings or dataclass: strictly authoritative, NEVER fall back to os.environ
    no_overrides = _parse_bool(
        getattr(settings, "ARGUS_NO_BENCH_OVERRIDES", False), "ARGUS_NO_BENCH_OVERRIDES"
    )
    bf = getattr(settings, "ARGUS_BENCH_FILE", None)
    bench_file = str(bf) if isinstance(bf, (str, Path)) and str(bf) else None
    sm = getattr(settings, "ARGUS_SPECIALIST_MODEL", None)
    specialist_model = str(sm) if isinstance(sm, str) and sm else None
    return (no_overrides, bench_file, specialist_model)


def _resolve_bench_settings(settings: Any = None) -> tuple[bool, str | None, str | None]:
    """Resolve bench-routing settings from an injected object or ambient environment."""
    if settings is not None:
        return _extract_bench_settings(settings)

    # Read os.environ directly from the ambient environment without
    # invoking get_settings() or any dotenv loaders, ensuring bench loading
    # never requires credentials, never mutates os.environ, and never loads
    # untrusted repo-local .env files into the process.
    no_overrides = _parse_bool(
        os.environ.get("ARGUS_NO_BENCH_OVERRIDES"), "ARGUS_NO_BENCH_OVERRIDES"
    )
    bench_file = os.environ.get("ARGUS_BENCH_FILE") or None
    specialist_model = os.environ.get("ARGUS_SPECIALIST_MODEL") or None
    return (no_overrides, bench_file, specialist_model)


def _resolve_specialist_platform(settings: Any = None) -> str | None:
    """Resolve ``ARGUS_SPECIALIST_PLATFORM`` from an injected object or the environment.

    Follows the same injection rules as :func:`_extract_bench_settings`: a real
    settings object is authoritative (never falls back to ``os.environ``), while
    an unconfigured mock falls back to the ambient environment.
    """
    from unittest.mock import NonCallableMock

    if settings is None or (
        isinstance(settings, NonCallableMock)
        and "ARGUS_SPECIALIST_PLATFORM" not in settings.__dict__
    ):
        return os.environ.get("ARGUS_SPECIALIST_PLATFORM") or None
    value = getattr(settings, "ARGUS_SPECIALIST_PLATFORM", None)
    return value if isinstance(value, str) and value else None


# Default alias per platform when --specialist-platform is given without a model.
_PLATFORM_DEFAULT_MODEL: Final[dict[str, str]] = {
    "claude-sdk": "claude-default",
    "gemini": "gemini-mini",
    "openai-responses": "gpt-mini",
}


@lru_cache(maxsize=16)
def _load_bench_cached(
    no_bench_overrides: bool,
    bench_file: str | None,
    specialist_model: str | None,
    specialist_platform: str | None = None,
    operator_bench_file: str | None = None,
) -> dict[str, Any]:
    merged = _load_packaged_default()

    if not no_bench_overrides:
        for layer_path in _overlay_layers(bench_file):
            merged = _merge_overlay(merged, _load_toml_file(layer_path))

    # The operator overlay is applied last among the file layers and regardless of
    # no_bench_overrides: it is how a hosted operator supplies per-role tables while
    # every other file location stays ignored. The path (not its mtime) is part of
    # the cache key, exactly like ``bench_file``: contents are read once per process.
    without_operator: dict[str, Any] | None = None
    if operator_bench_file:
        without_operator = copy.deepcopy(merged)
        merged = _merge_overlay(merged, _load_operator_overlay(operator_bench_file))

    # --specialist-model / ARGUS_SPECIALIST_MODEL is a CLI/env knob that
    # overrides the system reviewer and specialist reviewers. When set,
    # force bulk_reviewer to claude-sdk with claude-default so the override
    # controls the bulk reviewer roles as documented.
    #
    # --specialist-platform / ARGUS_SPECIALIST_PLATFORM additionally names the
    # platform for the bulk reviewers. Like --specialist-model it is applied
    # after (and so wins over) every override layer, so it keeps working when
    # ARGUS_NO_BENCH_OVERRIDES is set. With ``openai-router`` the model is an
    # opaque router model id, used for the bulk reviewers only: the writer and
    # every other role keep their direct-provider models (see argus.llm.models).
    # A malformed (non-table) [bulk_reviewer] is left alone here: validation below
    # raises the named error instead of a TypeError.
    bulk_is_table = isinstance(merged.get("bulk_reviewer"), dict)
    if specialist_platform:
        _validate_platform(specialist_platform, "ARGUS_SPECIALIST_PLATFORM")
        bulk = merged["bulk_reviewer"] if bulk_is_table else {}
        bulk["platform"] = specialist_platform
        if specialist_platform == ROUTER_PLATFORM:
            if not specialist_model:
                raise ValueError(
                    "ARGUS_SPECIALIST_PLATFORM=openai-router requires a router model id "
                    "(--specialist-model / ARGUS_SPECIALIST_MODEL)"
                )
            bulk["model"] = specialist_model
        elif specialist_platform == "claude-sdk":
            # Same as --specialist-model alone: the concrete id reaches the
            # Claude runner through argus.llm.models.CLAUDE_DEFAULT.
            bulk["model"] = "claude-default"
        else:
            bulk["model"] = specialist_model or _PLATFORM_DEFAULT_MODEL[specialist_platform]
    elif specialist_model and bulk_is_table:
        merged["bulk_reviewer"]["platform"] = "claude-sdk"
        merged["bulk_reviewer"]["model"] = "claude-default"

    try:
        _validate_raw_bench(
            merged,
            group_flags=(
                "--specialist-platform/--specialist-model rewrote [bulk_reviewer] to "
                f"{_group_default_label(merged['bulk_reviewer'])}"
                if specialist_platform or specialist_model
                else None
            ),
        )
    except ValueError as exc:
        # The overlay is sparse, so it cannot be validated alone. Name the variable when
        # the layers beneath it are valid without it (so the operator file is what broke).
        if without_operator is not None and _is_valid_raw(without_operator):
            raise ValueError(
                f"{OPERATOR_BENCH_ENV}={operator_bench_file!r} produces an invalid bench "
                f"configuration: {exc}"
            ) from exc
        raise
    if (specialist_platform or specialist_model) and bulk_is_table:
        _log_roles_differing_from_group_flags(merged)
    return merged


def _is_valid_raw(raw: dict[str, Any]) -> bool:
    try:
        _validate_raw_bench(raw)
    except ValueError:
        return False
    return True


def _group_default_label(bulk: Any) -> str:
    """``platform:model`` of ``[bulk_reviewer]`` for messages; safe on a malformed table."""
    if not isinstance(bulk, dict):
        return "<malformed [bulk_reviewer]>"
    return f"{bulk.get('platform', '?')}:{bulk.get('model', '?')}"


def _log_roles_differing_from_group_flags(merged: dict[str, Any]) -> None:
    """One INFO line naming bulk roles whose own table wins over the group flags.

    ``--specialist-model`` / ``--specialist-platform`` set ``[bulk_reviewer]`` only, so an
    explicit ``[roles.<bulk role>]`` platform/model keeps winning; make that visible.
    """
    bulk = merged["bulk_reviewer"]
    roles = merged.get("roles", {})
    differing: list[str] = []
    for role in BULK_ROLE_PROMPTS:
        table = roles.get(role)
        if not isinstance(table, dict):
            continue
        effective = _effective_bulk_table(bulk, table)
        if (effective["platform"], effective["model"]) != (bulk["platform"], bulk["model"]):
            differing.append(f"{role}={effective['platform']}:{effective['model']}")
    if differing:
        logger.info(
            "bench: --specialist-model/--specialist-platform set the group default to %s:%s; "
            "per-role [roles.<name>] tables still apply to: %s",
            bulk["platform"],
            bulk["model"],
            ", ".join(differing),
        )


def load_bench(settings: Any = None) -> dict[str, Any]:
    """Load, merge, and validate the effective bench config.

    Cached for the life of the process; call :func:`clear_cache` to force
    a reload (e.g. in tests, or after mutating ``os.environ``). The cache is keyed
    on the settings and on the operator file's path, not its contents: an in-place
    edit to a bench file (the operator file included) is not picked up within a
    process, while naming a different operator file is.
    """
    no_overrides, bench_file, specialist_model = _resolve_bench_settings(settings)
    return _load_bench_cached(
        no_overrides,
        bench_file,
        specialist_model,
        _resolve_specialist_platform(settings),
        operator_bench_file(),
    )


def clear_cache() -> None:
    """Clear the cached bench config, forcing the next call to reload."""
    with _WARNED_ROLES_LOCK:
        _load_bench_cached.cache_clear()
        _WARNED_ROLES.clear()


load_bench.cache_clear = _load_bench_cached.cache_clear  # type: ignore[attr-defined]
load_bench.cache_info = _load_bench_cached.cache_info  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_platform(value: Any, where: str) -> None:
    # isinstance check FIRST: `value not in <frozenset>` raises TypeError
    # (not the promised load-time ValueError) for an unhashable value like
    # a TOML array (`platform = ["a", "b"]`) or table.
    if not isinstance(value, str) or value not in _VALID_PLATFORMS:
        raise ValueError(
            f"{where}: platform must be one of {sorted(_VALID_PLATFORMS)}, got {value!r}"
        )


def _validate_caching(value: Any, where: str) -> None:
    if not isinstance(value, str) or value not in _VALID_CACHING:
        raise ValueError(f"{where}: caching must be one of {sorted(_VALID_CACHING)}, got {value!r}")


def _validate_effort(value: Any, platform: Any, where: str, *, bulk_role: bool = False) -> None:
    """``bulk_role``: the table is a ``[roles.<bulk role>]`` one, where ``"none"`` opts out."""
    if not isinstance(value, str) or value not in _VALID_EFFORT:
        allowed = sorted(_VALID_EFFORT) + ([EFFORT_OPT_OUT] if bulk_role else [])
        raise ValueError(f"{where}: effort must be one of {allowed}, got {value!r}")
    if platform not in EFFORT_PLATFORMS:
        hint = (
            f"; remove effort, or if it is inherited from [bulk_reviewer], set "
            f"effort = {EFFORT_OPT_OUT!r} in this role's table to opt out"
            if bulk_role
            else "; remove effort"
        )
        raise ValueError(
            f"{where}: effort is not supported on platform {platform!r} (supported platforms: "
            f"{sorted(EFFORT_PLATFORMS)}){hint}"
        )


def _validate_model(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: model must be a non-empty string, got {value!r}")
    if value not in _VALID_MODEL_ALIASES:
        raise ValueError(
            f"{where}: model {value!r} is not a known model alias; "
            f"must be one of {sorted(_VALID_MODEL_ALIASES)}"
        )


def _validate_prompt_name(name: Any, where: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{where}: prompt_name must be a non-empty string, got {name!r}")
    known = known_packaged_prompts()
    if name not in known:
        raise ValueError(
            f"{where}: prompt_name {name!r} does not correspond to a packaged prompt file "
            f"(argus/prompts/{name}.md not found)"
        )


def _validate_model_for_platform(platform: Any, model: Any, where: str) -> None:
    """Validate ``model`` for ``platform``: opaque-id shape for the router, alias otherwise."""
    if platform == ROUTER_PLATFORM:
        validate_router_model_id(model, where)
    else:
        _validate_model(model, where)


def _validate_model_platform_compatibility(platform: str, model: str, where: str) -> None:
    if platform == ROUTER_PLATFORM:
        return  # router model ids are opaque; any family prefix is legitimate
    expected_platform = infer_platform_for_model(model)
    if expected_platform is not None and platform != expected_platform:
        raise ValueError(
            f"{where}: model {model!r} is not compatible with platform {platform!r} "
            f"(expected platform={expected_platform!r}). "
            f"Set platform = {expected_platform!r} or select a model compatible with {platform!r}."
        )


#: ``effort`` value in a ``[roles.<bulk role>]`` table that opts the role out of an
#: ``effort`` inherited from ``[bulk_reviewer]`` (a sparse merge cannot clear a key).
EFFORT_OPT_OUT: Final = "none"


def _effective_bulk_table(
    bulk: dict[str, Any], role_table: dict[str, Any] | None
) -> dict[str, Any]:
    """``[bulk_reviewer]`` with a bulk role's own ``[roles.<role>]`` keys layered on top.

    ``effort = "none"`` in the role table drops the inherited effort.
    """
    effective = {**bulk, **(role_table or {})}
    if effective.get("effort") == EFFORT_OPT_OUT:
        effective.pop("effort")
    return effective


def _validate_bulk_role_table(
    name: str,
    role_table: dict[str, Any],
    bulk: dict[str, Any],
    *,
    group_flags: str | None = None,
) -> None:
    """Validate a ``[roles.<bulk role>]`` table and the entry it resolves to.

    Unspecified keys inherit from ``[bulk_reviewer]``, so the check runs on the
    effective (inherited + overridden) values, with messages naming the role.
    ``group_flags`` (set when ``--specialist-*`` rewrote ``[bulk_reviewer]``) is added to
    platform/model mismatch errors only, since those are the ones the rewrite can cause.
    """
    where = f"[roles.{name}]"

    def mismatch(exc: ValueError) -> ValueError:
        if group_flags is None:
            return exc
        return ValueError(
            f"{exc} (checked against the final group default: {group_flags}; "
            f"set platform and model together in {where})"
        )

    if "prompt_name" in role_table:
        raise ValueError(
            f"{where}: prompt_name is not configurable for a bulk reviewer role; "
            f"{name!r} keeps its built-in prompt ({BULK_ROLE_PROMPTS[name]!r}). "
            f"Only platform, model, caching and effort can be set"
        )
    unknown = set(role_table) - _BULK_ROLE_TABLE_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in {where}: {sorted(unknown)}. Allowed: {sorted(_BULK_ROLE_TABLE_KEYS)}"
        )
    if "platform" in role_table:
        _validate_platform(role_table["platform"], where)
        if role_table["platform"] != bulk["platform"] and "model" not in role_table:
            raise mismatch(
                ValueError(
                    f"{where}: platform {role_table['platform']!r} differs from the platform "
                    f"inherited from [bulk_reviewer] ({bulk['platform']!r}), so model is "
                    f"required: the inherited model {bulk['model']!r} does not belong to it"
                )
            )
    effective = _effective_bulk_table(bulk, role_table)
    try:
        _validate_model_for_platform(effective["platform"], effective["model"], where)
    except ValueError as exc:
        raise mismatch(exc) from exc
    _validate_caching(effective.get("caching", "auto"), where)
    try:
        _validate_model_platform_compatibility(effective["platform"], effective["model"], where)
    except ValueError as exc:
        raise mismatch(exc) from exc
    if "effort" in effective:
        _validate_effort(effective["effort"], effective["platform"], where, bulk_role=True)


def _validate_raw_bench(raw: dict[str, Any], *, group_flags: str | None = None) -> None:
    """Validate the fully-merged bench config, raising loudly on any problem.

    Bulk-role tables are checked against the final ``[bulk_reviewer]`` values (after any
    ``--specialist-*`` rewrite); ``group_flags`` describes that rewrite so a role table
    that no longer fits it fails with an error naming both the role and the flags.

    Runs once at load time (see ``load_bench``) so a misconfiguration
    (typo'd key, unknown platform, dangling prompt_name) is caught before
    any review runs, never mid-review.
    """
    unknown_top = set(raw) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ValueError(
            f"Unknown bench config key(s): {sorted(unknown_top)}. "
            f"Allowed top-level keys: {sorted(_TOP_LEVEL_KEYS)}"
        )

    if "bulk_reviewer" not in raw:
        raise ValueError("Bench config missing required [bulk_reviewer] table")
    bulk = raw["bulk_reviewer"]
    if not isinstance(bulk, dict):
        raise ValueError("[bulk_reviewer] must be a table")
    unknown_bulk = set(bulk) - _BULK_KEYS
    if unknown_bulk:
        raise ValueError(
            f"Unknown key(s) in [bulk_reviewer]: {sorted(unknown_bulk)}. "
            f"Allowed: {sorted(_BULK_KEYS)}"
        )
    for required in ("platform", "model"):
        if required not in bulk:
            raise ValueError(f"[bulk_reviewer] missing required key {required!r}")
    _validate_platform(bulk["platform"], "[bulk_reviewer]")
    _validate_model_for_platform(bulk["platform"], bulk["model"], "[bulk_reviewer]")
    _validate_caching(bulk.get("caching", "auto"), "[bulk_reviewer]")
    _validate_model_platform_compatibility(bulk["platform"], bulk["model"], "[bulk_reviewer]")
    if "effort" in bulk:
        _validate_effort(bulk["effort"], bulk["platform"], "[bulk_reviewer]")

    roles = raw.get("roles", {})
    if not isinstance(roles, dict):
        raise ValueError("[roles] must be a table of tables")
    for name, role_table in roles.items():
        where = f"[roles.{name}]"
        if not isinstance(role_table, dict):
            raise ValueError(f"{where} must be a table")
        if name in BULK_ROLE_PROMPTS:
            _validate_bulk_role_table(name, role_table, bulk, group_flags=group_flags)
            continue
        unknown_role_keys = set(role_table) - _ROLE_KEYS
        if unknown_role_keys:
            raise ValueError(
                f"Unknown key(s) in {where}: {sorted(unknown_role_keys)}. "
                f"Allowed: {sorted(_ROLE_KEYS)}"
            )
        for required in ("platform", "model", "prompt_name"):
            if required not in role_table:
                hint = (
                    f" ({name!r} is not a bulk reviewer role; the bulk roles that accept a sparse "
                    f"table are {sorted(BULK_ROLE_PROMPTS)})"
                    if name.startswith(("specialist-", "system-", "tests-"))
                    else ""
                )
                raise ValueError(f"{where} missing required key {required!r}{hint}")
        _validate_platform(role_table["platform"], where)
        _validate_model_for_platform(role_table["platform"], role_table["model"], where)
        _validate_caching(role_table.get("caching", "auto"), where)
        _validate_prompt_name(role_table["prompt_name"], where)
        _validate_model_platform_compatibility(role_table["platform"], role_table["model"], where)
        if "effort" in role_table:
            _validate_effort(role_table["effort"], role_table["platform"], where)

    # The bulk bucket's own known prompt names are hardcoded (not
    # TOML-supplied), but validate them too: a packaged/override prompt
    # file getting renamed or deleted should fail loudly here, not with a
    # confusing "prompt not found" error deep inside a reviewer session.
    for role, prompt_name in BULK_ROLE_PROMPTS.items():
        _validate_prompt_name(prompt_name, f"[bulk_reviewer] (role={role!r})")


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def _warn_if_not_wired(role: str) -> None:
    """Log a loud warning when configuring or resolving a role no runner consults yet.

    See this module's "Wiring status" docstring section and
    ``_WIRED_ROLES``: a caller CAN resolve (and override, via bench.toml)
    any role in ``BULK_ROLE_PROMPTS``/``[roles.*]``, but only the roles in
    ``_WIRED_ROLES`` are ever actually looked up by a runner function --
    overriding anything else silently has no effect on a real review run
    unless this warning is here to say otherwise.
    """
    with _WARNED_ROLES_LOCK:
        if role not in _WIRED_ROLES and role not in _WARNED_ROLES:
            _WARNED_ROLES.add(role)
            should_warn = True
        else:
            should_warn = False

    if should_warn:
        logger.warning(
            "bench: role %r is not yet wired to any runner function, "
            "so configuring it in bench.toml has NO effect on an actual "
            "review run. See argus.bench's module docstring ('Wiring status') "
            "and _WIRED_ROLES for the roles that are currently wired.",
            role,
        )


def resolve(role: str, settings: Any = None) -> BenchEntry:
    """Resolve ``role`` to its effective :class:`BenchEntry`.

    Bulk-bucket roles (see ``BULK_ROLE_PROMPTS``) route through
    ``[bulk_reviewer]`` plus that role's own known prompt name. Every
    other role routes through ``[roles.<role>]``. Raises ``ValueError``
    naming the role and the known roles if ``role`` matches neither.

    Resolving succeeds for every declared role regardless of wiring
    status, but logs a warning (see ``_warn_if_not_wired``) when ``role``
    is not in ``_WIRED_ROLES`` -- see this module's "Wiring status"
    docstring section for why most roles currently have no runner
    consulting them.
    """
    raw = load_bench(settings=settings)

    roles = raw.get("roles", {})
    if role in BULK_ROLE_PROMPTS:
        bulk = _effective_bulk_table(raw["bulk_reviewer"], roles.get(role))
        _warn_if_not_wired(role)
        return BenchEntry(
            role=role,
            platform=bulk["platform"],
            model=bulk["model"],
            prompt_name=BULK_ROLE_PROMPTS[role],
            caching=bulk.get("caching", "auto"),
            effort=bulk.get("effort"),
        )

    if role in roles:
        role_table = roles[role]
        _warn_if_not_wired(role)
        return BenchEntry(
            role=role,
            platform=role_table["platform"],
            model=role_table["model"],
            prompt_name=role_table["prompt_name"],
            caching=role_table.get("caching", "auto"),
            effort=role_table.get("effort"),
        )

    known = sorted(set(BULK_ROLE_PROMPTS) | set(roles))
    raise ValueError(f"Unknown bench role {role!r}. Known roles: {known}")


def resolved_roles(settings: Any = None) -> dict[str, BenchEntry]:
    """Every wired leaf role's effective :class:`BenchEntry`, keyed by role name.

    Used to report which platform/model/effort each role actually runs on.
    """
    return {role: resolve(role, settings=settings) for role in sorted(_WIRED_ROLES)}


# ---------------------------------------------------------------------------
# Platform runners
# ---------------------------------------------------------------------------


async def _claude_sdk_runner(
    *,
    entry: BenchEntry,
    system_prompt: str,
    user_message: str,
    anthropic_api_key: str | None = None,
    anthropic_auth_token: str | None = None,
    context7_key: str | None = None,
    context7_library_id: str | None = None,
    context7_base_url: str | None = None,
    timeout_s: int,
    cwd: str,
    label: str,
    is_system_reviewer_role: bool = False,
) -> Any:
    """Thin adapter for the ``claude-sdk`` platform.

    Reproduces today's exact existing call to
    ``argus.runners._run_session_isolated`` with no behavior change --
    the model alias in ``entry.model`` is resolved to a concrete model
    string via ``argus.llm.models.resolve`` first, exactly as the
    pre-bench call sites did by importing the resolved constant directly.

    ``context7_base_url`` and ``is_system_reviewer_role`` are forwarded
    straight through to ``_run_session_isolated`` unchanged -- see that
    function (and ``_run_claude_session``) for what each does; this
    adapter has no opinion on either, it just passes along whatever the
    shared ``RunnerFn`` call site supplies.

    Imports ``argus.runners`` and ``argus.llm.models`` lazily (function
    body, not module level) to avoid a circular import: ``argus.runners``
    imports this module to call ``resolve``/``runner_for``.
    """
    from argus.llm.models import resolve as resolve_model_alias
    from argus.runners import _run_session_isolated

    if entry.caching != "auto":
        logger.warning(
            "bench: caching=%r is set for role %r but claude-sdk runner does not "
            "use explicit caching; setting ignored",
            entry.caching,
            entry.role,
        )

    model = resolve_model_alias(entry.model)

    # Only passed when configured, so an unset effort leaves the call exactly as before.
    extra: dict[str, Any] = {"effort": entry.effort} if entry.effort else {}

    return await _run_session_isolated(
        **extra,
        model=model,
        system_prompt=system_prompt,
        user_message=user_message,
        anthropic_api_key=anthropic_api_key,
        anthropic_auth_token=anthropic_auth_token,
        context7_key=context7_key,
        context7_library_id=context7_library_id,
        context7_base_url=context7_base_url,
        timeout_s=timeout_s,
        cwd=cwd,
        label=label,
        is_system_reviewer_role=is_system_reviewer_role,
    )


async def _gemini_runner(
    *,
    entry: BenchEntry,
    system_prompt: str,
    user_message: str,
    anthropic_api_key: str | None = None,
    anthropic_auth_token: str | None = None,
    context7_key: str | None = None,
    context7_library_id: str | None = None,
    context7_base_url: str | None = None,
    timeout_s: int,
    cwd: str,
    label: str,
    is_system_reviewer_role: bool = False,
) -> Any:
    """Thin adapter for the ``gemini`` platform.

    Mirrors ``_claude_sdk_runner``'s adapter role exactly: this function's
    signature is the ``RunnerFn`` contract every call site in
    ``PLATFORM_RUNNERS`` dispatches through (see ``runner_for``/
    ``run_system_reviewer``'s call site, which passes exactly these
    kwargs and nothing else -- no ``settings`` object, no ``repo_root``).
    ``argus.gemini_runner.run_session_gemini`` -- the actual tool-calling
    session implementation -- has a different, purpose-built signature
    (``settings: Any`` instead of individual credential kwargs, ``repo_root``
    instead of ``cwd``), so this adapter translates between the two, the
    same way ``_claude_sdk_runner`` translates into
    ``argus.runners._run_session_isolated``'s own signature.

    The Anthropic/Context7/``is_system_reviewer_role`` kwargs above are
    accepted (the shared ``RunnerFn`` call site always passes them) but
    unused here -- this platform has no Context7 MCP integration in scope
    (see ``argus.gemini_runner``'s module docstring), needs no Anthropic
    credential, and has no analog of the Claude-SDK-specific 1M-context
    beta ``is_system_reviewer_role`` gates.

    Imports ``argus.config`` and ``argus.gemini_runner`` lazily (function
    body, not module level) for the same reason ``_claude_sdk_runner``
    imports lazily: avoids a needless import of the Gemini runner module
    for every caller of this module, even ones that never touch the
    ``gemini`` platform.
    """
    from argus.config import get_settings
    from argus.gemini_runner import run_session_gemini

    return await run_session_gemini(
        entry=entry,
        system_prompt=system_prompt,
        user_message=user_message,
        settings=get_settings(),
        label=label,
        repo_root=cwd,
        # Must win over run_session_gemini's own settings-based fallback --
        # the shared RunnerFn contract's caller (run_system_reviewer et al.)
        # already resolves this from the SAME settings object, so silently
        # discarding it and letting run_session_gemini re-derive its own
        # would only coincidentally agree, and diverges the moment a caller
        # passes a different settings object or an explicit override.
        timeout_s=timeout_s,
    )


async def _openai_runner(
    *,
    entry: BenchEntry,
    system_prompt: str,
    user_message: str,
    anthropic_api_key: str | None = None,
    anthropic_auth_token: str | None = None,
    context7_key: str | None = None,
    context7_library_id: str | None = None,
    context7_base_url: str | None = None,
    timeout_s: int,
    cwd: str,
    label: str,
    is_system_reviewer_role: bool = False,
) -> Any:
    """Thin adapter for the ``openai-responses`` platform.

    Mirrors ``_gemini_runner``'s adapter role exactly: translates from the
    shared ``RunnerFn`` signature into ``run_session_openai``'s signature.
    """
    from argus.config import get_settings
    from argus.openai_runner import run_session_openai

    return await run_session_openai(
        entry=entry,
        system_prompt=system_prompt,
        user_message=user_message,
        settings=get_settings(),
        label=label,
        repo_root=cwd,
        timeout_s=timeout_s,
    )


async def _unimplemented_runner(*, entry: BenchEntry, **_kwargs: Any) -> Any:
    """Stub for platforms wired into the enum but not yet implemented."""
    raise NotImplementedError(
        f"Bench platform {entry.platform!r} has no runner implementation yet "
        f"(role={entry.role!r}, model={entry.model!r})."
    )


PLATFORM_RUNNERS: Final[dict[str, RunnerFn]] = {
    "claude-sdk": _claude_sdk_runner,
    "gemini": _gemini_runner,
    "openai-responses": _openai_runner,
    # Same Responses runner; ``run_session_openai`` picks the router's own
    # credentials, base URL and opaque model id from ``entry.platform``.
    ROUTER_PLATFORM: _openai_runner,
}


def runner_for(entry: BenchEntry) -> RunnerFn:
    """Return the runner function registered for ``entry.platform``."""
    try:
        return PLATFORM_RUNNERS[entry.platform]
    except KeyError as e:
        raise ValueError(f"No runner registered for platform {entry.platform!r}") from e
