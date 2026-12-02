"""Central model alias registry.

Single source of truth for which concrete LLM each logical alias resolves to.
To upgrade a model family across the codebase (e.g. Claude Sonnet 4.6 ->
4.7, once formally approved), update the alias in ``ALIAS_MAP`` below, the
approved-model policy table (``pr-review-specialist-llm-patterns.md``), and
the corresponding pinning test in ``tests/test_llm_models.py`` together --
not ``ALIAS_MAP`` alone.
Note the history on ``gpt-frontier`` specifically: an earlier bump of this
same alias (GPT-5.4 -> GPT-5.5) was a real BLOCKING finding, because
gpt-5.5 was NOT on the approved model list (see
``pr-review-specialist-llm-patterns.md``) -- it was reverted back to
gpt-5.4, with a regression-guard test
(``test_gpt_frontier_pinned_to_approved_model`` in
``tests/test_llm_models.py``) added specifically to catch a repeat. The
alias has since been bumped again, this time to ``gpt-6.1-sol`` (TECH-7124) -- unlike
the gpt-5.5 attempt, the ``gpt-6.1-sol`` model genuinely IS on the approved
model list (the model is approved in
``pr-review-specialist-llm-patterns.md`` alongside this change), so this is
not a repeat of that mistake. Any future bump of this alias must likewise
confirm the target model is on the approved list -- and update the policy
table if it isn't yet -- before editing ``ALIAS_MAP`` and the
regression-guard test together.

``gpt-mini`` has likewise been bumped, from ``gpt-5.4-mini`` to
``gpt-5.6-luna`` -- the policy doc's Default column for OpenAI was updated
to ``gpt-5.6-luna`` in the same change, so the code default and the policy
doc stay in sync rather than drifting apart. ``gpt-5.6-luna`` is covered by
that same wholesale ``gpt-5.6`` family approval, so this is not a repeat of
the gpt-5.5 mistake either. ``test_gpt_mini_pinned_to_approved_model`` in
``tests/test_llm_models.py`` guards this pin the same way
``test_gpt_frontier_pinned_to_approved_model`` guards ``gpt-frontier``.

Call sites should import the resolved constants (``GPT_MINI``,
``CLAUDE_FRONTIER``, etc.) rather than hardcoding model strings.

Only aliases with a real call site are registered in ``ALIAS_MAP`` -- this is
a standalone, isolated package, not the larger monorepo it was extracted
from, so there's no value in carrying registry entries with no real caller.
``gemini-frontier``/``gemini-mini`` and ``gpt-frontier``/``gpt-mini`` ARE
real call sites (dispatched via ``argus.bench``'s ``"gemini"`` and
``"openai-responses"`` platforms, respectively, resolving ``entry.model``
through this same ``ALIAS_MAP``) and stay registered. Add an alias back
to ``ALIAS_MAP`` if a future call site actually needs it.

Per-token model pricing is sourced centrally from ``argus.llm.pricing``
(litellm-backed); ``estimate_cost_usd`` is re-exported here for call sites.

Tier semantics:
    *frontier* -- best reasoning available in the family; slow / expensive.
                  Under Claude 5.5, ``claude-frontier`` and ``claude-opus``
                  intentionally share ``claude-opus-5-5``.
    *opus*     -- historically the next tier down from frontier -- strong reasoning
                  at roughly half frontier's per-token cost (e.g. Opus 5 vs Fable 5).
                  Under Claude 5.5, ``claude-frontier`` and ``claude-opus``
                  intentionally share ``claude-opus-5-5``, so the prior cost
                  differentiation rationale no longer applies while preserving
                  the distinct alias keys for call sites (e.g. the cross-cutting
                  reviewer) and override compatibility.
    *default*  -- workhorse balance of cost and capability.
    *mini*     -- fast and cheap; suitable for high-volume, low-stakes calls.

Runtime overrides:
    ``ARGUS_SPECIALIST_MODEL`` (``--specialist-model``) overrides
    ``CLAUDE_DEFAULT`` -- the model used by the system reviewer, specialist
    reviewers, the writer, and the lite-review path -- unless
    ``ARGUS_SPECIALIST_PLATFORM`` names a non-Claude platform, in which case the
    model is for the bulk reviewers only and ``CLAUDE_DEFAULT`` is left alone.
    Like the model variables, ``ARGUS_SPECIALIST_PLATFORM`` is read from
    ``os.environ`` at import time (the CLI loads ``.env`` into the environment
    first); a platform that exists only on a ``Settings`` object is not seen here.

    ``ARGUS_FRONTIER_MODEL`` (``--frontier-model``) overrides both
    ``CLAUDE_FRONTIER`` (planner, coverage) and ``CLAUDE_OPUS``
    (cross-cutting) -- there is a single frontier-tier knob at the CLI.
    Under Claude 5.5, both aliases intentionally share the same default
    (``claude-opus-5-5``), and setting ``ARGUS_FRONTIER_MODEL`` overrides both
    onto the specified model.

    Both env vars must be set before this module is first imported --
    ``cli.py`` sets them from the CLI flags ahead of any deferred import of
    ``argus.graph``/``argus.runners``, the same ordering
    ``ARGUS_NO_PROMPT_OVERRIDES`` relies on.
"""

import logging
import os
from typing import Any, Final

from argus.llm.pricing import estimate_cost_usd

logger = logging.getLogger(__name__)

ALIAS_MAP: Final[dict[str, str]] = {
    # OpenAI -- gpt-5.4 / gpt-5.6 / gpt-6 families
    # gpt-frontier is bumped to gpt-6.1-sol (TECH-7124), and gpt-mini is bumped to
    # gpt-5.6-luna, as both are on the approved model list
    # (see pr-review-specialist-llm-patterns.md).
    # test_llm_models.py pins both of these exact values as a regression
    # guard.
    "gpt-frontier": "gpt-6.1-sol",
    "gpt-mini": "gpt-5.6-luna",
    # Anthropic
    "claude-frontier": "claude-opus-5-5",
    "claude-opus": "claude-opus-5-5",
    "claude-default": "claude-sonnet-5-5",
    "claude-mini": "claude-haiku-4-5",
    # Google -- gemini-3 family. Real call site: argus.gemini_runner
    # (Track 3), dispatched via argus.bench's "gemini" platform.
    # NOTE: gemini-3-pro-preview was deprecated by Google (404 as of 2026-06).
    # gemini-3.1-pro-preview is the current working successor.
    # TODO: upgrade to stable gemini-3.1-pro (non-preview) when GA;
    # re-eval by 2026-11-01.
    "gemini-frontier": "gemini-3.1-pro-preview",
    # gemini-3-flash-preview has been superseded by gemini-3.8-flash, the
    # stable (non-preview) release -- same reasoning as gemini-frontier's
    # move off a deprecated preview above: prefer the stable successor over
    # a preview model once one exists. test_llm_models.py pins this exact
    # value as a regression guard.
    "gemini-mini": "gemini-3.8-flash",
}

# Short-lived pins for evals / preview models. Anything in here is a known
# escape hatch from the alias system -- add a comment with the tracking
# issue/PR and expected removal date.
EXPERIMENTAL_MODELS: Final[dict[str, str]] = {}

_PROVIDER_BY_FAMILY: Final[dict[str, str]] = {
    "gpt": "openai",
    "claude": "anthropic",
    # init_chat_model expects "google_genai", not "google".
    "gemini": "google_genai",
}


def infer_provider(alias_or_model: str) -> str:
    """Return the LangChain provider name for an alias or concrete model id.

    Works for both registry aliases (``claude-default``, ``gpt-mini``)
    and concrete model strings (``claude-sonnet-4-6``, ``gpt-5.5-mini``) by
    matching on the family prefix before the first ``-``.

    Raises ``ValueError`` for unknown families so unsupported providers fail
    loudly rather than silently routing to a wrong client.

    Defined ahead of ``_env_override`` (and the module-level constants that
    call it) in this file specifically so ``_env_override`` can call it at
    import time -- moving it below those constants, as it once was, would
    make that call a ``NameError``.
    """
    family = alias_or_model.lower().split("-", 1)[0]
    try:
        return _PROVIDER_BY_FAMILY[family]
    except KeyError as e:
        raise ValueError(
            f"Unsupported model family '{family}' (got {alias_or_model!r}); "
            f"must be one of {sorted(_PROVIDER_BY_FAMILY)}",
        ) from e


def _env_override(env_var: str, default: str) -> str:
    """Return the env var's value if set and non-empty, else ``default``.

    Resolves the raw value through ``ALIAS_MAP`` first (``ALIAS_MAP.get(value,
    value)``), so passing a registry alias (e.g. ``claude-default``) behaves
    the same as passing the concrete model id it resolves to -- otherwise a
    caller who reaches for an alias key instead of a real model id gets that
    literal string sent straight to the provider as an unrecognized model.
    This is deliberately MORE permissive than ``resolve()``, not equivalent
    to it: ``resolve()`` raises ``KeyError`` on an unrecognized alias, so a
    typo fails loudly at the call site; ``ALIAS_MAP.get(value, value)``
    instead falls through and returns the raw string unchanged, deferring
    any failure to whatever the provider API does with an unrecognized
    model id. That's intentional here -- an override value is expected to
    often be a real (non-registry) model id, not always an alias.

    When the value falls through unchanged (not a recognized alias), this
    logs a warning -- not a raise -- if it also doesn't look like a valid
    provider-prefixed model id (``infer_provider`` can't map its family
    prefix to a known provider). A raise would reject legitimate model ids
    this registry simply doesn't know about yet (providers ship new models
    on their own schedule); a silent pass-through would leave a plain typo
    (e.g. ``cluade-default``) to surface only much later as an opaque
    provider-side "model not found" error. The warning is a middle ground:
    it doesn't block anything, but gives a caller a signal closer to the
    actual mistake.
    """
    value = os.environ.get(env_var)
    if not value:
        return default
    resolved = ALIAS_MAP.get(value, value)
    if resolved == value and value not in ALIAS_MAP:
        try:
            infer_provider(resolved)
        except ValueError:
            logger.warning(
                "%s=%r is not a recognized ALIAS_MAP key and does not look like a "
                "valid provider-prefixed model id (e.g. claude-*, gpt-*, gemini-*) "
                "-- this override may fail at the provider.",
                env_var,
                value,
            )
    return resolved


GPT_FRONTIER: Final[str] = ALIAS_MAP["gpt-frontier"]
GPT_MINI: Final[str] = ALIAS_MAP["gpt-mini"]
CLAUDE_FRONTIER: Final[str] = _env_override("ARGUS_FRONTIER_MODEL", ALIAS_MAP["claude-frontier"])
CLAUDE_OPUS: Final[str] = _env_override("ARGUS_FRONTIER_MODEL", ALIAS_MAP["claude-opus"])


def _specialist_model_applies_to_claude() -> bool:
    """False when ``ARGUS_SPECIALIST_PLATFORM`` sends ``ARGUS_SPECIALIST_MODEL`` elsewhere.

    With a non-Claude bulk-reviewer platform the model id is meant for the bulk
    reviewers only (and may be an opaque router id), so it must not repoint
    ``CLAUDE_DEFAULT``, which also serves the writer and the lite-review path.
    """
    platform = os.environ.get("ARGUS_SPECIALIST_PLATFORM")
    return not platform or platform == "claude-sdk"


CLAUDE_DEFAULT: Final[str] = (
    _env_override("ARGUS_SPECIALIST_MODEL", ALIAS_MAP["claude-default"])
    if _specialist_model_applies_to_claude()
    else ALIAS_MAP["claude-default"]
)
CLAUDE_MINI: Final[str] = ALIAS_MAP["claude-mini"]
GEMINI_FRONTIER: Final[str] = ALIAS_MAP["gemini-frontier"]
GEMINI_MINI: Final[str] = ALIAS_MAP["gemini-mini"]

__all__ = [
    "ALIAS_MAP",
    "CLAUDE_DEFAULT",
    "CLAUDE_FRONTIER",
    "CLAUDE_MINI",
    "CLAUDE_OPUS",
    "EXPERIMENTAL_MODELS",
    "GEMINI_FRONTIER",
    "GEMINI_MINI",
    "GPT_FRONTIER",
    "GPT_MINI",
    "build_chat_model",
    "estimate_cost_usd",
    "infer_provider",
    "resolve",
]


def resolve(alias: str) -> str:
    """Resolve a model alias to its concrete model name, honoring runtime overrides.

    Checks ``ALIAS_MAP`` (subject to the ``ARGUS_*_MODEL`` env-var overrides
    below) first, then falls back to ``EXPERIMENTAL_MODELS`` -- the
    short-lived, non-override-aware escape hatch for eval/preview model
    pins. ``argus.bench``'s config-validation accepts either registry as a
    valid ``model`` value (see ``_VALID_MODEL_ALIASES``), so this function
    must recognize both too, or an accepted bench config could still raise
    ``KeyError`` here the first time that role actually runs.

    Raises ``KeyError`` if the alias is not registered in either mapping,
    so typos fail loudly rather than silently routing to a wrong model.
    """
    if alias in EXPERIMENTAL_MODELS:
        return EXPERIMENTAL_MODELS[alias]
    if alias not in ALIAS_MAP:
        raise KeyError(alias)
    _override_constants: dict[str, str] = {
        "claude-default": CLAUDE_DEFAULT,
        "claude-frontier": CLAUDE_FRONTIER,
        "claude-opus": CLAUDE_OPUS,
        "claude-mini": CLAUDE_MINI,
    }
    return _override_constants.get(alias, ALIAS_MAP[alias])


def build_chat_model(alias: str) -> Any:
    """Build a LangChain chat model from a registry alias key.

    Combines ``resolve`` + ``infer_provider`` + ``init_chat_model`` into the
    single call sites typically need. Use this from agent hosts, structured-
    output pipelines, anywhere you'd otherwise re-derive the
    ``provider:model`` string by hand.

    Raises ``KeyError`` on unknown alias (delegated to ``resolve``);
    ``ValueError`` on unknown provider family (delegated to ``infer_provider``).
    """
    from langchain.chat_models import init_chat_model

    return init_chat_model(f"{infer_provider(alias)}:{resolve(alias)}")
