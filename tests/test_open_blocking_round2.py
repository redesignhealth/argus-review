"""An empty-diff round 2 over an open BLOCKING must not store an APPROVE (TECH-12247).

An empty commit leaves round 2 an empty ``prior..head`` diff. The verdict is typed from the writer's findings alone, so a writer
that approves, or a verifier that failed open, stores APPROVE beside a prior BLOCKING nobody fixed.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from argus.models import ReviewResponse, RiskLevel, Verdict
from tests.run_review_helpers import HEAD, _run, _scope_dict

PRIOR_SHA = "c" * 40
OPEN = {
    "severity": "BLOCKING",
    "category": "security",
    "file": "a.py",
    "line": 3,
    "description": "token logged",
}


def _prior(*findings: dict[str, Any]) -> dict[str, Any]:
    return {
        "review_id": "r1",
        "reviewed_sha": PRIOR_SHA,
        "findings": list(findings),
        "round_number": 2,
        "prior_verdict": "BLOCKING",
    }


def _graph_result(
    *, verification: dict[str, Any], prior: dict[str, Any], diff: str = ""
) -> dict[str, Any]:
    approve = ReviewResponse(
        verdict=Verdict.APPROVE, risk_level=RiskLevel.LOW, review_comment="Round 2: APPROVE"
    ).model_dump()
    return {
        "response": approve,
        "head_sha": HEAD,
        "findings": [],
        "scope": _scope_dict(),
        "diff": diff,
        "prior_review": prior,
        "verification": verification,
    }


@pytest.mark.parametrize(
    "name, verification, prior",
    [
        ("the verifier failed open (no verification at all)", {}, _prior(OPEN)),
        (
            "the verifier lists the BLOCKING UNRESOLVED",
            {"items": [{"prior_finding": OPEN, "status": "UNRESOLVED", "rationale": "same line"}]},
            _prior(OPEN),
        ),
        (
            "the verifier lists it REGRESSED",
            {"items": [{"prior_finding": OPEN, "status": "REGRESSED", "rationale": "back"}]},
            _prior(OPEN),
        ),
    ],
)
async def test_an_empty_round_2_diff_over_an_open_blocking_is_not_approved(
    name: str, verification: dict[str, Any], prior: dict[str, Any]
) -> None:
    with patch("argus.graph.get_settings"):
        resp, _, _ = await _run(_graph_result(verification=verification, prior=prior))
    assert resp.verdict != Verdict.APPROVE, name


async def test_a_round_2_whose_prior_blocking_was_dismissed_still_approves() -> None:
    dismissed = {
        "description": OPEN["description"],
        "dismissed_by": "owner",
        "reason": "false positive",
    }
    with patch("argus.graph.get_settings"):
        resp, _, _ = await _run(
            _graph_result(verification={}, prior={**_prior(), "dismissed_findings": [dismissed]})
        )
    assert resp.verdict == Verdict.APPROVE


async def test_a_round_2_that_fixed_the_blocking_still_approves() -> None:
    fixed = {
        "items": [
            {"prior_finding": OPEN, "status": "RESOLVED", "rationale": "removed the log line"}
        ]
    }
    with patch("argus.graph.get_settings"):
        resp, _, _ = await _run(
            _graph_result(verification=fixed, prior=_prior(OPEN), diff="diff --git a/a.py b/a.py\n")
        )
    assert resp.verdict == Verdict.APPROVE


async def test_the_held_round_names_each_open_blocking_as_a_finding() -> None:
    with patch("argus.graph.get_settings"):
        resp, _, _ = await _run(_graph_result(verification={}, prior=_prior(OPEN)))
    assert [(f.severity.value, f.file, f.line) for f in resp.findings] == [("BLOCKING", "a.py", 3)]
