"""Data contracts for the review service API.

These Pydantic models define the request/response schema for the review API.
They are the I/O contracts that both the GHA workflow (caller) and the
service implementation must agree on.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from argus.pipeline_models import ReasoningEffort

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Verdict(str, Enum):
    """Overall review verdict."""

    APPROVE = "APPROVE"
    BLOCKING = "BLOCKING"


class RiskLevel(str, Enum):
    """Risk classification for the PR."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Severity(str, Enum):
    """Finding severity — only two levels by design.

    BLOCKING = runtime failures and security vulnerabilities only.
    SUGGESTION = everything else.
    """

    BLOCKING = "BLOCKING"
    SUGGESTION = "SUGGESTION"


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class ReviewRequest(BaseModel):
    """POST /review request body.

    Provide pr_number, sha with base_ref, or both. With pr_number alone the review covers the
    PR's current head. With sha alone (and base_ref) it covers that commit with no PR context.
    With both, the PR number is kept for storage and PR context (description, comments, prior
    rounds) while the sha decides the diff: the merge base of the base branch (or base_ref, if
    given) to that commit, for example an earlier commit of the PR.
    """

    repo: str = Field(
        ...,
        pattern=r"^[\w.-]+/[\w.-]+$",
        description="Full repo identifier, e.g. 'owner/repo'",
    )
    pr_number: int = Field(
        0,
        description="Pull request number to review (0 if using sha mode; must be 0 for a supplied_diff "
        "review). With sha it names the PR a specific commit is reviewed in: used for storage "
        "and PR context only",
    )
    sha: Optional[str] = Field(
        None,
        description="Specific commit SHA to review (for v1/v2 comparison testing). With "
        "pr_number it must be a commit of that PR; the review is then a fresh first round of "
        "that commit (no prior round, no dismissals) and is not verified to belong to the PR here",
    )
    base_ref: Optional[str] = Field(
        None,
        description="Base SHA or ref for diff. Auto-resolved from PR merge-base when omitted.",
    )
    dismissals: list[str] = Field(
        default_factory=list,
        description="Local-only dismiss commands (from argus_review_local.py --dismiss). "
        "Not exposed via API or an external orchestrator — those paths always default to [].",
    )
    review_kind: Literal["pr", "supplied_diff"] = Field(
        "pr",
        description="'supplied_diff' reviews the document in supplied_diff instead of a PR diff "
        "(never writes to GitHub; /dismiss comments are ignored; pr_number must be 0 and dismissals "
        "empty). Implied by "
        "supplied_diff.",
    )
    supplied_diff: Optional[str] = Field(
        None,
        description="Contract document (upstream-sync-resolution-diff v1) to review as the diff. "
        "Its head must equal sha when sha is given.",
    )

    @model_validator(mode="after")
    def _check_supplied_diff(self) -> "ReviewRequest":
        if self.supplied_diff is not None:
            self.review_kind = "supplied_diff"
        if self.review_kind == "supplied_diff" and self.supplied_diff is None:
            raise ValueError("review_kind 'supplied_diff' requires supplied_diff")
        if self.review_kind == "supplied_diff" and self.pr_number:
            # Rounds are stored by (repo, pr_number); a supplied-diff round must never become
            # the "prior round" of an ordinary PR review.
            raise ValueError("a supplied_diff review must not carry a pr_number")
        if self.review_kind == "supplied_diff" and self.dismissals:
            raise ValueError("dismissals do not apply to a supplied_diff review")
        if self.pr_number and self.sha and self.dismissals:
            raise ValueError("dismissals do not apply to a review at a named commit")
        return self

    @property
    def at_named_commit(self) -> bool:
        """True for a pull request reviewed at a named commit (``pr_number`` with ``sha``)."""
        return bool(self.pr_number and self.sha)


# ---------------------------------------------------------------------------
# Response — Findings
# ---------------------------------------------------------------------------


class Finding(BaseModel):
    """A single review finding."""

    severity: Severity
    category: str = Field(
        ...,
        description=(
            "Review category: code-correctness, security, cross-layer, test-adequacy, "
            "cross-cutting, deterministic-precheck (a candidate-rule hit from a "
            "deterministic scanner such as semgrep/zizmor), coverage-gap (a reviewer "
            "session or scanner that timed out or crashed, synthesized by "
            "helpers.build_degraded_coverage_findings -- not a real code-quality finding), "
            "precheck-scanner-failure (the fail-closed scanner gate's own note, synthesized "
            "by helpers.apply_precheck_scanner_failure_gate -- not a real code-quality "
            "finding), "
            "argus-self-config (a modification to Argus's own reviewer bench configuration)"
        ),
    )
    file: Optional[str] = Field(None, description="File path, if applicable")
    line: Optional[int] = Field(None, description="Line number, if applicable")
    description: str = Field(..., description="Human-readable description of the finding")
    suggestion: Optional[str] = Field(
        None,
        description="Suggested fix or improvement",
    )


# ---------------------------------------------------------------------------
# Response — Coverage map
# ---------------------------------------------------------------------------


class SystemCoverage(BaseModel):
    """Coverage status for a reviewed system group."""

    system: str = Field(description="System group name, e.g. 'Review service orchestrator'")
    files_explored: list[str] = Field(default_factory=list, description="Files the subagent read")
    checks_performed: list[str] = Field(
        default_factory=list,
        description="What conventions/patterns were checked",
    )


# ---------------------------------------------------------------------------
# Response — Token usage and cost tracking
# ---------------------------------------------------------------------------


class TokenUsage(BaseModel):
    """Aggregated token usage across orchestrator + all subagents."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float = Field(0.0, description="Estimated total cost in USD")


# ---------------------------------------------------------------------------
# Response — Top level
# ---------------------------------------------------------------------------


class PriorFeedbackItem(BaseModel):
    """Status of a prior-round finding after verification."""

    severity: str = Field(description="Original severity: BLOCKING or SUGGESTION")
    description: str = Field(description="Original finding description")
    file: Optional[str] = None
    status: str = Field(description="RESOLVED, UNRESOLVED, or REGRESSED")
    rationale: str = Field(default="", description="Why this status was assigned")


class DroppedFinding(BaseModel):
    """A BLOCKING finding that was rejected by the post-writer validator."""

    finding: Finding
    rejection_rationale: str = Field(
        description="Evidence-based explanation of why this finding was rejected"
    )


class ScopeBehavior(BaseModel):
    """One independently mergeable behavior within a PR."""

    title: str = Field(description="Unique behavior title within the receipt")
    files: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(
        default_factory=list, description="Titles of behaviors this one depends on"
    )


class ScopeReceipt(BaseModel):
    """Pipeline-generated proof that the full PR was scope-checked at a pinned head."""

    base_sha: str
    head_sha: str
    behaviors: list[ScopeBehavior] = Field(default_factory=list)
    rationale: str = ""
    override_reason: Optional[str] = Field(
        None, description="Human override reason when the gate was explicitly overridden"
    )


HaltCode = Literal[
    "scope_split",
    "scope_unverified",
    "dispatch_budget_exceeded",
    "gap_fill_cap_exceeded",
    "degraded_coverage",
]


class ReviewHalt(BaseModel):
    """Pipeline-generated stop: the review ended before a normal verdict (always BLOCKING)."""

    code: HaltCode
    detail: str
    head_sha: str
    split_suggestions: list[ScopeBehavior] = Field(default_factory=list)
    dispatch_count: Optional[int] = None
    dispatch_budget: Optional[int] = None


class ReviewerModel(BaseModel):
    """The configured platform/model/effort for a leaf reviewer role."""

    platform: str = Field(description="Bench platform, e.g. 'claude-sdk' or 'openai-router'")
    model: str = Field(
        description="Concrete model id (alias resolved); an opaque id as-is for 'openai-router'"
    )
    effort: Optional[ReasoningEffort] = Field(
        None, description="Configured reasoning effort ('low'|'medium'|'high'), None if unset"
    )


class ReviewResponse(BaseModel):
    """POST /review response body."""

    verdict: Verdict
    risk_level: RiskLevel
    findings: list[Finding] = Field(default_factory=list)
    dropped_findings: list[DroppedFinding] = Field(
        default_factory=list,
        description="BLOCKING findings rejected by the validator (audit trail, not shown in comment)",
    )
    prior_feedback: list[PriorFeedbackItem] = Field(
        default_factory=list,
        description="Verification status of prior-round findings (empty for round 1)",
    )
    coverage_map: list[SystemCoverage] = Field(default_factory=list)
    notes_for_next_round: Optional[str] = Field(
        None,
        description="Structured notes for the next review round (coverage map + findings with status)",
    )
    review_comment: str = Field(
        ...,
        description="Formatted markdown comment ready to post on the PR",
    )
    review_round: int = Field(
        default=1,
        description="Which review round this is (1 = first review, 2+ = incremental)",
    )
    prior_review_id: Optional[str] = Field(
        None,
        description="UUID of the prior review this round builds on (None for round 1)",
    )
    usage: TokenUsage = Field(default_factory=TokenUsage)
    lite_mode: bool = Field(
        default=False,
        description="True if this review was performed in lite mode (single-pass check)",
    )
    preflight_reason: str = Field(
        default="",
        description="Preflight routing reason — stored in result_json for lite round history",
    )
    stage_costs: dict[str, float] = Field(
        default_factory=dict,
        description="Per-stage USD cost for this round (planner, writer, reviewer:<label>, ...)",
    )
    stage_seconds: dict[str, float] = Field(
        default_factory=dict,
        description="Per-stage wall-clock seconds for this round, keyed like stage_costs",
    )
    scope: Optional[ScopeReceipt] = Field(
        None, description="Scope receipt set by the pipeline; never LLM-generated"
    )
    halt: Optional[ReviewHalt] = Field(
        None,
        description="Set when the pipeline halted before a normal verdict; never LLM-generated",
    )
    review_kind: Literal["pr", "supplied_diff"] = Field(
        "pr", description="'supplied_diff' when the diff was supplied by the caller, else 'pr'"
    )
    named_commit: Optional[str] = Field(
        None,
        description="The commit reviewed when a pull request was reviewed at a named commit "
        "(pr_number with sha), else None. Such a round is stored with this marker and is never "
        "read back as the pull request's prior round",
    )
    diff_digest: Optional[str] = Field(
        None,
        description="'sha256:<hex>' of the exact UTF-8 bytes of the supplied diff document "
        "(None for ordinary PR reviews)",
    )
    reviewer_models: dict[str, ReviewerModel] = Field(
        default_factory=dict,
        description="Configured platform/model/effort per leaf reviewer role (bench role name "
        "-> setting), resolved from the bench config when the review finished; empty for lite "
        "reviews, halts raised before dispatch and when the bench cannot be resolved",
    )
