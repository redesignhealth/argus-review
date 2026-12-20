# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The bench-config guard no longer forces BLOCKING on a pure rename (`git mv` with no content change) or a new empty file such as `__init__.py`. GitHub sends no patch for these, so every PR that moved files unchanged was blocked with a finding no code change could fix. A file now counts as verified only when GitHub reports `status` `renamed` or `added` and zero additions, deletions and changes. A pure rename is exempt only when the renamed file, read from the PR head, holds no bench-routing line (a routing line moved into an effective path such as `.env` stays flagged; no worktree or an unreadable file fails closed). Every other missing patch (binary, oversized, counts not reported) still fails closed, and a rename into a bench-config path is still flagged. The file lists from `get_compare_files` and `get_pr_files` now carry `additions`, `deletions` and `changes`.

## [1.2.1] - 2026-12-11

### Added

- `argus review --pr N --sha X` (optionally with `--base-ref B`) reviews a pull request at a named commit. `--pr` and `--sha` together were refused before. The PR number is kept for storage and PR context (description, comments), while the commit decides the diff: the merge base of the PR's base branch (or `--base-ref`, which overrides it) to that commit. The commit is not verified to belong to the PR here; the caller is expected to have checked. With `--pr` or `--sha` alone nothing changes.
  - It is always a fresh first round: no prior round is read (so a later commit's round cannot scope it or trigger history-rewrite handling), no `/dismiss` comments are read, and `--dismiss` is refused. A halted or failed lookup of history never applies.
  - Its stored round carries `named_commit` (the commit) in the result JSON, and the built-in SQLite and Postgres history reads (latest round, round count, recent rounds, lite history) skip any round that has it, so it is never read back as the PR's prior round or counted as one of its rounds. A custom storage backend or service must do the same in its latest-round read.
  - `--post` and `--commit-status` are refused with `--pr` and `--sha`: a comment or status would present a review of a named commit as the PR's review.
  - A head resolved elsewhere (for example by a calling service) that differs from the named commit is an error, not a replacement.
  - If the compare file list is truncated at 300 files, it is not replaced by the PR's current file list (which is not that commit's), so the list stays unconfirmed and the review fails closed.
  - `ReviewResponse` gains `named_commit` (None for every other review); the golden schema is updated.

### Fixed

- Claude Code sessions no longer fail with `400 The requested features are not available for HIPAA-configured organizations: context_management` on a HIPAA-configured Anthropic org. Every session Argus starts now passes `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`, which removes Claude Code's experimental beta headers while keeping `claude-code`, `interleaved-thinking`, `effort`, and any explicit `--betas` value, so the system reviewer's `context-1m` beta still works.

## [1.2.0] - 2026-12-03

### Added

- `ARGUS_OPERATOR_BENCH_FILE`: an operator-supplied bench overlay (same schema and validation as the other overlays, including `[roles.<role>]` tables) that is applied after every other file layer and, unlike them, is still honoured when `ARGUS_NO_BENCH_OVERRIDES` is set, where it is the only file layer. `ARGUS_BENCH_FILE` is still skipped by that switch. It is read from the process environment only; a set-but-missing, unreadable or invalid file is a hard error naming the variable. Group flags still apply after it and a role's own table still wins for that role. Added diff lines that mention the variable are force-blocked like `ARGUS_BENCH_FILE`. A `.env` file can never supply the variable (the dotenv loader skips it with a warning), and a set-but-empty value is an error. If the operator file is inside the reviewed repository, editing it in a PR is force-blocked. With the variable unset nothing changes. See `docs/BENCH.md`.

## [1.1.0] - 2026-12-03

### Added

- Per-role models for the bulk reviewers. Each bulk-shaped role (`system-generalist`, `tests-and-docs` and every `specialist-<name>`) can now have its own optional `[roles.<role>]` bench table with any subset of `platform`, `model`, `caching` and `effort`; unspecified keys are inherited from `[bulk_reviewer]`, so existing bench files behave exactly as before. `prompt_name` is rejected there (bulk roles keep their built-in prompt), a role that names a platform other than the inherited one must name a model, and platform/model compatibility, router model id shape and `effort` support are validated per role, with errors that name the role. Platform inference from the model id (a model-only override picks the platform that model belongs to) applies to `[bulk_reviewer]` and to the other role tables, but not to the bulk-role tables: a bulk-role table that sets only `model` inherits its platform from `[bulk_reviewer]`, so set `platform` and `model` together to change provider for a role. `effort = "none"` (accepted only in bulk-role tables) opts a role out of an inherited `effort`. The result JSON also gains a `reviewer_models` map of the configured platform, model and effort per role. `--specialist-model` / `--specialist-platform` still set the `[bulk_reviewer]` group default after every file layer, and a role's own table is the more specific choice and wins for that role; one INFO line names the roles where that happens. With `ARGUS_NO_BENCH_OVERRIDES` set no per-role table exists, so the flags apply to every bulk role as before. See `docs/BENCH.md`.
- Optional `effort` (`low` | `medium` | `high`) for `[bulk_reviewer]` and every role table: sent as `ClaudeAgentOptions.effort` on `claude-sdk` and as `reasoning={"effort": ...}` on `openai-responses` and `openai-router`, and rejected with a clear error on `gemini`, whose thinking control is model-specific. Unset (the default) sends nothing extra.
- The review result JSON (and the stored `result_json`) gains `reviewer_models`, a map from bench role name to the `platform`, `model` and `effort` that role is configured to run on. It is empty for lite reviews, reviews halted before any reviewer is dispatched, and when the bench cannot be resolved. It is pipeline-populated and kept out of the structured-output schema the writer and lite-review extraction send to the provider, which is unchanged. `subagent_model` is unchanged in shape and stays the `[bulk_reviewer]` group default.

## [1.0.0] - 2026-12-02

The changed entry on the precheck scanner gate's note and the first fixed entry (on rounds forced to `BLOCKING`) first shipped in 0.5.1, which was tagged without a changelog heading.

### Added

- `openai-router` bench platform: run the bulk reviewers (system generalists, named specialists, tests-and-docs) on an OpenAI-compatible model router that speaks the Responses API, by reusing the existing OpenAI Responses runner (tool loop, turn budget, timeout and structured findings are unchanged). It has its own settings, `ARGUS_ROUTER_API_KEY` and `ARGUS_ROUTER_BASE_URL`, and never falls back to `OPENAI_API_KEY` / `OPENAI_BASE_URL`, which keep serving structured-output extraction and the `openai-responses` platform. Both router settings are checked at start-up, next to the Gemini credential check, and a missing or invalid one exits before any review work; the base URL must be `https://` (`http://` only for localhost, 127.0.0.1 and ::1). The router model id is an opaque, caller-chosen string: it skips the alias map and the model-family check, and only its shape is validated (1-128 characters, starting with a letter or digit, then letters, digits and `. _ : / @ + -`). Router sessions are stateless: each turn sends `store=false` and the whole conversation, replaying earlier output items (reasoning items without encrypted content are left out), with no `previous_response_id`, because routers do not replay a prior response server-side. Cost is the sum of the router's own `usage.cost` (0.0, with one warning per session, when a response carries no usable cost), never looked up in a price table, and the models that actually served the calls are logged once per session. `ARGUS_ROUTER_API_KEY` is sent as a Bearer token to whatever `ARGUS_ROUTER_BASE_URL` names, so point it only at a trusted host.
- `--specialist-platform` / `ARGUS_SPECIALIST_PLATFORM` selects the bulk reviewers' platform (`claude-sdk`, `gemini`, `openai-responses` or `openai-router`) from the command line or environment, together with `--specialist-model`. It is applied after every bench override layer, so it works under `ARGUS_NO_BENCH_OVERRIDES`, where a bench file cannot be used. With a non-Claude platform the model is used by the bulk reviewers only: the writer, planner, cross-cutting reviewer, validators and the lite-review path keep their direct-provider models. With the flag absent nothing changes: `--specialist-model` alone still forces `claude-sdk`, and neither flag still uses the packaged default.

### Changed

- The fail-closed precheck scanner gate's own note now carries its own `precheck-scanner-failure` category in the result JSON instead of reusing `deterministic-precheck`, which stays the category of a real verified-rule hit. The CLI summary block's `Findings:` counts exclude that gate note, so a round it forced to `BLOCKING` with no confirmed finding now prints `0 blocking` (before, `1 blocking`), which matches the count stored for the round.

### Fixed

- The stored `subagent_model` of a review round now names the model the bulk reviewers actually ran on. It was always the Claude default, even when the bulk reviewers ran on Gemini. Claude, Gemini and OpenAI aliases are stored as their concrete model id; a router model is stored as `openai-router:<model id>`. Lite reviews still record the Claude default, and a review whose bench cannot be resolved records no model rather than a guess. The storage schema and the result JSON are unchanged.
- A round that a fail-closed gate forced to `BLOCKING` while it had confirmed no finding now halts with `degraded_coverage` instead of being stored as a reviewed `BLOCKING` round. Only a gate that actually fired counts: a crashed or timed-out reviewer session, or a precheck scanner that failed with `ARGUS_PRECHECK_BLOCK_ON_SCANNER_FAILURE` set. The round is stored with a null verdict and zero finding and suggestion counts, and its comment now opens with the same `Halted` header and carries the same `halt: degraded_coverage` preflight reason as every other halt. A round that did confirm a finding keeps its real `BLOCKING` verdict. A bench-configuration change, or a scanner that is only missing while the flag is unset, stays outside this halt: the bench gate keeps a real `BLOCKING` with its finding counted, and a missing scanner keeps the verdict the review reached.

## [0.5.0] - 2026-11-24

### Added

- Supplied-diff review kind (TECH-9826). `argus review --diff-file PATH` (or `ReviewRequest.supplied_diff`, with `review_kind="supplied_diff"` implied; `pr_number` must be 0 so the round can never become an ordinary PR's prior round) reviews a caller-supplied `upstream-sync-resolution-diff v1` document as the diff: Argus fetches no compare diff, validates the `format`/`base`/`head` header (and that `head` equals `--sha` when given), halts with `scope_unverified` and a clear reason when the document exceeds 150,000 characters or 5,000 changed lines, and skips the 300-file and one-behaviour checks. It never posts a PR comment or commit status (`--post`/`--commit-status` are rejected with `--diff-file`), ignores `/dismiss` comments (`--pr` and `--dismiss`, and `pr_number`/`dismissals` on the request, are rejected), and tells every reviewer it is seeing a resolution diff only (`mechanical` lines are not reviewed). The result JSON and the storage models (`CodeReviewRound`, `CodeReviewRoundIn`, `CodeReviewRoundRow`) now carry `review_kind` (`pr` by default) and `diff_digest` (`sha256:<hex>` of the document's exact UTF-8 bytes, `None` for ordinary PRs). The built-in Postgres/SQLite tables are unchanged; a storage backend that wants the columns persists them from these fields. The HTTP storage client omits both fields for ordinary PRs. Ordinary PR reviews are unchanged.

## [0.4.3] - 2026-11-18

### Fixed

- Round 2+ reviews no longer halt with `dispatch_budget_exceeded` after a catch-up merge from the base branch. The round's diff (`prior_sha...head`) held every change the merge brought in, so the planner fanned out over code the PR did not write (for example 65 files for an 8-file PR). The diff now keeps only the files the PR itself changes, and stays whole when the PR file list cannot be confirmed. A file that both the PR and the base branch changed still shows the base branch's lines.
- A prior review whose commit no longer exists in the repo no longer fails the round with a GitHub 404 (reported by the service as `worker_error`). Storage keys prior rounds by repo and PR number, so a recreated repo or a rewritten history can return such a round. Argus now logs a warning and reviews the whole PR as round 1.

## [0.4.2] - 2026-10-29

### Changed

- A Gemini `400 INVALID_ARGUMENT` no longer ends the reviewer session on the first occurrence. Argus now logs a key-free, text-free summary of the failing request (message count, approximate size, part kinds and sizes for the last four turns, and anomalies such as empty parts or function calls with no matching result) plus any error `details` the API returned, then retries the same request once after a short pause (`ARGUS_GEMINI_RETRY_INVALID_ARGUMENT_MIN_S` / `_MAX_S`, default 2-5 s). The log records whether the retry recovered, which separates a transient fault from a malformed request. Other 4xx errors still fail immediately.

## [0.4.1] - 2026-10-28

### Fixed

- Rounds that carry dismissals no longer abort with `temperature: Extra inputs are not permitted` (HTTP 400). The `dismiss_match` call (the small Claude Haiku call that maps `--dismiss` text to prior findings) no longer sends `temperature`: with the current `langchain-anthropic`, structured output rejects it, and a failure there aborts the whole review. First-round reviews were unaffected.

## [0.4.0] - 2026-10-28

### Changed

- Gemini `caching = "auto"` (the packaged default for the bulk reviewers) no longer creates an explicit context cache; only `"on"` does. Explicit caching held just the system prompt and tools (about 1-3k tokens) and Gemini then reported only that slice as cached on every turn, while the growing conversation (the bulk of each request) was billed uncached. With no explicit cache, Gemini's automatic prefix caching applies to the whole repeated prefix. In paired live runs of the same PR the reported cached share of prompt tokens went from about 7% to about 90% (total prompt tokens about equal, verdicts and finding counts equivalent), and Argus's own cost estimate for the review fell from $12.66 to $3.20. That estimate is computed from the reported `cached_content_token_count`, not from a billing export, and Google does not document how automatic cache hits interact with `cached_content`, so treat the savings as unconfirmed. Because the default behavior of `auto` changes, this ships as a minor release (0.4.0). `caching = "on"` keeps the previous explicit-cache behavior.

## [0.3.4] - 2026-10-23

### Fixed

- Gemini requests now retry HTTP 500/502/503/504 in place at every turn (up to three attempts with exponential jitter), retaining the conversation and without replaying tools. The outer session timeout still bounds the total work. The quota-aware whole-session turn-0 retry remains for 429s and transport errors, but a 5xx the SDK has already retried (three attempts) is not restarted, so a persistent 5xx costs at most three requests per turn; 429s are excluded from the SDK's status-only retry policy so daily-quota errors still fail fast.
- Failed Gemini sessions preserve cost and tool accounting from completed turns, and include the failed turn index in their short failure detail.
- Reviewer failure details now reach degraded-coverage reports instead of disappearing after the runner. Only canonical provider codes/statuses, standard HTTP reason phrases (such as `502 Bad Gateway`) and httpx transport error names are rendered; raw provider messages are never included. The cause precedes the reviewer-area name so it remains visible to consumers that truncate descriptions to 200 characters. Existing failure-reason values and database constraints are unchanged.
- The model-registry check in the cross-cutting and lite prompts now applies to the repository under review instead of naming one specific package's constants. A package that has no registry of its own is no longer told it must use someone else's, and a legitimately overridden model value is not flagged. The em-dash character rule, which was one project's prose convention rather than a general review criterion, is removed from the shared prompt.

## [0.3.3] - 2026-10-22

### Changed

- Gemini reviewer sessions now retry ONCE on a transient failure (HTTP 429/500/502/503/504, `RESOURCE_EXHAUSTED`/`UNAVAILABLE`/`DEADLINE_EXCEEDED`/`INTERNAL`, or an httpx timeout/connect/read/remote-protocol error) that happens before the model returned any response. The cooldown depends on the error: 45-60 s jitter for 429/`RESOURCE_EXHAUSTED` (per-minute quota windows), 5-10 s for 5xx and network errors; a server `Retry-After`/`retryDelay` >= 5 s is honored; never more than 60 s. A daily-quota 429 (`PerDay` quota or a retry delay over 120 s) and auth, permission, bad-request and not-found errors are never retried. Overridable via `ARGUS_GEMINI_RETRY_RATE_LIMIT_{MIN,MAX}_S`, `ARGUS_GEMINI_RETRY_COOLDOWN_{MIN,MAX}_S` and `ARGUS_GEMINI_RETRY_MAX_WAIT_S`.
- A failed Gemini session now logs a WARNING with the exception type, HTTP code/status and a scrubbed, 300-character-truncated message, and `SessionResult.failure_detail` carries a short label such as `429 RESOURCE_EXHAUSTED`. `failure_reason` stays `worker_crashed`; degraded-coverage note text is unchanged. The existing ERROR log for a failed `generate_content` call is also scrubbed of key-shaped strings.

## [0.3.2] - 2026-10-21

### Added

- CLI `--expect-head-sha <sha>`: the review fails before any LLM spend unless the resolved head commit equals this 40-character lowercase SHA, so a service that reviews a specific commit never silently reviews a newer one if the PR head moves (TECH-7789). Also available as `run_review(..., expect_head_sha=...)`.
- `ARGUS_NO_DOTENV` (truthy): stop all `.env` loading. It disables both `load_dotenv_early` and the `Settings` `env_file`, so a `.env` in the working directory cannot configure the process. For service workers that review untrusted checkouts, alongside the prompt-override and bench-override switches. Enforced on `Settings` itself, so every `Settings()` construction honors it.

## [0.3.1] - 2026-10-19

### Fixed

- The cross-cutting reviewer no longer fails every round with `API Error: 400` (TECH-7686). Argus bundled Claude Code 2.1.139 (through `claude-agent-sdk` 0.1.81), and Anthropic's API rejects `claude-opus-5-5` from Claude Code older than 2.1.280 ("version 2.1.280 or newer is required", `claude_code_version_too_old`). That reviewer is the only one that runs opus through the SDK, so it returned no tokens and no findings. `claude-agent-sdk` is now pinned to 0.2.168, which bundles Claude Code 2.1.301. A new test asserts the bundled CLI is at least 2.1.280.

### Changed

- `claude-agent-sdk` 0.1.81 to 0.2.168. This adds `jsonschema>=4.20.0` as a transitive dependency and raises the `mcp` floor to 1.23.0; semgrep's exact `mcp==1.23.3` pin in the `prechecks` extra still satisfies it, with little headroom (see the comment in `pyproject.toml`).
- A test that exercised the SDK's private hook-conversion helper now calls `claude_agent_sdk.types._hooks_to_internal_format`, where that logic moved. It is a private API and should be rechecked on each SDK bump.

## [0.3.0] - 2026-10-13

### Added

- Scope gate: before the early verifier and preflight (including incremental and lite rounds), a new `pr-review-scope` prompt splits the full pinned PR (`merge-base..head`) into independently mergeable behaviors. More than one behavior halts with `scope_split`. An unverifiable manifest (overlapping, unknown, or unassigned files, cyclic dependencies, a 300-file listing, an oversized or indeterminate input, or any gate error) halts with `scope_unverified`.
- Workload halts: a plan that needs more reviewers than `ARGUS_REVIEWER_DISPATCH_BUDGET` (default 16, range 3-50) halts with `dispatch_budget_exceeded` before any reviewer starts. More than 50 gap-fill reviewers halts with `gap_fill_cap_exceeded`.
- `ReviewResponse.scope` (pipeline-generated receipt: `base_sha`, `head_sha`, `behaviors`, `rationale`, `override_reason`) and `ReviewResponse.halt` (`code`, `detail`, `head_sha`, `split_suggestions`, `dispatch_count`, `dispatch_budget`). Both are excluded from LLM-generated output. A halt is always `BLOCKING` with `HIGH` risk and has no findings.
- CLI `--review-override-sha` and `--review-override-reason`: a human exception for `scope_split` and for a plan over the budget (up to the hard ceiling of 50). The SHA must equal the resolved head. It never overrides `scope_unverified` or `gap_fill_cap_exceeded`.

### Changed

- The fan-out ceiling of 50 reviewers no longer truncates the plan or the gap-fill list; exceeding it halts the review.
- A halted round is stored with `verdict = NULL` and `current_stage = completed`, so it never becomes the prior round: the last reviewed SHA and round count do not advance. The HTTP storage client now skips `verdict = null` rounds like the SQL backends. No schema migration.
- `--commit-status` posts every outcome to the reviewed head (`halt.head_sha` or `scope.head_sha`) instead of re-reading the live head. The scope gate and bench guard share one merge base pinned in `fetch_diff`; an unpinnable base, an empty manifest for a non-empty diff, an empty-file behavior, or untrimmed titles halt `scope_unverified`.
- `ReviewResponse` JSON schema gains `scope` and `halt` (golden snapshot updated). The stderr summary block is unchanged.

## [0.2.11] - 2026-10-12

### Fixed

- The bench-config-change guard (TECH-6282) no longer fails closed on a file whose
  patch GitHub's compare API omits (diff too large) when the repo has explicitly
  declared that file generated/non-diffable via `.gitattributes`
  (`linguist-generated=true` / `-diff`) — the same signal other AI review tools
  (e.g. Cubic) already honor to skip generated files. Previously, any oversized
  file anywhere in a PR's diff (e.g. a large Drizzle-generated migration snapshot,
  unrelated to Argus's own bench config) forced every review round to BLOCKING
  with no way out, since the guard treated "missing patch" as suspicious
  regardless of whether the file was remotely bench-related. The real
  bench-config-path check (`_is_bench_config_path`) is unaffected: a genuine
  bench config file can't hide behind a `.gitattributes` declaration. (TECH-7402)

## [0.2.10] - 2026-10-03

### Fixed

- Fixed structured output generation on Claude 5.5 (`claude-opus-5-5`, `claude-sonnet-5-5`) across the planner, preflight, and coverage stages (TECH-7156, #33):
  - Migrated `plan_review`, `run_preflight_check`, and `check_coverage` to Anthropic native JSON-schema output (`output_config.format` with `type="json_schema"`) instead of unsupported forced tool choice (`tool_choice`).
  - Preserved planner raw streaming, strict validation, repair fallback via OpenAI, truncation detection with transient retry (`PlannerTransientError`), and stage usage accounting.
  - Added targeted regression coverage for streamed native structured output chunk shapes and non-streaming native JSON-schema stage bindings (`tests/test_plan_review.py`, `tests/test_structured_output_methods.py`).
  - Updated architecture documentation (`docs/ARCHITECTURE.md`) to reflect native structured output for the planner.
  - End-to-end evidence: verified via a full Argus branch review through the Redesign Health Anthropic proxy with model overrides unset (the RH proxy itself was unchanged).

## [0.2.9] - 2026-10-02

### Changed

- Upgraded frontier and default model aliases in `argus.llm.models` (TECH-7124, #31):
  - `claude-frontier` and `claude-opus` upgraded to `claude-opus-5-5` (previously `claude-fable-5` and `claude-opus-5`).
  - `claude-default` upgraded to `claude-sonnet-5-5` (previously `claude-sonnet-4-6`).
  - `gpt-frontier` upgraded to `gpt-6.1-sol` (previously `gpt-5.6-sol`).
- Updated model pricing rates in `argus.llm.models` for `claude-sonnet-5-5`, `claude-opus-5-5`, and `gpt-6.1-sol` (TECH-7124, #31).
- Re-verified the Anthropic 1M context beta (`context-1m-2025-08-07`) against `claude-sonnet-5-5` via the Redesign Health Anthropic proxy (TECH-7124, #31).
- Updated approved model policies in `pr-review-specialist-llm-patterns.md`, runner warning logs, bench defaults, and CLI help text for the new model aliases (TECH-7124, #31).

## [0.2.8] - 2026-10-02

### Changed

- Raised the Claude-path turn budget from 30 to 50 and the default reviewer session
  timeout from 900 to 1500 seconds globally across all runner platforms through
  `ARGUS_SESSION_TIMEOUT` (TECH-7093), preserving headroom for longer sessions.
- Added Claude's budget disclosure and supported `PostToolUse`/`PostToolUseFailure`
  hook-based convergence warnings (derived from budget constants; 37 and 47 tool calls
  by default), using truthful top-level tool-call counts, including failed calls.
- Decoupled the Claude and OpenAI turn-budget constants; OpenAI remains at 30 turns.

## [0.2.7] - 2026-09-26

### Fixed

- Reworded a misleading log message in `argus/graph.py`'s `_node_lite_review`
  (TECH-6878, #29). The log previously stated "Lite round history skipped on HTTP
  storage path", which was misinterpreted as indicating that review persistence
  was skipped altogether and caused an operator/agent to file a false bug
  report. The message now clarifies that only the comment markdown section for
  prior lite history is omitted (because `select_recent_lite_rounds` is not
  implemented in the HTTP storage shim), while the round's own finalize write is
  not skipped and is attempted normally.
- Added test coverage for lite-round persistence round-tripping through both the
  SQLite and HTTP storage backends (previously untested for HTTP), verifying that
  `reviewer_version="v3-lite"` is preserved on write and read (TECH-6878, #29).
  Also marked `test_insert_agent_runs_batch[http]` as an explicit xfail for the
  documented HTTP shim analytics gap rather than letting it pass vacuously.

## [0.2.6] - 2026-09-19

### Fixed

- Bounded `openai` dependency to `>=1.66.0,<2` in `pyproject.toml` (TECH-6590) to
  prevent unconstrained fresh installs from resolving to a future breaking major
  release. The floor was also tightened from `>=1.50.0` to `>=1.66.0` where the
  OpenAI Responses API (`client.responses.create()`) used by this codebase was
  introduced. (Note: this is a general hygiene fix; it does not address the root
  cause of the TECH-6590-reported crash, which was a separate shared-venv version-skew
  issue tracked in TECH-6592.)

## [0.2.5] - 2026-09-18

### Added

- `failure_reason="turn_budget_exhausted"` (schema 018) on the Gemini and OpenAI
  runner paths (#24): a reviewer session that runs out of turns without ever
  calling `finish_review` is now flagged as a failure instead of returning
  silently as a clean, zero-findings review. Across a six-PR replay, 17 of 52
  reviewer sessions exhausted their budget this way, costing ~$18.69 (38% of
  total spend) for no usable output — none of it previously visible.
- A finish-now nudge injected 3 turns before the turn-budget ceiling on the
  Gemini and OpenAI loops, plus a one-line budget disclosure added to their
  system prompts (#24), so a session that's about to exhaust is told to
  converge instead of continuing to explore.
- A 75% mid-budget checkpoint nudge on the same two loops (TECH-6560),
  independent of and in addition to the existing end-of-budget nudge above: a
  softer "you're roughly 75% through your turn budget, start converging if
  you have enough" check-in, fired early enough not to discourage legitimate
  exploration on large diffs, with a full turn gap left before the emergency
  nudge (turn 75 vs. turn 97 on Gemini's 100-turn budget; turn 22 vs. turn 27
  on OpenAI's 30-turn budget). Not applied to the Claude Agent SDK path,
  which has no documented mid-stream prompt-injection hook.
- Per-stage cost and duration ledger (#24), priced through the existing
  litellm pricing table and surfaced on `ReviewResponse.stage_costs` /
  `stage_seconds`. Previously only reviewer-agent cost was tracked; the
  planner, preflight, coverage check, and writer stages each reported $0.00,
  together ~6% of real spend (the planner alone 4.9%).
- Missing/uninstalled deterministic precheck scanners are now surfaced as
  degraded coverage (#24), distinct from a scanner that ran and found
  nothing. Four of six configured scanner binaries were absent in every
  measured production run, so a review could previously report clean having
  never actually scanned for secrets or destructive migrations.

### Changed

- Raised the Gemini reviewer's turn budget from 45 to 100 (TECH-6558),
  `argus/gemini_runner.py`'s `_MAX_TURNS_GEMINI`. Gemini sessions were still
  exhausting the 45-turn budget introduced in 0.2.4 even with the new
  finish-now nudge above; raising the ceiling is a cheap mitigation to try
  independent of the nudge, not a replacement for it — watch exhaustion
  rates on real rounds to confirm it helps before assuming it does.
- A failed reviewer's coverage-gap finding is now promoted to BLOCKING when
  nothing else in the round already blocks (#24), so a round can no longer
  APPROVE on coverage it knows is degraded (a failed reviewer contributes
  zero findings, which otherwise looks identical to a clean review).
- The planner is now instructed to cap system-group size (#24): turn-budget
  exhaustion clustered on the largest planner groups in the replayed sample.

### Fixed

- A table rebuild in the SQLite storage backend that widens
  `agent_runs.failure_reason` copied rows with `SELECT *`, pairing columns
  positionally; a database that gained the column via `ALTER TABLE` has it
  last, while the DDL declares it mid-table, silently shifting a datetime
  into `failure_reason` and tripping its CHECK constraint on startup (#24).
  Copies by explicit column name now, with a regression test.
- semgrep was scheduled in the precheck engine without an availability
  check, so an absent binary never reached the new `missing_scanners`
  reporting above — the exact gap that feature exists to close, for every
  other scanner (#24).
- `run_lite_review`'s extraction cost went unrecorded once the new per-stage
  ledger became the only cost source, underreporting every lite review (#24).
- Per-stage durations were measured from handler construction rather than
  the call itself, unpriced models were silently costed as $0, and a
  reviewer failure skipped its risk-level bump when a precheck failure had
  already forced BLOCKING (#24).

## [0.2.4] - 2026-09-17

### Changed

- Decoupled the Gemini reviewer's turn budget from the shared
  `argus.runners._MAX_TURNS` constant (TECH-6453). `argus/gemini_runner.py`
  now has its own `_MAX_TURNS_GEMINI = 45` (30 \* 1.5), independent of the
  Claude Agent SDK and OpenAI runner paths, which remain at `_MAX_TURNS = 30`
  unchanged. Gemini-backed bulk reviewer sessions were exhausting the
  previously-shared 30-turn budget before calling `finish_review`,
  truncating exploration; raising only Gemini's budget avoids widening the
  cost/blast-radius ceiling on the more expensive Claude-Opus-tier
  cross-cutting/blocking-validator/feedback-verifier roles, which showed no
  evidence of needing more turns.

## [0.2.3] - 2026-09-14

### Added

- Reviewer bench configuration change guard (TECH-6282): PRs touching bench
  configuration files (`.argus/bench.toml`, `argus/bench_default.toml`) or adding
  lines modifying bench routing environment variables (`ARGUS_BENCH_FILE`,
  `ARGUS_NO_BENCH_OVERRIDES`) are deterministically force-BLOCKED with a finding
  in category `argus-self-config` requiring explicit human sign-off. The guard
  evaluates against the full-PR diff scope across multi-round reviews to prevent
  bypasses on subsequent commits.

### Changed

- Defaulted `[bulk_reviewer]` in `argus/bench_default.toml` to `platform = "gemini"`,
  `model = "gemini-mini"`, and `caching = "auto"` (TECH-6281). System-generalist,
  specialist, and tests-and-docs reviewers now route to Gemini (`gemini-3.8-flash`)
  out of the box for cost optimization across PR review fan-outs, while individual
  roles (`cross-cutting`, `blocking-validator`, `feedback-verifier`) remain on
  `claude-sdk`.
- Moved `google-genai` from the optional `[gemini]` extra into core `dependencies`
  in `pyproject.toml`, ensuring the default Gemini bulk reviewer works out of
  the box without requiring an extra install.
- In `argus/bench.py`, sparse model-only bench overrides (e.g. `model = "claude-mini"`)
  now automatically infer their compatible platform (`claude-sdk`, `gemini`, or
  `openai-responses`) so model overrides do not inherit an incompatible platform
  from lower bench layers. Explicit platform/model mismatches fail validation early
  with clear migration guidance.
- Made `--specialist-model` / `ARGUS_SPECIALIST_MODEL` apply as a highest-priority
  override forcing `[bulk_reviewer]` to `claude-sdk` with `claude-default` so
  the CLI flag continues to control system and specialist reviewers as documented.
- Made CLI preflight credential validation conditional on effective bench requirements:
  `GOOGLE_API_KEY` is now required when the resolved bench config includes `gemini`.

### Fixed

- Fixed `bench.load_bench()`/`_check_settings()` requiring full credential validation (`GITHUB_TOKEN_RO`, `OPENAI_API_KEY`) just to resolve bench/platform routing config, which broke settings dependency-injection in tests and CI (regression from TECH-6281).
- Regenerated `tests/golden/review_response.schema.json` to match the
  `argus-self-config` category description added in TECH-6282 — the
  golden-snapshot test was left failing after that PR merged.

## [0.2.2] - 2026-09-11

### Added

- `docs/BENCH.md`, documenting the reviewer bench's config-driven platform,
  model, and caching selection for leaf-reviewer roles, including the override
  chain, valid values, platform credentials, and a worked Gemini configuration.
  README and `docs/BUILDING_A_REVIEW_LOOP.md` now point to the new guide.

### Fixed

- Updated the `gemini-mini` alias from the superseded `gemini-3-flash-preview`
  model to the stable `gemini-3.8-flash` release. The approved-model policy
  table's Google default now matches, and a regression test pins the alias to
  the approved value.

## [0.2.1] - 2026-09-10

### Added

- `GOOGLE_BASE_URL` proxy support for the Gemini runner (`argus/gemini_runner.py`),
  mirroring `OPENAI_BASE_URL`: closes a gap where the Gemini platform could only
  be used with a raw, unproxied `GOOGLE_API_KEY` talking directly to
  `generativelanguage.googleapis.com`, unlike the OpenAI (`OPENAI_BASE_URL`) and
  Claude (`ANTHROPIC_BASE_URL`) paths that the `argus-review-loop` skill relies
  on to route through a short-lived, PR-scoped credential proxy instead of a
  standing API key.

## [0.2.0] - 2026-09-10

### Added

- Config-driven reviewer bench system (`argus/bench.py` and `argus/bench_default.toml`):
  allows configuring the execution platform (`claude-sdk`, `gemini`, `openai`)
  and model per reviewer role via TOML, with a sparse-overlay hierarchy
  (packaged default -> user-global `~/.config/argus/bench.toml` -> repo-local
  `.argus/bench.toml` -> `ARGUS_BENCH_FILE`), plus `--bench-file` and
  `--no-bench-overrides`/`ARGUS_NO_BENCH_OVERRIDES` controls.
- Real Gemini leaf-reviewer platform (`argus/gemini_runner.py`) backed by the
  `google-genai` SDK with explicit context caching (`argus/gemini_cache.py`)
  for cost and latency optimization; available via the optional `[gemini]` extra.
- Real OpenAI Responses-API leaf-reviewer platform (`argus/openai_runner.py`):
  native multi-turn tool execution loop using the OpenAI Responses API, with
  support for `OPENAI_BASE_URL` and credential proxying.
- Shared reviewer tools (`argus/review_tools.py`) providing decoupled, sandboxed
  tool execution (read_file, edit_file, grep, bash, webfetch) for non-Claude-SDK
  runners.
- Loud timeout and crash surfacing (TECH-6146): reviewer subprocess crashes and
  timeouts that were previously swallowed into silent 0-finding results now record
  `failure_reason`, surface as structured coverage-gap findings in review comments,
  and trigger a guard preventing all-failed reviewer rounds from issuing a clean
  verdict on zero actual coverage.
- Approved OpenAI model family updates: `gpt-frontier` default updated to
  `gpt-5.6-sol` and `gpt-mini` to `gpt-5.6-luna`.

### Changed

- All leaf-reviewer roles are now wired through the bench system:
  `system-generalist`, `specialist-infra-security`, `specialist-api-patterns`,
  `specialist-testing-observability`, and `cross-cutting-synthesizer` now resolve
  their platform and model dynamically via `bench.resolve()`.
- Default reviewer session timeout increased from 10 minutes (600s) to 15 minutes
  (900s) across all three runner platforms (`DEFAULT_ARGUS_SESSION_TIMEOUT_S`).

### Fixed

- Preserved partial turn usage, tool call counts, and cost metrics when an OpenAI
  or Gemini reviewer session crashes or times out mid-execution.
- Degraded-response detection for OpenAI Responses API (incomplete token budget,
  refusals, or error statuses now properly fail closed with a worker-crashed reason).
- Resolved false-positive double-reporting of precheck scanner failures in
  coverage-gap finding lists.

## [0.1.5] - 2026-08-07

### Added

- `--specialist-model`/`ARGUS_SPECIALIST_MODEL` and `--frontier-model`/`ARGUS_FRONTIER_MODEL`
  CLI flags/env vars to override the reviewer models per run.
  `--specialist-model` overrides the system reviewer, specialist reviewers,
  writer, and lite-review path; `--frontier-model` overrides both the
  planner/coverage tier and the cross-cutting reviewer together. Pass an
  empty string to clear an already-set override for one run.

- LangSmith span enrichment across the reviewer subprocess boundary
  (TECH-4734 phase 2): when `LANGSMITH_API_KEY` is set, the ambient
  LangGraph run tree is captured in the parent process and forwarded to
  each spawned reviewer subprocess via `langsmith_extra`, so subagent
  sessions nest under the graph-level trace instead of starting orphaned
  root traces.
- A per-session local context-usage ledger: sizes/counts (never
  prompt/response content) for every message a reviewer subprocess sends,
  written unconditionally to `/tmp/argus-context-ledger-<pid>.jsonl`
  regardless of whether LangSmith tracing is enabled. Auto-removed on
  subprocess exit, or by the parent process if the subprocess is killed
  after a timeout or crash. Override the path with the new
  `ARGUS_CONTEXT_LEDGER_PATH` env var (persists the file instead of
  auto-removing it).

### Changed

- The default `claude-default` model pin (`CLAUDE_DEFAULT`) moved from
  `claude-sonnet-5` to `claude-sonnet-4-6`.

## [0.1.4] - 2026-08-06

### Added

- Deterministic, non-LLM precheck gate running before the review pipeline
  spends any LLM tokens: a routing signal from the target repo's own CI
  status (always on, no extra dependency), and custom semgrep rules
  against the worktree that can fast-fail a PR (once verified) or attach
  non-blocking writer context (while candidate) -- this half is gated
  behind the new `prechecks` extra
  (`pip install "argus-code-review[prechecks]"`) and is a complete no-op
  without it installed. See `docs/PRECHECKS.md`.
- `gitleaks` and `actionlint` CI jobs for this repo's own source.
- Seven additional stock rule sources for the precheck gate, feeding the
  same candidate/verified pipeline as custom `ARGUS_RULES_DIR` rules and
  independent of whether one is configured: semgrep registry packs
  (`ARGUS_STOCK_SEMGREP_PACKS`, e.g. `p/secrets`); `zizmor` and
  `actionlint` for GitHub Actions (security, and syntax/shellcheck,
  respectively); Trivy for secrets; squawk for Postgres migration safety;
  Checkov for Terraform IAM/privilege-escalation; and a bundled
  `eslint-plugin-security` for JS/TS. See `docs/PRECHECKS.md`'s "Stock
  rule sources" section for exact versions, install instructions (several
  are standalone binaries or npm packages `pip` cannot install), and
  scope/overlap decisions (e.g. why Trivy's own misconfiguration scanner
  is deliberately unused in favor of Checkov).
- `run_precheck` now accepts a `changed_files` list to scope findings to
  what the PR actually touched, and runs every scanner concurrently via
  `asyncio.gather` rather than sequentially -- both prerequisites for
  adding the additional scanners above without flooding every PR with
  pre-existing findings or stacking up each scanner's own timeout.
- `PrecheckResult.failed_scanners`: a scanner that crashes/times out is
  now surfaced in the review comment's degraded-coverage section, not
  just a backend log line, so a genuine coverage gap is distinguishable
  from "ran clean, found nothing." Purely observability by default.
- `ARGUS_PRECHECK_BLOCK_ON_SCANNER_FAILURE` (opt-in, off by default):
  forces the verdict to `BLOCKING` when a precheck scanner failed this
  round, for repos that have decided a silently-skipped deterministic
  gate is a worse outcome than a blocked review. See `docs/PRECHECKS.md`'s
  "Opting into fail-closed on scanner failure" section.

## [0.1.3] - 2026-08-03

### Added

- Per-message and per-tool-result context-usage logging (TECH-4734),
  making an autocompact-thrashing pattern in long reviewer sessions
  (context repeatedly refilling to the limit within a few turns,
  starving the reviewer of any real progress) directly visible in logs
  for the first time instead of surfacing only as an empty/garbled
  finding.
- `ARGUS_CONTEXT7_BASE_URL` override (TECH-4736), so a caller proxying
  `CONTEXT7_API_KEY` through an intermediary (e.g. the
  `argus-review-loop` skill's rh-mcp credential proxy) can point
  Context7 MCP calls at the proxy instead of the real host.

## [0.1.2] - 2026-07-31

### Fixed

- `ANTHROPIC_AUTH_TOKEN` (the standard bearer/gateway-proxy credential
  convention) is now supported alongside `ANTHROPIC_API_KEY`. Previously
  `Settings` required `ANTHROPIC_API_KEY` unconditionally, so a caller
  routing through a corporate LLM gateway/proxy with only
  `ANTHROPIC_AUTH_TOKEN` set got a hard startup failure with no
  workaround.

## [0.1.1] - 2026-07-24

### Fixed

- README quickstart command: `uvx argus-code-review ...` doesn't work
  as documented — `uvx` only infers the console script name from the
  package name when they match, and here they don't (package
  `argus-code-review`, script `argus`). Corrected to
  `uvx --from argus-code-review argus ...`, confirmed working
  end-to-end against a real PR.

## [0.1.0] - 2026-07-24

### Added

- Initial public release of Argus: a self-orchestrated PR review agent
  using LangGraph + the Claude Agent SDK.
- Three storage backends for round history and pipeline checkpoints:
  local SQLite (zero-config default), Postgres, and an HTTP shim for
  sandboxed environments.
- A prompt override search chain (`ARGUS_PROMPTS_DIR` →
  `./.argus/prompts/` → `~/.config/argus/prompts/` → packaged prompts),
  plus `ARGUS_NO_PROMPT_OVERRIDES`/`--no-prompt-overrides` to force the
  packaged set.
- `argus --version`, `argus prompts list`, and `argus prompts export`.

[Unreleased]: https://github.com/redesignhealth/argus-review/compare/v1.2.1...HEAD
[1.2.1]: https://github.com/redesignhealth/argus-review/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/redesignhealth/argus-review/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/redesignhealth/argus-review/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/redesignhealth/argus-review/compare/v0.5.1...v1.0.0
[0.5.1]: https://github.com/redesignhealth/argus-review/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/redesignhealth/argus-review/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/redesignhealth/argus-review/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/redesignhealth/argus-review/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/redesignhealth/argus-review/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/redesignhealth/argus-review/compare/v0.3.4...v0.4.0
[0.3.4]: https://github.com/redesignhealth/argus-review/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/redesignhealth/argus-review/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/redesignhealth/argus-review/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/redesignhealth/argus-review/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/redesignhealth/argus-review/compare/v0.2.11...v0.3.0
[0.2.11]: https://github.com/redesignhealth/argus-review/compare/v0.2.10...v0.2.11
[0.2.10]: https://github.com/redesignhealth/argus-review/compare/v0.2.9...v0.2.10
[0.2.9]: https://github.com/redesignhealth/argus-review/compare/v0.2.8...v0.2.9
[0.2.8]: https://github.com/redesignhealth/argus-review/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/redesignhealth/argus-review/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/redesignhealth/argus-review/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/redesignhealth/argus-review/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/redesignhealth/argus-review/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/redesignhealth/argus-review/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/redesignhealth/argus-review/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/redesignhealth/argus-review/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/redesignhealth/argus-review/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/redesignhealth/argus-review/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/redesignhealth/argus-review/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/redesignhealth/argus-review/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/redesignhealth/argus-review/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/redesignhealth/argus-review/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/redesignhealth/argus-review/commits/v0.1.0
