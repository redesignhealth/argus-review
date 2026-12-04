# Reviewer bench

The reviewer bench is Argus's static, config-driven assignment of an LLM
platform, model, and caching mode to each leaf reviewer. It exists so a team
can make deliberate, reviewable choices about where reviewer work runs—for
example, moving the reviewer fan-out to Gemini without changing the review
graph or prompt files.

The bench is **not** dynamic or adaptive routing. Configuration is human-edited
and should be committed and reviewed like any other operational configuration.
The packaged default routes `[bulk_reviewer]` to Gemini (`gemini-mini`) for
cost optimization while keeping individual roles on Claude (`claude-sdk`).
The bench applies to the leaf reviewers; planner, writer, coverage, and
lite-review paths remain bench-independent.

## Configuration units

The TOML configuration has two kinds of unit, and a third, optional way to
refine the first:

- `[bulk_reviewer]` is the shared platform/model/caching (and optional `effort`)
  default for all generalist-shaped reviewers: each system-group reviewer
  (including gap-fill reviewers), every named specialist, and the tests-and-docs
  reviewer. These reviewers continue to use their own existing packaged prompt
  files; only platform, model, caching and effort are configurable.
- `[roles.<name>]` configures an individual role independently. The currently
  wired individual roles are `cross-cutting`, `blocking-validator`, and
  `feedback-verifier`. These entries also specify `prompt_name`.
- `[roles.<bulk role name>]` is an optional, **sparse** per-role override of
  `[bulk_reviewer]` (see [Per-role models for the bulk reviewers](#per-role-models-for-the-bulk-reviewers)).

All of the leaf roles currently defined by the bench are wired to their runner
functions. An override for an unknown or future role is validated and emits a
warning that the role is not wired, so it has no effect on an actual review run.

## Override chain

Argus starts with the packaged `argus/bench_default.toml` and sparse-merges the
following layers in this order, from lowest to highest priority:

1. Packaged `argus/bench_default.toml`.
2. `~/.config/argus/bench.toml`, respecting `$XDG_CONFIG_HOME` when it is set.
3. `./.argus/bench.toml`, resolved as `Path.cwd() / ".argus" / "bench.toml"`.
   This means it is relative to the working directory of the `argus` process
   when it runs, not necessarily the repository root.
4. The file named by `ARGUS_BENCH_FILE`, an explicit override file merged on
   top of layers 1–3. If this path does not exist or is not a file, Argus
   raises an error instead of silently ignoring the request.
5. The file named by `ARGUS_OPERATOR_BENCH_FILE`, an operator-supplied overlay
   with the same schema and validation, merged after every other file. Unlike
   layers 2–4 it is **not** skipped by `ARGUS_NO_BENCH_OVERRIDES`. See
   [Operator bench file](#operator-bench-file).

The standard user and working-directory files are optional and skipped when
absent. Every overlay is **sparse**: include only the keys you want to change;
omitted keys fall through to the layer below.

Set `ARGUS_NO_BENCH_OVERRIDES` to a truthy value to skip layers 2–4 and force
the packaged default only (plus layer 5 if `ARGUS_OPERATOR_BENCH_FILE` is set).
This is useful for CI or official runs that must not accidentally inherit a
developer's local configuration.

### Operator bench file

A hosted operator that sets `ARGUS_NO_BENCH_OVERRIDES=1` so nothing but the
packaged defaults and its own flags can affect a review can still supply
per-role settings (`[roles.<role>]` tables exist only in bench files) by naming
a file in `ARGUS_OPERATOR_BENCH_FILE`:

```bash
export ARGUS_NO_BENCH_OVERRIDES=1
export ARGUS_OPERATOR_BENCH_FILE=/etc/argus/operator-bench.toml
```

- It uses the same schema and validation as every other overlay and is
  sparse-merged on top of all other file layers, so it wins over the user-global,
  repo-local and `ARGUS_BENCH_FILE` files for any key it sets. Role tables merge
  key by key with lower layers, as for the other overlays.
- With `ARGUS_NO_BENCH_OVERRIDES` set it is the only file layer applied;
  `ARGUS_BENCH_FILE`, `~/.config/argus/bench.toml` and `./.argus/bench.toml` stay
  ignored. With the switch off it is applied in addition to them.
- A set-but-missing, unreadable or invalid file is a hard error naming the
  variable, and so is a set-but-empty value. There is no silent fallback.
- It is read from the real process environment only, never from a settings
  object or the reviewed repository. A `.env` file cannot supply it: the dotenv
  loader skips this key and logs a warning, so a `.env` in the working directory
  (for a review, possibly the reviewed checkout) has no effect on it. If the
  operator file lives inside the reviewed repository, a PR that edits it is
  force-blocked like any other bench file. Added diff lines that mention the
  variable are force-blocked like the other bench routing variables (see below).
- The file is read once per process and cached by path, like the other layers;
  restart the process to pick up edits.
- With the variable unset, nothing changes.

### PR review guardrail

Any PR that touches a bench configuration file (such as `.argus/bench.toml`
or `argus/bench_default.toml`) or adds lines modifying bench routing environment
variables (`ARGUS_BENCH_FILE`, `ARGUS_OPERATOR_BENCH_FILE` or `ARGUS_NO_BENCH_OVERRIDES`) is automatically
and deterministically force-BLOCKED by Argus.

Because the bench configuration selects the LLM platform and model that leaf
reviewers execute on for the entire repository, modifying it requires explicit
human sign-off. This guard is deliberately not opt-out-able via configuration
or environment variables. Autonomous review loops cannot dismiss this finding;
if a bench configuration change was unintentional, removing the file clears the
block on the next review round. If intentional, the PR must be escalated for
human review.

## Values and credentials

Valid `platform` values are exactly:

- `"claude-sdk"`
- `"gemini"`
- `"openai-responses"`
- `"openai-router"`

Valid `effort` values are `"low"`, `"medium"` and `"high"`, plus `"none"` in a `[roles.<bulk role>]` table only (it drops an `effort` inherited from `[bulk_reviewer]`); see [Reasoning effort](#reasoning-effort).

Valid `caching` values are `"auto"` (the default), `"on"`, and `"off"`. However, how caching is handled depends on the platform runner:

- **`gemini`**: The Gemini runner actively consumes and respects `caching`. `"on"` creates an explicit context cache holding the system prompt, tools and tool config (with graceful degradation if they fall below Gemini's minimum cache size). `"auto"` (the default) and `"off"` create no cache and send each request inline, so caching is left to Gemini's automatic prefix caching, which repeats across the turns of a reviewer's growing conversation. Prefer `"auto"` for the long, multi-turn bulk reviewers: an explicit cache covers only the small static prefix, and the conversation is sent uncached on top of it.
- **`claude-sdk`**: Does not use explicit caching. If `caching` is explicitly set to anything other than `"auto"` (e.g. `"on"` or `"off"`), the runner logs a warning and ignores the setting.
- **`openai-responses`**: Does not inspect `entry.caching`. OpenAI's Responses API handles prompt caching automatically on the server side (for prefixes >= 1024 tokens) without manual cache control.
- **`openai-router`**: Same runner as `openai-responses`, so the same caching behavior (server-side, automatic, whatever the router provides).

### Platform credentials

Because the bench configures leaf reviewers only, full reviews still require baseline Anthropic, OpenAI, and GitHub credentials for bench-independent pipeline stages (including repository cloning, diff fetching, the planner, coverage, the writer, and the lite-review path) regardless of which platform leaf reviewers use. See [Managing secrets in the README](../README.md#managing-secrets) for the complete baseline credential list.

Leaf reviewers additionally require credentials for their configured platform:

| Platform | Required environment | Optional environment |
| --- | --- | --- |
| `claude-sdk` | `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` | — |
| `openai-responses` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` |
| `gemini` | `GOOGLE_API_KEY` | `GOOGLE_BASE_URL` |
| `openai-router` | `ARGUS_ROUTER_API_KEY` and `ARGUS_ROUTER_BASE_URL` | — |

The Gemini runner raises `ValueError("GOOGLE_API_KEY is required")` when its
credential is missing. The base URL variables are useful when routing a
provider through a compatible proxy or gateway.

## Running bulk reviewers on a model router

`openai-router` runs a leaf reviewer on an OpenAI-compatible model router that
exposes the Responses API at its own base URL, with its own API key and its own
model ids. Argus reuses its OpenAI Responses runner (the same tools, turn budget
and `ARGUS_SESSION_TIMEOUT`), pointed at the router:

- It uses `ARGUS_ROUTER_API_KEY` and `ARGUS_ROUTER_BASE_URL` only. It never reads
  `OPENAI_API_KEY` or `OPENAI_BASE_URL`, so structured-output extraction and the
  `openai-responses` platform keep using the direct OpenAI settings. If either
  router setting is missing, Argus exits at start-up, in the same place it checks
  `GOOGLE_API_KEY`.
- `ARGUS_ROUTER_BASE_URL` must use `https://`, because the key is sent as a Bearer
  token. `http://` is accepted only for `localhost`, `127.0.0.1` and `::1` (local
  test servers). URLs that embed credentials (`https://user:pw@host`) are rejected. The check runs at start-up and again when the client is built.
- **`ARGUS_ROUTER_API_KEY` is sent as a Bearer token to whatever
  `ARGUS_ROUTER_BASE_URL` names. Point it only at a host you trust.**
- The `model` is an opaque router model id. It is not looked up in the alias map
  and is not checked against a model family (`gpt-`, `claude-`, ...). Only its
  shape is validated: 1-128 characters, starting with a letter or digit, then
  letters, digits and `. _ : / @ + -`.
- Cost is the sum of the `usage.cost` value the router reports on each response.
  If a response carries no usable cost (missing, not a number, negative, NaN or
  infinite; a numeric string is accepted) it counts as 0.0 (unknown) and Argus
  logs one warning per session. Argus never looks up a
  price for a router model id, because the router bills by its own rates.
- Router sessions are stateless: every turn sends `store=false` and the whole
  conversation (the user input, every earlier output item, then the new tool
  outputs) with no `previous_response_id`. `reasoning` items that carry no
  encrypted content are left out of the replay, since a stateless router cannot
  resolve them. The turn cap and `ARGUS_SESSION_TIMEOUT` still apply. The models
  that actually served the calls (an auto-routing id may resolve to another model) are logged once per session.
- The router client is wrapped for tracing like the other OpenAI clients.
  Tracing is off unless `LANGSMITH_API_KEY` is set (Argus then also enables
  LangSmith tracing). When it is on, full request and response payloads are
  exported, including the replayed history and tool outputs, which can contain
  repository content.
- Known limitation: because the full history is resent every turn, request size
  grows with every tool output and a long session can approach the router's
  context limit. Argus does not truncate or compact the history; it logs a
  warning once the replayed input passes about 400,000 characters so runaway
  sessions are visible.

Select it from the command line or environment when bench overrides are
disabled (`ARGUS_NO_BENCH_OVERRIDES=1`), where a bench file cannot be used:

```bash
export ARGUS_ROUTER_API_KEY=...
export ARGUS_ROUTER_BASE_URL=https://router.example.com/v1
export ARGUS_NO_BENCH_OVERRIDES=1
argus review owner/repo --pr 123 \
  --specialist-platform openai-router --specialist-model some-router-model
```

The example sets `ARGUS_NO_BENCH_OVERRIDES=1` rather than passing
`--no-prompt-overrides`: that flag only ignores prompt override directories and
does not disable bench override files.

`--specialist-platform` / `ARGUS_SPECIALIST_PLATFORM` is applied after every
file layer, sets the `[bulk_reviewer]` group default (see
[Precedence](#precedence-per-role-tables-and-the-group-flags) for how it
interacts with per-role tables), and takes `claude-sdk`, `gemini`, `openai-responses` or
`openai-router`. Without it, `--specialist-model` alone behaves as before (it
forces `claude-sdk`). With it, `--specialist-model` names the model for the bulk
reviewers only: the writer, planner, coverage check, cross-cutting reviewer,
validators and lite-review path keep their direct-provider models. The stored
`subagent_model` records the model the bulk reviewers are configured to use
(`openai-router:<model id>` for a router; see [What a run reports](#what-a-run-reports)).

The router must support tool (function) calling in the Responses format.

Bench configuration is validated once when it is loaded, before review work
starts. Unknown top-level or table keys, invalid platforms or caching values,
missing required keys, unknown model aliases, and invalid packaged prompt names
fail loudly with `ValueError`. There is no minimum-tier safety floor: the
bench's defaults are expected to be PR-reviewed, and runtime overrides are
treated as an intentional operator choice.

## Example: override bulk reviewers

Because `[bulk_reviewer]` is the shared unit for the system-generalist,
specialist, and tests-and-docs reviewers (defaulting to Gemini with
`model = "gemini-mini"`), one sparse overlay can customize them—for example,
routing back to Claude:

```toml
[bulk_reviewer]
platform = "claude-sdk"
model    = "claude-default"
```

Or switching to OpenAI:

```toml
[bulk_reviewer]
platform = "openai-responses"
model    = "gpt-mini"
```

Place this snippet in `.argus/bench.toml` for the current process working
directory, in the XDG user config for a user-wide setting, or in an explicit
file selected with `ARGUS_BENCH_FILE`. Ensure the relevant platform credentials
are available to the process before running the review.

For an individual role, use a sparse `[roles.<name>]` overlay instead. Because
the overlay layers are merged recursively onto `argus/bench_default.toml`, an
existing packaged role (such as `cross-cutting`, `blocking-validator`, or
`feedback-verifier`) only requires the specific keys you want to change—for
example, specifying only `model = "claude-frontier"` or `platform = "openai-responses"`.
All omitted keys fall through and inherit from the default layer. Defining all
required keys (`platform`, `model`, and `prompt_name`; with `caching` optional
and defaulting to `"auto"`) is only necessary when configuring a brand-new role
that does not exist in the packaged default.

## Per-role models for the bulk reviewers

Teams often want a cheaper model on low-risk review topics and a stronger one on
security or infrastructure. Each bulk-shaped role can be configured on its own
with a `[roles.<role>]` table. The bulk role names are:

- `system-generalist` (the system-group reviewers, including gap-fill reviewers)
- `tests-and-docs`
- `specialist-<name>` for each specialist: `specialist-security`,
  `specialist-infra`, `specialist-deployment`, `specialist-frontend`,
  `specialist-llm-patterns`, `specialist-observability`,
  `specialist-orchestration`, `specialist-slackbot`, `specialist-sql`

A bulk role's table accepts any subset of `platform`, `model`, `caching` and
`effort`. Every key you leave out is inherited from `[bulk_reviewer]`. Bulk
roles keep their built-in prompts, so `prompt_name` is rejected with an error.
The existing checks apply to the effective values of each role (platform/model
family compatibility, router model id shape, `effort` support), and every error
names the role (`[roles.specialist-sql]: ...`). If a role names a `platform`
different from the one it inherits, it must also name a `model`, because the
inherited model would not belong to the new platform. Unlike
`[bulk_reviewer]`, a role table that sets only `model` never infers the platform
from the model family: it inherits the platform from `[bulk_reviewer]` (router
model ids are opaque, so inference could silently move a role off the router).
To change provider for a role, set `platform` and `model` together.

A role cannot clear an inherited key by omitting it. To opt a role out of an
`effort` set in `[bulk_reviewer]` (for example to run it on `gemini`, which does
not support `effort`), set `effort = "none"` in the role table.

Worked example, `.argus/bench.toml`:

```toml
# Default for every bulk reviewer: a low-cost model.
[bulk_reviewer]
platform = "gemini"
model    = "gemini-mini"

# Stronger models where a miss costs the most. Everything else, including the
# system generalists and tests-and-docs, stays on the default above.
[roles.specialist-security]
platform = "claude-sdk"
model    = "claude-opus"
effort   = "high"

[roles.specialist-infra]
platform = "claude-sdk"
model    = "claude-default"

# A different provider for one topic, with its own effort.
[roles.specialist-sql]
platform = "openai-responses"
model    = "gpt-mini"
effort   = "medium"
```

### Precedence: per-role tables and the group flags

For a bulk role, lowest to highest priority:

1. Packaged `argus/bench_default.toml`.
2. `~/.config/argus/bench.toml`, then `./.argus/bench.toml`, then the file named
   by `ARGUS_BENCH_FILE`. Each layer is sparse-merged key by key, for
   `[bulk_reviewer]` and for each `[roles.<role>]` table alike. Disabled
   entirely by `ARGUS_NO_BENCH_OVERRIDES`.
   Then the file named by `ARGUS_OPERATOR_BENCH_FILE`, merged the same way
   after those and applied even when `ARGUS_NO_BENCH_OVERRIDES` is set.
3. `--specialist-model` / `ARGUS_SPECIALIST_MODEL` and `--specialist-platform` /
   `ARGUS_SPECIALIST_PLATFORM`. These set the `[bulk_reviewer]` group default
   only, after every file layer. They are the group default the per-role tables
   inherit from.
4. The role's own `[roles.<role>]` keys, where set.

So an explicit per-role table is a more specific choice and beats a group flag
for that role; the flags still decide every bulk role that has no table of its
own, and keys a table leaves out are inherited from the flagged default. When a
flag is in use and at least one bulk role's table gives it a different
platform or model, Argus logs one INFO line naming those roles, for example
`per-role [roles.<name>] tables still apply to: specialist-security=claude-sdk:claude-opus`.
To make a flag apply to every bulk role, drop the per-role tables or set
`ARGUS_NO_BENCH_OVERRIDES=1`, which ignores every bench file except an
operator file (with none, the flags apply to all bulk roles, as before). Note that `ARGUS_SPECIALIST_MODEL` also
repoints what the `claude-default` alias resolves to (see
[`--specialist-model` in the README](../README.md#getting-started)), so a role
table that names `claude-default` follows that model too.

A table in a lower file layer is not erased by a higher layer's
`[bulk_reviewer]`: a higher layer overrides a role only by naming that role.

### Reasoning effort

`effort` (`"low"`, `"medium"` or `"high"`) is optional in `[bulk_reviewer]` and
in every role table; a `[roles.<bulk role>]` table also accepts `"none"` to opt out
of an inherited value (`[bulk_reviewer]` and other role tables reject it). Absent means today's behaviour exactly: nothing extra is
sent to the provider. Where it is set:

| Platform | What Argus sends |
| --- | --- |
| `claude-sdk` | `ClaudeAgentOptions(effort=...)` of the pinned Claude Agent SDK |
| `openai-responses`, `openai-router` | `reasoning={"effort": ...}` on each Responses API request |
| `gemini` | Not supported: Gemini's thinking control is model-specific (`thinking_level` or `thinking_budget`), so `effort` is rejected with an error naming the role |

Whether a model honours the setting is up to the model: pick a reasoning-capable
model. `effort` that a role would inherit from `[bulk_reviewer]` while moving to
`gemini` is rejected too; set `effort = "none"` in that role's table to opt out
of the inherited value, or set it on the roles that want it instead.

### What a run reports

- `subagent_model` (stored with the round) is unchanged and stays the
  `[bulk_reviewer]` group default, so it is the model the roles without their own
  table are configured to use.
- The result JSON (`-o review.json`, and the stored `result_json`) has a new
  `reviewer_models` map from bench role name to what that role is configured to
  run on (resolved from the bench config when the review finishes):

  ```json
  "reviewer_models": {
    "specialist-security": {"platform": "claude-sdk", "model": "claude-opus-5-5", "effort": "high"},
    "specialist-sql": {"platform": "gemini", "model": "gemini-3.8-flash", "effort": null}
  }
  ```

  It lists every leaf role (bulk roles and `cross-cutting`, `blocking-validator`,
  `feedback-verifier`). `model` is the concrete model id; a router model id is
  reported as given, with `platform` set to `openai-router`. The map is empty for
  lite reviews (they do not use the bench), for reviews halted before dispatch (a
  halt after the reviewers ran still reports it) and if the bench config cannot
  be resolved (a warning is logged).
- Per-stage cost and the per-agent run records already carry the model each
  session actually used, so cost attribution is per role.
