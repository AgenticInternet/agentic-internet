---
title: "Evaluation-Driven Agent Runtime Modernization"
area: "Agent execution, orchestration, observability, and evaluation"
status: proposed
risk: high
created: 2026-12-04
updated: 2026-12-04
author: agent
base_commit: bb2dcd0
---

# Plan: Evaluation-Driven Agent Runtime Modernization

## Intent

Replace the repository's divergent experimental execution paths with one
compatible, observable, evaluation-driven runtime. Keep SmolAgents as the
execution engine, but put a small project-owned control plane around it so every
single-agent and multi-agent run has the same lifecycle, budgets, failure
semantics, trace format, and regression harness.

This is a strangler migration, not a rewrite. Existing public imports and CLI
commands continue to work while new internals are introduced behind adapters.
Multi-agent orchestration must demonstrate a measured benefit over a
single-agent baseline before it is expanded.

## Current Evidence

This plan was written against `bb2dcd0`. Its evidence was re-verified on
2026-12-04 at merge commit `55566a7`, after merging upstream PR #7
(stabilization baseline, upstream plans 001–005; see
[PLANS.md](../../PLANS.md#L30-L38)). File paths in the table are relative to
`agentic_internet/` unless they start with `tests/`, `pyproject.toml`, or
`.github/`.

Pre-merge baseline measured at `bb2dcd0`:

- `198 passed` in 3.75 seconds; total line coverage is 51%.
- Ruff lint/format and mypy pass.
- The golden-principles check failed only because `docs/exec-plans/active/` did
  not exist. This plan and upstream Plan 001 (`.gitkeep`) resolved that.
- Installed SmolAgents was 1.21.2, while `pyproject.toml` permitted any version
  from 0.1.0 onward.
- There is no first-party `evals/` or `experiments/` tree. This is still true
  at `55566a7`.

Post-merge state at `55566a7`:

- The SmolAgents floor is `smolagents[mcp]>=1.21.2` (RTM-0 slice 3), and
  `uv.lock` still resolves 1.21.2. The installed API still provides
  `max_steps`, `planning_interval`, `step_callbacks`, `final_answer_checks`,
  `managed_agents`, `name`/`description`/`provide_run_summary`,
  `return_full_result`, and `RunResult(output, state, messages, token_usage,
  timing)`.
- LiteLLM is 1.108.3 (upstream Plan 005).
- Post-merge gates at `1e52135` (see the Progress Log): 325 passed and 1
  opt-in skip (upstream `master` at `589a0c1`: 250 passed, 1 skip), total line
  coverage 72% (`master`: 65%), Ruff, mypy, lockfile, and golden principles
  clean.

| Evidence | Why it matters |
|----------|----------------|
| `agents/internet_agent.py:66,93-126` | **Fixed upstream in PR #7 (Plan 001).** Both `ToolCallingAgent` and `CodeAgent` now receive `max_steps=max_iterations` and `planning_interval` (1 or `None`), and `tools=[]` stays empty. What remains for this plan: max-steps exhaustion is still returned as an ordinary answer. |
| `agents/multi_model/system.py:210-233,403-421` | Multi-model run limits are not policy-driven. `CodeAgent` workers get a hardcoded `max_steps=20`, `ToolCallingAgent` workers get the SmolAgents default, and only the orchestrator uses `recipe.max_steps`. |
| `agents/internet_agent.py:177-191` and `agents/basic_agent.py:23-66` | Model and execution failures become strings, so callers cannot reliably distinguish success, model failure, tool failure, or partial completion. |
| `agents/multi_model/system.py:423-446` | A timeout wraps `asyncio.to_thread`; timing out the await does not kill the underlying thread. The timeout error also interpolates `timeout` instead of `effective_timeout`, so it reports `None` when a library caller relies on the recipe timeout. The `multi` CLI passes `recipe.timeout_seconds` explicitly (`cli.py:222-229`). |
| `agents/multi_model/model_manager.py:19-186` | **Partially addressed upstream (Plan 002).** Explicit central aliases now resolve exactly first (`79-92`). `ModelManager` still eagerly constructs a hardcoded provider suite (`19-72`). It also keeps legacy name/role mappings and fallback (`94-186`) separate from `config/settings.py` and `utils/model_utils.py:66-128`. |
| `agents/multi_model/tools.py:30-107`, `agents/multi_model/system.py:44-73,304-306` | Search tools hold a back-reference to the whole system and mutate shared memory and current-task state. A new run overwrites that state and uses second-resolution IDs, so overlapping runs can contaminate each other's metrics and traces. |
| `agents/use_cases.py:20-21,40-44`, `agents/multi_model/system.py:136-138,246-247,326-330`, and `cli.py:174-229,258-293` | Required-worker degradation, per-worker limits, and routing policy are not enforced. `routing_policy` appears only in the orchestrator prompt and the use-case summary. The `multi` command's `--workers` value is never forwarded, and the `orchestrate` command's `--workers` list is only echoed and saved. Declared controls can differ from actual execution and spend. |
| `agents/multi_model/tools.py:422-441` and `agents/multi_model/system.py:123-247` | A custom `AgentTool` reimplements delegation even though SmolAgents 1.21.2 supports managed agents, full run results, step callbacks, and final-answer checks. Failures are again converted to text. |
| `agents/multi_model/context.py:12-40` | Context "compression" replaces content with a count marker and resets an estimated token count; it does not produce a faithful summary or a resumable checkpoint. |
| `agents/search_orchestrator.py:122-406` | A separate orchestrator implements its own concurrency, prompt routing, history, result aggregation, and an async wrapper marked experimental. |
| `agents/use_cases.py:32-67` and `agents/orchestration_runtime.py:27-123` | Typed recipes and tool resolution are a good foundation, but they describe configuration rather than a shared execution lifecycle. |
| `tests/test_orchestration_runtime.py` and `tests/test_search_orchestrator.py` | Existing tests pin helper and procedure behavior with fakes; there is no versioned outcome dataset, trajectory replay, model/prompt comparison, or cost/latency regression report. |
| `pyproject.toml:11-35` and `.github/workflows/ci.yml:16-27` | **Done.** RTM-0 slice 3 raised the SmolAgents floor (line 12) and made CI install with `uv sync --locked` (line 27). Upstream Plan 005 upgraded LiteLLM to `>=1.108.3,<2` (line 31), pinned setup-uv v10.3.3 by full SHA, and pinned uv 0.13.7 (lines 17-19). Other direct dependencies keep broad floors, so future upgrades remain intentional lockfile changes. |

## Design Decisions

1. **One control plane, multiple agent strategies.** `ToolCallingAgent`,
   `CodeAgent`, `BasicAgent`, and recipe-based teams are adapters behind one run
   contract. Do not build a second ReAct loop.
2. **Deterministic control plane; probabilistic data plane.** Lifecycle,
   budgets, validation, retries, approvals, and output schemas stay in typed
   Python. Research judgment, source selection, and synthesis stay in prompts.
3. **Native SmolAgents first.** Use `max_steps`, `planning_interval`,
   `step_callbacks`, `managed_agents`, `final_answer_checks`,
   `return_full_result`, and `RunResult` where they fit. Add an adapter rather
   than depending on these APIs throughout the codebase.
4. **Traces before memory; evals before orchestration.** Do not add persistent
   memory, self-reflection, or more workers until sanitized traces and baseline
   evals show a concrete need.
5. **Outcome tests over exact trajectories.** Assert task outcomes, critical
   safety/tool constraints, citations, and terminal state. Permit different
   valid reasoning paths.
6. **Security remains deterministic.** Do not relax URL validation, code
   execution boundaries, MCP trust settings, browser side-effect controls, or
   secret redaction in the name of prompt-native flexibility.
7. **No new framework by default.** A new durable-execution, tracing, or eval
   dependency requires a separate ADR and explicit human approval after a
   spike demonstrates that the standard library plus current dependencies is
   insufficient.
8. **Run state is isolated and bounded.** Each run and attempt gets a unique
   context passed explicitly to tools and workers. No tool may mutate a shared
   orchestrator's current-run pointer; process-lifetime history must be bounded.
9. **Declared recipe controls are enforceable.** Deterministic fan-out/join is
   runner code. For coordinator-delegated recipes, the model chooses among legal
   worker actions while the runner enforces required capabilities, per-worker
   limits, concurrency, degradation, and budget accounting.

## Target Architecture

```mermaid
flowchart LR
    User["CLI or library caller"] --> Facade["Existing public facades"]
    Facade --> Adapter["Compatibility adapter"]
    Adapter --> Runner["AgentRunner"]
    Runner --> Policy["RuntimePolicy and budgets"]
    Policy --> Engine["SmolAgents adapter"]
    Engine --> Models["Lazy model registry"]
    Engine --> Tools["Tool registry and capability metadata"]
    Engine --> Result["Typed RunResult"]
    Runner --> Events["RunEvent stream"]
    Events --> Sink["Null, memory, or redacted JSONL sink"]
    Events --> Eval["Offline trajectory replay and eval runner"]
    Dataset["Versioned eval datasets"] --> Eval
    Eval --> Report["Quality, safety, latency, token and cost report"]
```

The new `runtime/` layer may import tool contracts and SmolAgents, but tools
must not import runtime services. CLI modules render results and own process
exit codes; they do not infer failure by parsing output strings.

## Acceptance Criteria

- [ ] A typed `RunRequest`, `RuntimePolicy`, `RunResult`, `WorkerResult`,
      `RunEvent`, `RunManifest`, and terminal-status enum cover success,
      degraded/partial completion, max steps, failure, timeout, cancellation,
      and blocked/approval-required states.
- [ ] All new execution paths return `RunResult` internally. Existing
      `InternetAgent.run() -> str`, research dictionaries, search result
      dictionaries, multi-model JSON output, public imports, and CLI output
      remain compatible through explicit serializers until a separate
      deprecation/release plan.
- [ ] `max_iterations` and planning configuration have consistent, tested
      behavior for both `ToolCallingAgent` and `CodeAgent`; max-steps exhaustion
      is not reported as success. (`InternetAgent` forwarding was delivered
      upstream in PR #7 and is covered by `tests/test_internet_agent.py`;
      recipe-driven worker limits and the max-steps terminal state remain.)
- [ ] Timeout behavior is truthful: per-tool deadlines and cooperative
      cancellation at step boundaries are tested, and documentation states
      that cancelling `asyncio.to_thread()` does not forcibly stop running
      Python or an external provider call.
- [ ] Every configured run emits structured, correlated events containing
      run/step IDs, status, duration, requested and effective model/provider,
      tool outcome, token usage when available, recipe/prompt versions, and a
      trace reference. Raw prompts, scraped content, browser data, and secrets
      are excluded by default; redaction tests pass.
- [ ] Provider fallback records the requested model, effective model, and
      reason. Explicit model selection never silently becomes a different
      provider in the new runtime. The new CLI backend maps failed/timed-out
      runs to nonzero exit codes; any change from legacy exit behavior is
      documented and enabled only at the rollout boundary.
- [ ] Concurrent fake runs on one system cannot overwrite each other's context,
      metrics, history, or events. Run/attempt IDs are collision-resistant and
      retained history is bounded.
- [ ] Recipe preparation reports missing required capabilities explicitly;
      `parallel_then_synthesize` has deterministic fan-out/join, per-worker
      limits, and tested `max_workers` enforcement, including the existing CLI
      `--workers` option.
- [ ] A versioned seed evaluation suite contains at least 12 cases: normal and
      adversarial cases for each built-in recipe, plus timeout, provider/tool
      failure, prompt-injection content, and max-steps cases. Offline replay
      runs without credentials on every PR; live evals are opt-in and budgeted.
- [ ] An aggregate baseline compares a single agent against each applicable
      multi-agent recipe using the same model where possible. Reports include
      task success, evidence/citation checks, critical tool constraints,
      latency, steps, tokens, and cost labeled as provider-reported or estimated.
      Multi-agent expansion requires documented uplift, not intuition.
- [ ] Every experiment has a reproducible manifest with git SHA; hashes of the
      lockfile, configuration, prompts, datasets, and judge rubric; actual
      model/provider/fallback chain; sampling settings; and dependency versions.
- [ ] Deterministic tests isolate dotenv/environment state and outbound network
      access. A real local MCP stdio or HTTP fixture covers process lifecycle
      without external credentials; external-service tests use `integration`.
- [ ] Model construction is lazy and uses one configuration-driven registry;
      `ModelManager` and `initialize_model()` become adapters rather than
      competing sources of model truth. (Upstream Plan 002 added exact
      central-alias resolution in `ModelManager`; eager construction and the
      legacy name/role mappings remain.)
- [ ] CI uses the lockfile, deterministic offline tests stay credential-free,
      live tests are marked `integration`, and existing quality gates pass.
      (Lockfile install is done by RTM-0 slice 3. The setup-uv SHA pin, uv
      0.13.7, and the LiteLLM 1.108.3 upgrade are done upstream in Plan 005.)
- [ ] `ARCHITECTURE.md`, `DESIGN.md`, `RELIABILITY.md`, `SECURITY.md`,
      `QUALITY_SCORE.md`, README usage, and this plan are updated as phases
      land. Any new dependency or public interface change stops for review.

## Non-Goals

- No big-bang rewrite, framework migration, hosted control plane, database,
  distributed queue, UI, billing, scheduling, or SaaS authentication.
- No persistent long-term memory or self-modifying prompts/code in this plan.
- No always-on evaluator-optimizer/reflection loop. A bounded refinement loop
  is a later experiment only if evals show benefit that justifies its cost.
- No new observability vendor or required OpenTelemetry/Langfuse dependency.
  The event schema should permit a later adapter without committing to one.
- No autonomous live evals on untrusted pull requests and no credential
  requirement for ordinary unit tests.
- No removal of sandboxing, input validation, approval requirements, or MCP
  trust controls; no claim that local Python execution is a security boundary.
- No immediate deletion of legacy public classes. Internal removal happens only
  after parity, migration documentation, and a separate deprecation decision.

## Proposed Contracts

Names are illustrative and must be validated in RTM-1 before implementation:

- `RunRequest`: task, recipe ID, model selection/overrides, runtime policy,
  optional conversation/run ID, and caller metadata.
- `RuntimePolicy`: max steps, timeout, planning interval, transient retry
  policy, optional token/cost budget, tool approval policy, and fallback mode.
- `RunResult`: run ID, status, output, typed failure, step count, duration,
  requested/effective model and provider, fallback/degradation details, token
  usage, recipe/prompt versions, and trace reference. `WorkerResult` carries the
  equivalent worker/attempt outcome so failed workers cannot become evidence.
- `RunManifest`: git SHA, lock/config/prompt/dataset/rubric hashes, dependency
  versions, sampling settings, resolved model attempts, and reported versus
  estimated usage/cost. Raw user content is not required for reproducibility.
- `RunEvent`: schema version, event type, run/step/parent/attempt IDs, timestamp,
  duration, safe attributes, and typed error category.
- `RunContext`: unique run/attempt IDs, deadline, cancellation token, bounded
  per-run state, and event sink passed explicitly to model/tool adapters.
- `ToolOutcome` (in `tools/contracts.py` if needed): structured value or typed
  error, retryability, side-effect class, and safe metadata. Adapt existing
  string-returning tools at the runtime boundary before migrating tool APIs.

Retries are limited to classified transient failures with bounded exponential
backoff and jitter. Never automatically retry non-idempotent browser/code/MCP
side effects. Final-answer validation uses deterministic checks first; an
LLM-as-judge is informational until calibrated against human labels.

## Task Graph

| ID | Task | Depends On | Status |
|----|------|------------|--------|
| RTM-0 | Characterization tests, ADR, dependency/API baseline | none | implemented; ADR pending approval |
| RTM-1 | Typed run contracts and compatibility serializers | RTM-0 | proposed |
| RTM-2 | SmolAgents adapter, lifecycle, budgets, failure policy | RTM-1 | proposed |
| RTM-3 | Structured events, redaction, memory/JSONL sinks | RTM-1 | proposed |
| RTM-4 | Eval datasets, deterministic assertions, replay runner | RTM-2, RTM-3 | proposed |
| RTM-5 | Migrate single-agent and chat/research paths | RTM-2, RTM-3 | proposed |
| RTM-6 | Lazy model registry and native managed-agent migration | RTM-4, RTM-5 | proposed |
| RTM-7 | Legacy orchestrator adapters and deprecations | RTM-5 | proposed |
| RTM-8 | CI, locked dependencies, docs, staged rollout | RTM-4 through RTM-7 | proposed |

## Execution Packaging

This document is a program roadmap, not one implementation branch or PR. Only
RTM-0 is immediately executable. Its work should land as separate focused
changes for (1) characterization tests and the ADR, (2) hermetic/local MCP test
infrastructure, and (3) dependency/CI immutability. Do not combine those with
runtime refactoring.

Before each later phase, create a focused child exec-plan linked from this file.
The child plan must include the actual post-dependency API signatures, current
file excerpts, exact files in/out of scope, effort estimate, acceptance tests,
and rollback. Update this roadmap's task status and progress log when that child
plan is approved and when it completes. RTM-2 and RTM-3 may share contracts but
should land separately; RTM-6 must not be bundled with RTM-5.

## Execution Phases

### RTM-0 — Freeze behavior and record decisions

Scope:

- Add characterization tests for `InternetAgent` construction/run behavior,
  default and code-agent max steps, planning configuration, error returns,
  chat reset behavior, recipe timeout behavior, and CLI exit/output contracts.
- Add failure tests for model fallback, tool failure, max steps, timeout,
  required-worker degradation, concurrent run isolation, and CLI `--workers`
  forwarding. Use fakes; do not add live provider calls to unit tests.
- Add shared test fixtures that disable dotenv loading and clear provider/MCP
  variables before package imports, construct fresh settings per case, and
  block outbound sockets in deterministic lanes. Add a real local MCP stdio or
  HTTP server fixture with strict teardown; mark it `integration` if it cannot
  run reliably in the default PR lane.
- Record an ADR for the control-plane/data-plane split, compatibility policy,
  and decision to keep SmolAgents behind an adapter. Drafted as
  [Keep SmolAgents behind a reliability layer](../../design-docs/2026-12-04-smolagents-behind-reliability-layer.md)
  (status: proposed, pending maintainer approval).
- Replace deprecated class-based Pydantic `Config` usage with `ConfigDict` as a
  small isolated baseline cleanup.
- Set the SmolAgents floor to the oldest version that supports the APIs used by
  the adapter, currently verified against 1.21.2, and use a compatible upper
  bound only if the project adopts that policy consistently. Run the full
  migration tests before changing `pyproject.toml`/`uv.lock`.
- Change CI installation to `uv sync --locked --all-extras --dev` after proving
  `uv sync --locked --dry-run --all-extras --dev` is clean. Pin third-party CI
  actions, including the secret scanner, to reviewed full commit SHAs.

Expected files: `tests/test_internet_agent.py`, `tests/conftest.py`, focused
runtime/CLI/MCP tests, `docs/design-docs/`, `pyproject.toml`, `uv.lock`, and
`.github/workflows/ci.yml`.

Gate: all pre-existing behavior is pinned; any intentionally changed behavior
is called out in the ADR rather than hidden in a refactor.

Rollback: revert only the dependency/CI commit or characterization commit. No
production runtime path has changed yet.

Post-merge note (`55566a7`): upstream PR #7 also replaced class-based Pydantic
`Config` with `ConfigDict`. It made `InternetAgent` forward `max_steps` and
`planning_interval` to both agent types and honor `tools=[]`. It also replaced
the setup-uv pin with v10.3.3 and uv 0.13.7. RTM-0 characterization tests that
pinned the pre-merge `InternetAgent` behavior (now in
`tests/test_internet_agent_characterization.py`; upstream owns
`tests/test_internet_agent.py`) were re-pinned to the fixed behavior in
`1404242`, and the multi-model tests were retargeted to
`agents/multi_model/system.py`. The behaviors that the other RTM-0
characterization tests pin are still present in the merged code: the timeout
message, string failures, skipped required workers, the unforwarded
`--workers`, and shared run state.

### RTM-1 — Introduce typed run and event contracts

Scope:

- Add `agentic_internet/runtime/contracts.py` and
  `agentic_internet/runtime/events.py` with schema-versioned Pydantic models.
- Add `runtime/serializers.py` for legacy string/dict/JSON adaptation.
- Add `runtime/sinks.py` with null and in-memory sinks first; add JSONL after
  redaction and path handling tests.
- Keep models, agents, tools, and CLI free to depend on contracts, but avoid
  circular imports back into concrete agents or CLI modules.
- Test every terminal state and serializer, timestamp/ID uniqueness, safe
  metadata serialization, and schema-version rejection behavior.

Gate: contract unit tests pass without initializing a provider or creating a
cache directory as an import side effect.

Rollback: remove unused new modules; no caller has been migrated.

### RTM-2 — Build the SmolAgents execution adapter

Scope:

- Add `runtime/smolagents_adapter.py` and `runtime/runner.py`.
- Map SmolAgents `RunResult.state`, token usage, timing, steps, and final answer
  into the project contract. Use `final_answer_checks` for deterministic output
  contracts and `step_callbacks` for events/cancellation checks.
- Apply max steps and planning consistently. Map max-steps exhaustion to
  `partial`, not success.
- Implement transient-only retry and explicit fallback policy in one place.
  Preserve legacy fallback behavior only inside legacy serializers/adapters.
- Create collision-resistant run/attempt IDs and pass `RunContext` explicitly.
  Remove tool back-references to the orchestrator's mutable current-run state
  on the new path; bound any retained history and attribute every event to a
  run and attempt.
- Implement timeout at the runner boundary plus tool-specific deadlines where
  supported. Add cooperative cancellation between steps; do not claim hard
  thread/process termination. Propagate browser cancellation where the SDK
  supports it, and route untrusted arbitrary code through a separately reviewed
  stoppable process/container boundary before promising hard timeouts.
- Use a fake SmolAgents-compatible agent/model for unit tests. Add a small
  contract test against the installed SmolAgents version that does not call a
  live model.

Gate: tests cover success, final-answer rejection then recovery, max steps,
model error, tool error, retry exhausted, fallback used, timeout, cancellation,
event ordering, and two overlapping runs with isolated state/events.
`InternetAgent` still uses the old path until RTM-5.

Rollback: disable the new runner via construction-time selection; old execution
code remains untouched.

### RTM-3 — Add safe, useful observability

Scope:

- Emit run, step, model, tool, approval, and terminal events from the adapter.
- Default library callers to no persistence; permit in-memory events for evals
  and explicit redacted JSONL tracing for CLI/debugging.
- Store local traces under the configured cache directory only when requested;
  never write raw traces into the repository by default.
- Add tests with fake API-key-like values, cookies, authorization headers,
  prompt-injection text, and large payloads to prove redaction and size limits.
- Document event schema versioning and optional future OpenTelemetry mapping;
  do not add that dependency here.

Gate: a failed fake run can be diagnosed from events alone without raw user
content, and no tested secret marker appears in serialized output.

Rollback: select the null sink; the runner remains functional without tracing.

### RTM-4 — Establish evaluation-driven development

Scope:

- Add `agentic_internet/evaluation/` for dataset loading, deterministic
  assertions, trajectory replay, aggregation, and JSON/Markdown reports.
- Add `evals/datasets/`, `evals/fixtures/`, and `evals/README.md`. Use JSON or
  JSONL for the initial dataset format to avoid a YAML dependency. Give every
  case a stable ID, tags, and `as_of` date; keep immutable sanitized snapshots
  separate from live datasets.
- Create at least 12 seed cases across `research`,
  `technical_due_diligence`, and `market_intelligence`, including ambiguous
  input, missing tools, provider failure, timeout, max steps, and untrusted
  instructions embedded in retrieved content.
- Separate deterministic assertions (status, schema, allowed/forbidden tools,
  argument constraints, citation references to fixture evidence, no forbidden
  side effect) from rubric judgments (accuracy, completeness, evidence quality,
  clarity).
- Replay sanitized recorded model/tool responses for PR tests. Keep live model
  runs manual or scheduled, marked `integration`, with explicit case, step,
  token/cost, and time budgets. For stochastic live comparisons, use fixed
  sampling/provider-supported seeds where available, 3-5 repetitions, paired
  per-case results, and distributions rather than one average from one run.
- Compare single-agent and multi-agent configurations on identical cases.
  Keep model constant when measuring orchestration uplift; then evaluate model
  role assignments separately. Each experiment states a hypothesis, primary
  metric, guardrails, and budget, and changes one variable at a time.
- Write a run manifest with code/config/prompt/dataset/rubric identities and
  actual model/provider/fallback usage. Commit aggregate baseline summaries;
  retain raw redacted traces locally with bounded retention, not in git.
- Start any LLM judge in informational mode. Promote it to a blocking quality
  gate only after a documented human-agreement/calibration check.
- Convert every discovered production/live failure into a sanitized regression
  case before changing prompts, routing, or tools.

Gate: offline evals are repeatable without network or keys; two runs over the
same fixtures produce equivalent aggregate assertions. A sample report shows
quality, failures, latency, steps, tokens, and cost where available.

Rollback: remove the eval job from required CI while retaining unit tests;
runtime rollout is blocked if its baseline comparison is removed.

### RTM-5 — Migrate single-agent, research, and chat paths

Scope:

- Route `InternetAgent` and `ResearchAgent` through `AgentRunner` behind their
  existing public methods; expose the typed result through a new additive API
  rather than changing `run()`'s return type.
- Make chat reset/continuation explicit. The current `chat_history` list is not
  a conversation model; either pass SmolAgents memory intentionally with
  `reset=False` or document stateless turns. Test the chosen behavior.
- Move research depth prompts and output contracts into versioned prompt
  definitions without changing user-facing depth options.
- Add capability/output checks for research citations and unsupported depth.
- Update specialized agents to inherit the same runtime behavior instead of
  creating their own execution policy.

Gate: legacy return shapes and CLI output match RTM-0 characterization tests;
new typed API passes runtime tests; offline research evals do not regress.

Rollback: select the legacy backend for these facades. No signature changes are
required for rollback.

### RTM-6 — Migrate model and multi-model orchestration

Scope:

- Extract a lazy, configuration-driven model registry used by both single and
  multi-model paths. Preserve model aliases and provider-specific API handling.
- Replace hardcoded capability substring checks with explicit recipe/runtime
  capability policy and a documented fallback for unknown models.
- Adapt `MultiModelSerpAPISystem` to the runner. Prefer SmolAgents native
  `managed_agents` with `name`, `description`, and run summaries over the custom
  `AgentTool` when parity tests show equivalent behavior.
- Keep `UseCaseRecipe` as the declarative source for worker roles, tool bundles,
  limits, and output contracts; add prompt/recipe version fields. Compile
  `parallel_then_synthesize` into deterministic runner fan-out/join with bounded
  `max_workers`. For `coordinator_delegates`, expose only legal typed worker
  actions and enforce required-worker degradation, per-worker limits, attempts,
  and budgets in the runner rather than relying on prompt instructions.
- Build on the existing package split. Upstream Plan 004 already decomposed
  `multi_model_serpapi.py` into `agents/multi_model/` and kept the original
  module as a thin compatibility re-export:
  - `model_manager.py`
  - `schemas.py`
  - `context.py`
  - `tools.py`
  - `system.py`

  Put the model-registry adapter behind `model_manager.py`, runner integration
  in `system.py`, run-scoped context policy in `context.py`, and typed
  tool/worker outcomes in `tools.py`. Add no logic to the compatibility module.
  Keep it until a deliberate major-version migration. See the
  [completed split plan](../completed/2026-11-09-split-multi-model.md).
- Replace marker-only context compression with bounded, explicit context policy.
  Do not call it a checkpoint or summary unless content is actually preserved
  or summarized and tested.
- Run the RTM-4 single-vs-multi comparison before enabling new recipes or more
  workers. Record quality/latency/cost tradeoffs in the plan.

Gate: recipe construction, delegation, fallback, max steps, timeout, event
correlation, legacy JSON serialization, and offline outcome evals pass.
Original-path imports from `agentic_internet.agents.multi_model_serpapi` keep
object identity with `agentic_internet.agents.multi_model`
(`tests/test_multi_model_package.py`). New behavior lives in the owning
package modules, not in the compatibility shim.

Rollback: use the legacy multi-model facade and model registry. Keep new and
old paths isolated so rollback does not affect single-agent execution.

### RTM-7 — Converge legacy orchestration and lifecycle policy

Scope:

- Adapt `SearchOrchestrator` and `BasicAgent` to shared contracts rather than
  maintaining independent failure/concurrency policies.
- Decide from usage and eval evidence whether `SearchOrchestrator` remains a
  supported facade, becomes a recipe, or enters deprecation. Do not delete it
  in this plan.
- Define approval hooks for browser/code/MCP side effects and blocked/partial
  outcomes. Security-sensitive behavior changes require focused review.
- Document checkpoint/resume as out of scope unless a separate durable execution
  ADR is approved; event logs alone are not resumable checkpoints.

Gate: no legacy path silently bypasses the shared failure and event policy;
public behavior remains pinned by tests.

Rollback: retain legacy facade implementations while sharing only safe contract
utilities.

### RTM-8 — Release behind staged selection and update docs

Scope:

- Add a centralized runtime selection setting, defaulting to legacy during
  migration and allowing explicit opt-in to the new runner per phase.
- Switch defaults only after offline parity plus a reviewed live eval report.
  Keep a one-release rollback switch before considering legacy deletion.
- Build on what is already in place rather than redoing it. RTM-0 slice 3 added
  locked CI installs and SHA-pinned actions. Upstream Plan 005 pinned setup-uv
  v10.3.3 by full SHA with uv 0.13.7, upgraded LiteLLM to 1.108.3, and added a
  CI-pin regression test (`tests/test_ci_security.py`).
- Split CI into hermetic unit, deterministic trajectory, local-process
  integration, provider-contract replay, and opt-in/scheduled live eval lanes.
  Add package-build/CLI smoke checks and a Python 3.11 plus newest-supported
  version matrix after dependency compatibility is proven. Do not expose
  provider keys to untrusted PR code.
- Update architecture Mermaid, runtime configuration, tracing/eval instructions,
  failure policy, security classifications, migration guide, and quality scores
  with measured evidence.
- File follow-up beads for deferred durable execution, OpenTelemetry export,
  persistent memory, reflection loops, and legacy removal rather than expanding
  this plan.

Gate: full verification below passes, rollout/rollback instructions have been
 exercised with fake providers, and documentation matches the released path.

Rollback: set the centralized runtime selection back to `legacy`, disable live
 eval schedules, and revert only the failing phase. Preserve traces/eval reports
 for diagnosis.

## Verification

Baseline and final local gates:

```bash
uv sync --locked --dry-run --all-extras --dev
uv run --frozen ruff check agentic_internet tests
uv run --frozen ruff format --check agentic_internet tests
uv run --frozen mypy agentic_internet
uv run --frozen pytest -q
uv run --frozen pytest -q --cov=agentic_internet --cov-report=term:skip-covered
python3 .opencode/tools/golden_principles.py
```

Planned focused gates (paths/commands become valid in their respective phases):

```bash
uv run --frozen pytest -q tests/runtime tests/evaluation tests/test_internet_agent.py
uv run --frozen pytest -q -m "not integration"
uv run --frozen python -m agentic_internet.evaluation run --dataset evals/datasets/seed.json --replay
uv run --frozen python -m agentic_internet.evaluation compare --baseline <baseline-report> --candidate <candidate-report>
```

Do not use total coverage as the sole success metric. Require the specified
failure/lifecycle/eval behavior tests, and do not let total coverage fall below
the measured 51% baseline without an explicit explanation and issue.

## Stop-and-Report Conditions

Stop and request human review instead of improvising when:

- A required SmolAgents API differs from 1.21.2 or the adapter cannot express a
  terminal state without reimplementing the agent loop.
- A new external dependency, hosted service, persistent store, or public API
  break appears necessary.
- Safe cancellation requires killing threads/processes or changing browser,
  code execution, MCP, authentication, or sandbox trust boundaries.
- Live evals need unbudgeted provider spend, raw user data, or credentials in
  ordinary PR CI.
- Single-agent and multi-agent results cannot be compared fairly, or the judge
  has not been calibrated but a blocking quality decision depends on it.
- Characterization tests reveal that existing CLI/library consumers depend on
  error strings that cannot be preserved by the compatibility layer.

## Maintenance Notes

- Treat run/event/dataset schemas as versioned public contracts. Add migration
  tests before changing them.
- Keep prompt, recipe, model, and evaluator versions in every eval report so a
  result can be reproduced and compared.
- Mine sanitized failures into eval cases continuously; do not grow the dataset
  only with synthetic happy paths.
- Revisit model role assignments from measured task fit, latency, and cost,
  not hardcoded provider reputation.
- Keep deterministic safety and output validation in code even when research
  behavior moves into prompts.

## External Pattern References

Consulted through Exa on 2026-12-04:

- [SmolAgents agent reference](https://huggingface.co/docs/smolagents/en/reference/agents):
  native managed agents, callbacks, final-answer checks, full run results.
- [SmolAgents guided tour](https://huggingface.co/docs/smolagents/main/guided_tour):
  termination and final-answer validation behavior.
- [SmolAgents multi-agent example](https://huggingface.co/docs/smolagents/en/examples/multiagents):
  manager/managed-agent composition.
- [Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals):
  inspect traces and convert failures into repeatable evaluations.
- [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices):
  task-specific evals, deterministic and human/model grading, continuous
  evaluation, and evidence-driven decisions about multi-agent complexity.

## Progress Log

| Date | Update |
|------|--------|
| 2026-12-04 | Proposed a high-risk, staged migration based on repository evidence, 198 passing tests with 51% coverage, installed SmolAgents 1.21.2 API inspection, and Exa research. No source code changed. |
| 2026-12-04 | Incorporated parallel runtime/evaluation audits: per-run state isolation, enforceable recipe scheduling, reproducible manifests, hermetic fixtures, local MCP lifecycle coverage, and immutable CI dependencies. |
| 2026-12-04 | Jev review identified breadth as the main execution risk; limited the immediate slice to RTM-0 and required focused child plans for all later phases. |
| 2026-12-04 | RTM-0: drafted the ADR keeping SmolAgents behind a project-owned reliability layer; framework rewrite, multi-agent-first expansion, and status-quo patching recorded as rejected. Status proposed. |
| 2026-12-04 | RTM-0 slice 3: raised the SmolAgents floor to `smolagents[mcp]>=1.21.2` (only verified version; `uv.lock` requirement metadata only, no resolved versions changed), made CI install with `uv sync --locked`, pinned all workflow actions to full commit SHAs (checkout v4.4.0, setup-uv v5.4.2, setup-python v5.6.0, trufflehog v3.100.1 instead of `main`), and replaced deprecated Pydantic class `Config` with `ConfigDict` in settings (no behavior change; 198 tests pass with no deprecation warnings). |
| 2026-12-04 | RTM-0 slice 1: added fake-only characterization tests (`tests/test_internet_agent.py`, `tests/test_cli_characterization.py`, `tests/test_multi_model_characterization.py`) pinning InternetAgent construction (ToolCallingAgent gets no max_steps/planning; CodeAgent gets max_steps only), error-string returns, stateless chat turns, research shape/depth fallback, CLI exit 0 on error strings, `--output`, unforwarded `--workers`, recipe timeout/use-case passthrough, multi-model no-worker/timeout ("None" seconds) JSON errors, AgentTool failure-as-evidence, unenforced required workers, shared `current_task_context`, and keyless ModelManager. Known defects are tagged with their target phase; no source changed. |
| 2026-12-04 | RTM-0 slice 2: added hermetic test fixtures in `tests/conftest.py` (dotenv loading disabled and provider/MCP env vars cleared before the package import, import-time settings cache dir redirected to a temp dir, stdlib socket guard blocking non-loopback connections and DNS for non-`integration` tests, opt-in `fresh_settings`) plus real local stdio MCP lifecycle tests against `tests/fixtures/mcp_echo_server.py` (start, list, call, shutdown, no leaked process; ~1s, default lane). No source or dependency changes; `--strict-markers` enabled. Direct `Settings()` calls in tests still create `~/.cache/agentic_internet` (source fix deferred to RTM-1). |
| 2026-12-04 | RTM-0 integrated: slices 1-3 merged on `rtm-0/runtime-modernization`; combined suite 273 passed with zero deprecation warnings, Ruff, mypy, lock check, and golden principles clean. Follow-ups filed: ADR approval (agentic-internet-8xh), lazy Settings cache dir to remove the conftest `Path.home` patch (agentic-internet-0m2), CI uv version pin (agentic-internet-5d8), RTM-1 child plan (agentic-internet-0za). |
| 2026-12-04 | Evidence refresh after merging upstream PR #7 (stabilization baseline, plans 001–005) at `55566a7`. Re-verified every code citation in this roadmap and the ADR against the merged code. Citations now point to `agents/multi_model/{system,tools,context,model_manager}.py` and current `cli.py`/`internet_agent.py` lines. `InternetAgent` `max_steps`/`planning_interval` forwarding and `tools=[]` are marked fixed upstream. CI lockfile/uv pin and LiteLLM 1.108.3 are marked done; follow-up agentic-internet-5d8 is superseded by Plan 005. ModelManager duplication is marked partially addressed (Plan 002 exact aliases). These remain current: timeout message uses `timeout`, `wait_for(to_thread)`, string failures, silently skipped required workers, unforwarded `--workers`, and shared `current_task_context`. RTM-6 now builds on the Plan 004 package split instead of splitting the module. SmolAgents 1.21.2 API re-inspected. ADR status stays proposed and its decision is unchanged. Post-merge test count: recorded in the next row. Docs only. |
| 2026-12-04 | Post-merge reconciliation (`1404242`, integrated at `1e52135`). Characterization tests re-pinned: `tests/test_internet_agent.py` from slice 1 is now `tests/test_internet_agent_characterization.py` and asserts the PR #7 fixes (both agent types receive `max_steps` and `planning_interval`; `tools=[]` honored; one duplicate of an upstream test dropped and replaced by a `tools=None` test). Multi-model fakes retargeted to `agents/multi_model/system.py` with guards proving the patches apply; remaining defects keep their RTM-5/RTM-6 tags. Hermetic dotenv check moved from the re-export shim to `multi_model.system`; the flaky loopback test was root-caused to a macOS accept-queue overflow with `listen(1)` and unaccepted connections (reproduced without pytest) and fixed by draining connections. Gates: 325 passed + 1 opt-in skip (`master`: 250 + 1), 324 passed in the not-integration lane, 72% coverage (`master`: 65%), Ruff, ruff format, mypy (30 files), `uv lock --check`, locked dry-run, golden principles clean. |
| 2026-12-04 | PR #8 opened; first CI run passed (locked install, 325 passed + 1 skip). Its log showed the SHA-pinned trufflehog action still pulled `trufflehog:latest`, because the action's `version` input defaults to `latest`. Pinned the scanner image with `version: "3.100.1"` (tag verified on GHCR) so the scanner matches the pinned action. |
