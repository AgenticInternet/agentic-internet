---
title: "Keep SmolAgents behind a project-owned reliability layer"
status: proposed
date: 2026-12-04
deciders: maintainers (pending review)
roadmap: ../exec-plans/active/2026-12-04-evaluation-driven-agent-runtime.md
phase: RTM-0
---

# ADR: Keep SmolAgents Behind a Project-Owned Reliability Layer

## Status

**Proposed.** Drafted as part of RTM-0 of the
[Evaluation-Driven Agent Runtime Modernization](../exec-plans/active/2026-12-04-evaluation-driven-agent-runtime.md)
roadmap. It becomes **accepted** when a maintainer approves it (tracked as
`agentic-internet-8xh`). The RTM-0 characterization tests it called for have
landed and were re-pinned after the PR #7 merge: behavior PR #7 fixed is now
pinned as fixed, and defects that remain keep their RTM phase tags. Until
acceptance, it constrains planning only; no runtime code changes because of it.

> **Context refreshed (2026-12-04)** after merging upstream PR #7
> (stabilization baseline, upstream plans 001–005) at merge commit `55566a7`.
> Code citations now point at the merged code. Defects that PR #7 fixed are
> recorded as fixed rather than as current evidence. The Decision, the rejected
> alternatives, and the proposed status are unchanged.

## Context

Agentic Internet grew from experiments into several execution paths that share
SmolAgents but not lifecycle semantics. This ADR was first drafted against
commit `bb2dcd0`. The evidence below was re-verified at merge commit `55566a7`.

Upstream PR #7 fixed several local contracts with targeted patches:

- `InternetAgent` now passes `max_steps` and `planning_interval` to both
  `ToolCallingAgent` and `CodeAgent`, and an explicit `tools=[]` stays empty
  ([internet_agent.py:66](../../agentic_internet/agents/internet_agent.py#L66),
  [internet_agent.py:93-126](../../agentic_internet/agents/internet_agent.py#L93-L126)).
- Upstream Plan 004 split the 1,387-line `multi_model_serpapi.py`; it is now
  a compatibility re-export of the `agents/multi_model/` package
  ([multi_model_serpapi.py](../../agentic_internet/agents/multi_model_serpapi.py)).
- `ModelManager` resolves explicit central aliases exactly.
- LiteLLM is upgraded to 1.108.3, and CI pins setup-uv v10.3.3 by SHA with uv
  0.13.7.

PR #7 explicitly left execution lifecycle, cancellation, concurrent-execution
safety, provider timeout policy, and model-registry consolidation as follow-ups
([CODEBASE_STATUS.md](../CODEBASE_STATUS.md#L28-L33),
[PLANS.md](../PLANS.md#L38)). As of `55566a7`, these problems remain:

- **Run limits are not policy-driven across paths.** `InternetAgent` is now
  consistent (fixed upstream in PR #7). Multi-model workers still ignore recipe
  limits: `CodeAgent` workers get a hardcoded `max_steps=20`, and
  `ToolCallingAgent` workers get the SmolAgents default
  ([system.py:210-233](../../agentic_internet/agents/multi_model/system.py#L210-L233)).
  On the SmolAgents-backed paths, reaching max steps still returns an ordinary
  answer rather than a distinct state, because `return_full_result` is unused.
- **Failures are encoded as ordinary strings.** Agent and worker exceptions are
  returned as text
  ([internet_agent.py:177-191](../../agentic_internet/agents/internet_agent.py#L177-L191),
  [basic_agent.py:65-66](../../agentic_internet/agents/basic_agent.py#L65-L66),
  [multi_model/tools.py:433-441](../../agentic_internet/agents/multi_model/tools.py#L433-L441)),
  so callers, the CLI, and coordinating agents cannot tell success from failure.
- **Timeouts do not stop work.** The multi-model workflow wraps a synchronous run
  in `asyncio.wait_for(asyncio.to_thread(...))`; cancelling the await leaves the
  thread running. The timeout message also interpolates `timeout` rather than
  `effective_timeout`, so it reports `None` when a caller passes no timeout
  and the recipe default applies
  ([system.py:423-446](../../agentic_internet/agents/multi_model/system.py#L423-L446)).
- **Declared controls are not enforced.** Workers declared `required` can be
  skipped with only a log message
  ([use_cases.py:21](../../agentic_internet/agents/use_cases.py#L21),
  [system.py:136-138](../../agentic_internet/agents/multi_model/system.py#L136-L138),
  [system.py:246-247](../../agentic_internet/agents/multi_model/system.py#L246-L247),
  [system.py:326-330](../../agentic_internet/agents/multi_model/system.py#L326-L330)).
  The `multi` CLI command accepts `--workers` but never forwards it
  ([cli.py:184-229](../../agentic_internet/cli.py#L184-L229)).
- **Model resolution is still split.** Upstream Plan 002 made `ModelManager`
  resolve explicit central aliases first
  ([model_manager.py:79-92](../../agentic_internet/agents/multi_model/model_manager.py#L79-L92)).
  `ModelManager` still eagerly builds its own hardcoded model suite and keeps
  legacy name and role mappings with fallback
  ([model_manager.py:19-72](../../agentic_internet/agents/multi_model/model_manager.py#L19-L72),
  [model_manager.py:94-186](../../agentic_internet/agents/multi_model/model_manager.py#L94-L186)).
  These sit alongside the settings catalog and `initialize_model()`
  ([model_utils.py:66-128](../../agentic_internet/utils/model_utils.py#L66-L128)).
- **Run state is shared.** Search tools hold a back-reference to the system
  and mutate its current-run context, which each new run overwrites
  ([multi_model/tools.py:86-107](../../agentic_internet/agents/multi_model/tools.py#L86-L107),
  [system.py:304-306](../../agentic_internet/agents/multi_model/system.py#L304-L306)).
- **There is no evaluation harness.** Tests pin wiring with fakes; no versioned
  outcome datasets, trajectory replay, or single- versus multi-agent comparison
  exist.

The baseline is otherwise healthy. At `bb2dcd0`, 198 tests passed and Ruff and
mypy were clean. The post-merge test count is recorded in the roadmap's
Progress Log. RTM-0 raised the floor to `smolagents[mcp]>=1.21.2`
([pyproject.toml](../../pyproject.toml#L12)), and CI installs from the lockfile
([ci.yml](../../.github/workflows/ci.yml#L26-L27)). `uv.lock` still resolves
SmolAgents **1.21.2** ([uv.lock](../../uv.lock#L2996-L2997)). PR #7 changed only
LiteLLM among direct dependencies.

Inspection of the installed 1.21.2 API (re-checked after the merge) shows that
most missing reliability features already exist in SmolAgents. Since PR #7,
`InternetAgent` uses `max_steps` and `planning_interval`, but multi-model
workers still do not take their limits from recipes. These features remain
unused here:

- `step_callbacks`
- `final_answer_checks`
- `managed_agents` (with `name`/`description`/`provide_run_summary`)
- `return_full_result`
- `RunResult`, which carries `output`, `state` (`success` |
  `max_steps_error`), `messages`, `token_usage`, and `timing`

The problem is therefore **inconsistent use of the framework and absent
project-level contracts**, not a missing framework capability.

## Decision

1. **Keep SmolAgents as the agent execution engine.** Its ReAct loop,
   `ToolCallingAgent`, `CodeAgent`, model adapters, and `Tool` protocol remain the
   data plane. The project does not build a second agent loop.

2. **Add a thin, project-owned reliability layer (control plane)** under a new
   `agentic_internet/runtime/` package. It owns:
   - typed contracts: `RunRequest`, `RuntimePolicy`, `RunResult`, `WorkerResult`,
     `RunEvent`, `RunContext`, and `RunManifest`;
   - terminal states: success, partial/max steps, degraded, failed, timed out,
     cancelled, and blocked/approval-required;
   - budgets, deadlines, cooperative cancellation, and transient-only retries;
   - explicit fallback recording (requested versus effective provider/model);
   - deterministic enforcement of recipe controls (required workers, per-worker
     limits, `max_workers`);
   - per-run and per-attempt state isolation;
   - redacted, schema-versioned structured events.

3. **Draw the boundary between deterministic and probabilistic responsibilities.**

   | Control plane (typed Python, deterministic) | Data plane (SmolAgents + prompts, probabilistic) |
   |---|---|
   | Lifecycle, terminal status, exit codes | Research judgment and source selection |
   | Budgets, deadlines, cancellation, retries | Tool choice within permitted tools |
   | Output-contract validation | Synthesis and writing |
   | Security, approvals, redaction | Delegation among legal worker actions |
   | Concurrency and required-worker enforcement | Planning content |

4. **Confine SmolAgents run-lifecycle APIs to an adapter.** Only
   `runtime/smolagents_adapter.py` consumes `RunResult`, `step_callbacks`,
   `final_answer_checks`, and `managed_agents`. Agents, tools, and the CLI depend
   on project contracts. The `smolagents.Tool` subclassing used by existing tools
   stays as-is; it is the tool contract, not run-lifecycle coupling.

5. **Preserve compatibility through a strangler migration.**
   - Public imports in [`agentic_internet/__init__.py`](../../agentic_internet/__init__.py)
     and existing CLI commands keep working.
   - `InternetAgent.run() -> str`, research dictionaries, search dictionaries, and
     multi-model JSON output are produced from `RunResult` by explicit legacy
     serializers. Typed results are exposed through new, additive APIs.
   - The new runtime is opt-in behind one centralized setting that defaults to
     the legacy path until parity tests and evaluation baselines pass.
   - Any behavior change — for example, nonzero CLI exit codes for failed runs —
     is documented here or in a successor ADR and enabled only at the rollout
     boundary.
   - Legacy classes are not deleted under this decision; removal requires a
     separate deprecation decision.

6. **Pin the tested framework version.** Raise the SmolAgents floor to the
   oldest version verified to provide the APIs above (currently verified against
   1.21.2) and install from the lockfile in CI. SmolAgents upgrades become
   intentional changes gated by adapter contract tests.

## Alternatives Considered

### A. Rewrite on another agent framework — **Rejected**

Replace SmolAgents with a different orchestration framework or durable-execution
engine, or write a bespoke agent loop.

- **Why it is attractive:** some frameworks ship graph orchestration,
  checkpointing, or tracing integrations out of the box.
- **Why it is rejected:**
  - The diagnosed failures are project-level: unused framework features, missing
    contracts, string-encoded errors, and shared state. A new framework would
    not fix them; the same contracts would still need to be written.
  - SmolAgents 1.21.2 already provides the needed hooks (step callbacks, full
    run results, final-answer checks, managed agents, planning intervals).
  - A rewrite touches every agent, the CLI, all tools built on `smolagents.Tool`,
    Code Mode, MCP integration, and the public import surface at once. The
    characterization and regression tests from RTM-0 and PR #7 pin the current
    paths. A rewrite would replace all of those paths at once, so every one of
    them would need new parity evidence before any could ship.
  - It adds a new core dependency, which
    [AGENTS.md](../../AGENTS.md) treats as an ask-for-help trigger, and it
    conflicts with the no-big-bang-rewrite constraint in the roadmap.
  - It loses existing integrations whose behavior is documented and tested, such
    as `CodeAgent` executors and MCP tool collections.
- **Revisit when:** the adapter cannot express a required terminal state without
  re-implementing the agent loop; SmolAgents is abandoned or its license changes;
  or durable, resumable execution becomes a product requirement that a separate
  ADR approves.

### B. Expand multi-agent orchestration first — **Rejected**

Make the problem "more agents": add worker roles, recipes, hierarchical
coordinators, reflection loops, or persistent memory before fixing the runtime.

- **Why it is attractive:** specialized workers look like a natural fit for
  research, commerce, local, and academic sub-tasks, and the recipe catalog
  already models K workers.
- **Why it is rejected:**
  - There is no evidence of uplift. No single-agent baseline or paired
    evaluation exists, so it cannot be shown that existing recipes outperform one
    well-instrumented agent on quality, latency, or cost.
  - More workers multiply today's defects: unenforced required workers, unused
    `max_workers`, worker failures returned as evidence, abandoned threads after
    timeout, and shared mutable run state.
  - Each worker adds provider calls and cost that the project cannot yet
    attribute, conflicting with the product principle that provider cost and
    usage must not be hidden
    ([PRODUCT_SENSE.md](../PRODUCT_SENSE.md#L15-L20)).
  - Multi-agent handoffs add sources of nondeterminism that require trajectory
    evaluation to manage, and that evaluation does not exist yet.
- **Revisit when:** RTM-4 baselines show a recipe produces measurable, repeated
  uplift over a same-model single-agent configuration within agreed latency and
  cost guardrails. Expansion then proceeds recipe by recipe.

### C. Keep the status quo with targeted fixes — **Rejected**

Patch individual bugs (pass `max_steps`, fix the timeout message, forward
`--workers`) without a shared layer.

- **Why it is attractive:** smallest immediate change.
- **Why it is rejected:** each path would keep its own failure, timeout, and
  retry semantics, so fixes would drift again and stay unobservable. The
  individual fixes are still valuable and will be delivered as part of the
  layer's characterization and migration phases.
- **Evidence since drafting:** upstream PR #7 applied targeted fixes. It made
  `InternetAgent` forward `max_steps` and planning and fixed several local
  contracts. Lifecycle semantics stayed out of scope. String-encoded failures,
  the non-stopping timeout and its message, unenforced required workers, the
  unforwarded `--workers` option, and shared run state all remain. Upstream
  lists lifecycle and cancellation as follow-ups that need design
  ([CODEBASE_STATUS.md](../CODEBASE_STATUS.md#L28-L33)).

## Consequences

### Positive

- One run contract and failure model across single-agent, Code Mode, and
  recipe-based execution.
- Automation can rely on typed status and exit codes instead of parsing strings.
- Reliability features come mostly from existing, maintained SmolAgents hooks.
- Structured events and manifests make runs reproducible, auditable, and usable
  as evaluation inputs.
- Framework upgrades, or a future replacement, are confined to one adapter.
- Multi-agent investment becomes evidence-driven.

### Negative and costs

- A new `runtime/` layer and contracts to maintain, plus legacy serializers for
  the duration of the migration.
- Two execution paths coexist until rollout completes, increasing test surface.
- Cooperative cancellation stops only between steps and at tool deadlines.
  `asyncio.to_thread()` cannot forcibly stop running Python or an in-flight
  provider call; hard stops for untrusted code require a separately reviewed
  process or container boundary.
- Tighter SmolAgents version pinning requires deliberate upgrade work.
- Recipe expansion is deliberately slowed until evaluations exist.

### Neutral

- Prompt-defined behavior stays prompt-defined; this decision does not move
  research judgment into code.
- Security posture is unchanged: URL validation, code execution limits, MCP trust
  settings, browser side-effect controls, and secret redaction remain
  deterministic and are not relaxed.

## Compliance and Verification

This decision is followed when:

- No module outside `agentic_internet/runtime/` consumes SmolAgents run-lifecycle
  APIs (`RunResult`, `step_callbacks`, `final_answer_checks`,
  `managed_agents`) once RTM-2 lands.
- Characterization tests from RTM-0 pin legacy return shapes and CLI behavior,
  and they continue to pass with the legacy and new backends.
- New execution paths return `RunResult` internally, and max-steps exhaustion is
  never reported as success.
- CI installs from the lockfile, and SmolAgents upgrades pass adapter contract
  tests before merge.
- No new recipe or worker role merges without a paired single- versus
  multi-agent evaluation report.

## References

- Roadmap: [Evaluation-Driven Agent Runtime Modernization](../exec-plans/active/2026-12-04-evaluation-driven-agent-runtime.md)
- Architecture: [ARCHITECTURE.md](../ARCHITECTURE.md), [DESIGN.md](../DESIGN.md),
  [RELIABILITY.md](../RELIABILITY.md), [SECURITY.md](../SECURITY.md)
- [SmolAgents agent reference](https://huggingface.co/docs/smolagents/en/reference/agents)
- [SmolAgents guided tour](https://huggingface.co/docs/smolagents/main/guided_tour)
- [SmolAgents multi-agent example](https://huggingface.co/docs/smolagents/en/examples/multiagents)
- [Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals)
- [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
