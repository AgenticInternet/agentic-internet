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
roadmap. It becomes **accepted** when a maintainer approves it and the RTM-0
characterization tests land. Until then, it constrains planning only; no runtime
code changes because of it.

## Context

Agentic Internet grew from experiments into several execution paths that share
SmolAgents but not lifecycle semantics. As of commit `bb2dcd0`:

- **Run limits differ by agent type.** `InternetAgent` stores `max_iterations`
  and `planning_enabled`, but the default `ToolCallingAgent` receives neither
  ([internet_agent.py:93-119](../../agentic_internet/agents/internet_agent.py#L93-L119)).
- **Failures are encoded as ordinary strings.** Agent and worker exceptions are
  returned as text
  ([internet_agent.py:156-184](../../agentic_internet/agents/internet_agent.py#L156-L184),
  [basic_agent.py:65-66](../../agentic_internet/agents/basic_agent.py#L65-L66),
  [multi_model_serpapi.py:806-814](../../agentic_internet/agents/multi_model_serpapi.py#L806-L814)),
  so callers, the CLI, and coordinating agents cannot tell success from failure.
- **Timeouts do not stop work.** The multi-model workflow wraps a synchronous run
  in `asyncio.wait_for(asyncio.to_thread(...))`; cancelling the await leaves the
  thread running
  ([multi_model_serpapi.py:1337-1363](../../agentic_internet/agents/multi_model_serpapi.py#L1337-L1363)).
- **Declared controls are not enforced.** Required workers can be silently
  skipped
  ([multi_model_serpapi.py:1049-1051](../../agentic_internet/agents/multi_model_serpapi.py#L1049-L1051),
  [multi_model_serpapi.py:1239-1243](../../agentic_internet/agents/multi_model_serpapi.py#L1239-L1243)),
  and the CLI accepts `--workers` but never forwards it
  ([cli.py:158-203](../../agentic_internet/cli.py#L158-L203)).
- **Model resolution is duplicated.** `ModelManager` keeps its own catalog and
  role mapping alongside settings and `initialize_model()`
  ([multi_model_serpapi.py:38-192](../../agentic_internet/agents/multi_model_serpapi.py#L38-L192),
  [model_utils.py:66-128](../../agentic_internet/utils/model_utils.py#L66-L128)).
- **Run state is shared.** Tools mutate the orchestrator's current-run context,
  which each new run overwrites
  ([multi_model_serpapi.py:1217-1219](../../agentic_internet/agents/multi_model_serpapi.py#L1217-L1219)).
- **There is no evaluation harness.** Tests pin wiring with fakes; no versioned
  outcome datasets, trajectory replay, or single- versus multi-agent comparison
  exist.

The baseline is otherwise healthy: 198 tests pass, Ruff and mypy are clean, and
`uv.lock` resolves SmolAgents **1.21.2**, although
[pyproject.toml](../../pyproject.toml#L8) allows `smolagents>=0.1.0`.

Inspection of the installed 1.21.2 API shows that most missing reliability
features already exist in SmolAgents and are simply unused here:
`max_steps`, `planning_interval`, `step_callbacks`, `final_answer_checks`,
`managed_agents` (with `name`/`description`/`provide_run_summary`),
`return_full_result`, and `RunResult` carrying `output`, `state`
(`success` | `max_steps_error`), `messages`, `token_usage`, and `timing`.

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
    Code Mode, MCP integration, and the public import surface at once. There are
    no characterization tests yet to prove parity, making regressions likely to
    go unnoticed.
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
