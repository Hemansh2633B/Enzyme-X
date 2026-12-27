# Resource Budgeting (Sprint 6E, §23–24)

Every research session may carry a `research_budgets` row: CPU/GPU
budget, max wall time, storage, max tasks, max LLM calls, max
literature requests, max retries. Enforcement points:

- `IterationManager.check_budget` — evaluated *before* an iteration
  starts; violations refuse execution with recorded reasons.
- `research/hpc_tasks.submit_cycle_workload` — budget-checks planned
  task counts before submitting anything to the HPC scheduler.
- Orchestrator LLM-call counting (existing `llm_calls_start` stats)
  feeds consumption records.

Consumption is recorded (`consumed` JSON: tasks, llm_calls, …) as work
completes; `research loop status` shows limits vs consumed. Operators
can pause (`research loop pause`) or cancel at any time — expensive
iterations are always interruptible, and structural prediction is
never launched unless a task's justification + cost tier demand it
(§24 ordering in cycle.prioritise_computation).

Estimated cost (relative units) and measured cost (job runtimes,
consumption counters) are stored separately and never conflated.
