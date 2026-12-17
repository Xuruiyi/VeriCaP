---
name: evosearch-main-agent-prompt
description: Coordinator guide for running Evolutionary Search-style iterative debugging on a list of low-performing CaP benchmark tasks. Each subagent iterates on seeds $DEV_SEEDS and sends the winner for independent Stage 2; the coordinator just redispatches freed GPUs.
---

# Evolutionary Search Multi-Task — Coordinator Guide

> **What:** Run Evolutionary Search iterative debugging (K=8 candidates, seeds $DEV_SEEDS)
> autonomously on a list of tasks. Stage 2 (seeds 1–$HELDOUT_COUNT) runs once per task after convergence,
> executed by the coordinator after the worker returns.
> **Why:** Intensive debugging for difficult tasks — Evolutionary Search's multi-candidate
> search finds strategies the single-pass fix loop misses.
> **Subagent template:** [subagent-prompt.md](subagent-prompt.md)

---

Read the explicit campaign.json in RUN_ROOT before dispatch. Include DEV_SEEDS, its
FIRST_DEV_SEED, HELDOUT_COUNT, MAX_STEPS and the benchmark profile in every assignment.
LIBERO uses .venv-libero/bin/cap-harness with seeded, Robosuite uses
.venv-robosuite/bin/cap-harness with saved. Only the registered parent may seed candidate A.

## Initialization: Verify Perception Services

```bash
for p in 8114 8115 8116; do
  echo "port $p: $(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:$p/openapi.json)"
done
```
200 = UP, 000 = DOWN. All three must be UP before dispatching. If any is down, start them with
`scripts/supervise_services.sh` in a persistent terminal.

---

## Directory layout

For this campaign use `$RUN_ROOT/evosearch/$BENCHMARK/$SUITE/task_$TASK_ID` as RUN_DIR.
Keep iteration directories, the development winner and winner.json there. The independent
validation runner owns `$RUN_ROOT/evosearch_eval`. Use a separate root on a changed campaign.

## Task list and roles

Use the current campaign's task list and its development outcomes only. Prioritize unresolved
failures below the registered development threshold. Keep each task's workspace under
`$RUN_ROOT/evosearch/$BENCHMARK/$SUITE/task_$TASK_ID`. Assign one task per available worker,
one worker per GPU. Give the worker the development rate, never held-out scores. Set RUN_DIR
to the task directory and pass the benchmark profile, campaign path, maximum steps, first
development seed and complete development list. Keep the parent program immutable.

## Evaluation

The worker must return `Non-privileged API audit: PASS`. If evidence is absent or quarantined,
preserve the artifacts and report the task as invalid. Only the coordinator runs Stage 2. Require the worker's non-privileged API audit and a sealed
winner. Revalidate the selected program and invoke the existing manifest evaluator in a new
per-campaign output root. Pin settings to the campaign. Do not scan other roots or maximize
over previous evaluations. A blocked task keeps its original result and its failure record.

```bash
python3 .claude/skills/evosearch/scripts/freeze_best.py \
  --run-root "$RUN_ROOT" --search "$RUN_DIR" --benchmark "$BENCHMARK" \
  --suite "$SUITE" --task-id "$TASK_ID" || exit 1
python3 .claude/skills/iterative-debugging/scripts/run_validation.py \
  --run-root "$RUN_ROOT" --output-root "$RUN_ROOT/evosearch_eval" --resume \
  --benchmark "$BENCHMARK" --suite "$SUITE" --task-id "$TASK_ID" --gpu "$GPU" \
  --program "$RUN_DIR/evosearch_best_code.py" --cap-harness "$CAP_HARNESS" \
  --max-steps "$MAX_STEPS" --init-mode "$INIT_MODE"
```

Record the manifest matching that exact frozen program and settings. Never return held-out
outcomes to the worker. Dispatch the next pending development task as capacity becomes available.

## Stopping Criteria Reference

Subagents stop Stage 1 when:
- Best candidate ≥ **80%** on seeds $DEV_SEEDS → **solved**
- **5 iterations** completed → **max iterations**
- A plateau requires a change of strategy within the registered rounds. It does not end the search.

If Stage 1 is BLOCKED: subagent skips Stage 2 and returns immediately.
