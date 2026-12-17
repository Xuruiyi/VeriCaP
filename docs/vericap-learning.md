# VeriCaP Program Development & Candidate Freezing

This document summarizes the authoring, isolation, and freezing workflow used to build verifiable Code-as-Policies programs in simulation.

## Authoring & Isolation

- **Public-only authoring context**: During program development (`scripts/vericap_learning_actor.py`, `scripts/vericap_cold_start.py`), an LLM code author receives only the task instruction, public RGB-D observations, robot state, reusable skills, and exported public failure traces.
- **Static contract check**: Candidate programs pass offline static lint checks (`scripts/vericap_cold_start.py --check`) verifying public API signatures and enforcing the privilege boundary before execution.
- **Candidate lineage (`src/cap_harness/vericap/learning.py`)**: Tracks candidate parent programs, hypotheses, development scores, and control divergence so identical or non-improving edits are filtered before confirmation.

## Freezing & Confirmation

1. Lock the task list, held-out seeds, tool-frame calibration profile, and frozen policy SHA-256 digests in a confirmation manifest.
2. Execute each frozen policy once per held-out layout at 20 Hz with zero in-loop LLM queries.
3. Replay all recorded control sequences in an isolated verification process to produce per-slot verdicts (`results/README.md`).
