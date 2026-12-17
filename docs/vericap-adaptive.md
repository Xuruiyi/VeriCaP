# VeriCaP Verification & Paired Evaluation

VeriCaP separates frozen policy execution from independent physical verification and single-skill validation.

## 1. Execution & Replay Boundary

- **Public observations only**: Programs consume only public RGB-D frames, camera intrinsics/extrinsics, robot proprioception, and public API primitives (`localize_candidates`, `vericap_check`, `AttachmentHandoff`, calibrated tool frames). Static linting enforces zero access to simulator ground-truth poses or evaluator state.
- **Frozen 20 Hz execution**: Once developed and frozen, policies run deterministically at 20 Hz with zero in-loop LLM calls while logging every issued control vector.
- **Independent physics replay**: An isolated evaluator resets the simulator to the exact initial state $s_0$, replays the recorded control sequence, and checks:
  1. **Goal stability**: Native goal satisfied at stop and held for +10 settling ticks.
  2. **Object placement**: Clean gripper release and verified physical support.
  3. **Protection**: Continuous preservation of required relations (e.g., nested bowls or undisturbed distractors) throughout the trajectory.

## 2. Shared Skill Validation (Paired Same-Seed Gating)

To validate whether a revised skill improves reliability without regressing solved layouts, baseline and candidate policies are evaluated on identical initial states and control prefixes (`scripts/vericap_familiar_dual.py`):

- **Skill activation**: Verify the candidate actually triggered and diverged in the issued control sequence (`difference_from_a`, `first_changed_tick`).
- **Task outcomes**: Measure both rescued baseline failures and retained baseline successes across the full downstream suffix before admitting a skill update.

See [results/familiar/README.md](../results/familiar/README.md) and run `python3 results/recount.py` to inspect and verify the paired evaluation tables offline.
