# Release Scope & Upstream Attribution

This repository contains the public VeriCaP source code, unit tests, documentation, and offline-verifiable simulation evaluation records corresponding to the [VeriCaP project website](https://xuruiyi.github.io/VeriCaP/).

## Included Artifacts

- **Core framework & LIBERO-40 skill library (`src/cap_harness/`)**: Public RGB-D execution harness, tool-frame calibration, three-valued public relation checks, independent physics replay evaluator (`common_replay.py`, `evaluators/libero40.py`, `evaluators/bddl_declarations.py`), generalized arm/embodiment capability abstractions (`arm_spec.py`, `robosuite/codec.py`), paired skill-validation and transfer utilities, the unified frozen 40-task LIBERO skill modules (`src/cap_harness/vericap/libero40/`), and the instruction-driven verifiable program architecture (`src/cap_harness/vericap/programs/`).
- **Offline verifiable results (`results/`)**
  - [LIBERO-Pro formal evaluation](results/formal/README.md) reached **97.3%** on the first 367 completed trials. This interim result includes retests after policy updates.
  - **LIBERO 40-Task Acceptance (`results/libero40/`)**: All 40 task definitions, 800 formal `r01` acceptance slots (**796 / 800 = 99.5%**, 40/40 tasks qualified, 0 formal protection breaches), 13 validation panels (pre-freeze admission gate **398 / 400**), full historical protection breach & development interruption ledgers, single-variable `+13 mm` transfer evidence (`transfer.json`), and standalone zero-GPU verifier `results/libero40/recount.py`.
  - **Three-Panel & Paired Confirmation (`results/familiar/`, `results/cdef7db/`)**: Per-slot CSV ledgers, program SHA-256 manifests, frozen open programs, and unified root verifier `results/recount.py` covering Pos Familiar Paired (`47/50 = 94%`), Unseen Task First-Shot (`47/50 = 94%`), and Cross-Benchmark Robosuite (`45/50 = 90%`).
- **Execution, freeze & diagnostic scripts (`scripts/`)**: Reproducible entrypoints for LIBERO-40 execution, layout deduplication, dependency auditing, unified freezing, paired transfer verification, contact-control panels, instruction-driven program pilots, cross-engine/cross-embodiment calibration (`vericap_calibrate_v5.py`, `vericap_migrate_v5.py`), and passive physics contact benches.
- **Unit & contract test suite (`tests/`)**: Includes 146 dedicated LIBERO-40 tests (`tests/test_libero40_*.py`), 17 contact-control panel tests (`tests/test_contact_panel.py`), and instruction-driven program, evaluator, recovery, and cross-platform contract tests (`tests/test_stage5_*.py`, `tests/test_vericap_programs.py`, `tests/test_arm_spec.py`, `tests/test_relation_solver.py`).
- **Pinned dependencies (`.gitmodules`, `configs/dependency-lock.json`)**: Six external third-party repositories pinned as Git submodules under `third_party/`.

The [video gallery](https://xuruiyi.github.io/VeriCaP/#videos) hosts external and wrist recordings for all 367 reported LIBERO-Pro trials and selected recordings from earlier studies. Private layouts, raw execution logs and workstation settings stay outside the release.

## Upstream Attribution

VeriCaP derives from [NVlabs/ASPIRE v1.0](https://github.com/NVlabs/ASPIRE/tree/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7). See [LICENSE](LICENSE), [NOTICE](NOTICE), and [UPSTREAM_CHANGES.md](UPSTREAM_CHANGES.md) for license terms and modified upstream paths.

```bibtex
@article{lu2026aspire,
  title   = {ASPIRE: Agentic /Skills Discovery for Robotics},
  author  = {Runyu Lu and Yubo Wu and Ethan Kou and Haotian Lin and Letian Fu and Wenli Xiao and
             Ajay Mandlekar and Yinzhen Xu and Guanya Shi and Ken Goldberg and
             Ang Chen and Mosharaf Chowdhury and Jan Kautz and Yuke Zhu and Linxi "Jim" Fan and Guanzhi Wang},
  year    = {2026},
  journal = {arXiv preprint arXiv:2607.00272},
  url     = {https://arxiv.org/abs/2607.00272}
}
```
