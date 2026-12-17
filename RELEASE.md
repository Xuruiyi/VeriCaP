# Release Scope & Upstream Attribution

This repository contains the public VeriCaP source code, unit tests, documentation, and offline-verifiable simulation confirmation results corresponding to the [VeriCaP project website](https://xuruiyi.github.io/VeriCaP/).

## Included Artifacts

- **Core framework (`src/cap_harness/`)**: Public RGB-D execution harness, tool-frame calibration, three-valued public relation checks, independent physics replay evaluator, and paired skill-validation utilities.
- **Offline verifiable results (`results/`)**: Per-slot CSV ledgers, program SHA-256 manifests, frozen open programs, and `results/recount.py` for zero-GPU integrity verification across the familiar paired study (`results/familiar/`, 47/50 = 94%) and the three-panel confirmation (`results/cdef7db/`, Unseen Task 47/50 = 94%, Cross-Benchmark 45/50 = 90%).
- **Pinned dependencies (`.gitmodules`, `configs/dependency-lock.json`)**: Six external third-party repositories pinned as Git submodules under `third_party/`.

Full raw trajectory recordings, simulator checkpoints, and multi-camera raw archives are omitted to keep the repository lightweight; curated multi-view rollout videos for all 15 tasks are available on the [project website](https://xuruiyi.github.io/VeriCaP/#demos).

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
