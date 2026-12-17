# VeriCaP

**Verifiable Code as Policies for Reliable Robotic Manipulation**

[![Project Website](https://img.shields.io/badge/Project-Website-008e89?style=flat-square)](https://xuruiyi.github.io/VeriCaP/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

VeriCaP turns synthesized robot programs into physically verifiable policies. Built on top of [NVIDIA ASPIRE](https://github.com/NVlabs/ASPIRE), VeriCaP separates **program development** (authoring code from public RGB-D observations, robot state, prior skills, and failure traces), **frozen 20 Hz execution** (recording exact issued controls with zero in-loop LLM calls), **independent physics replay** (verifying goal stability at stop and +10 steps, object release and support, and continuous protection of required relations), and **shared skill validation** (comparing single-skill revisions from the same start and prefix).

Visit the interactive project website for architecture diagrams, paired same-seed rescue comparisons, and synchronized multi-camera rollout videos across all 15 tasks:
**https://xuruiyi.github.io/VeriCaP/**

---

## Evaluation Summary

Every score below is an independent replay-verified physical pass rate across 50 held-out layouts per panel (5 tasks × 10 layouts, public RGB-D observations only, zero in-episode LLM queries):

| Evaluation Panel | Independent Pass Rate | Layouts | Details |
| --- | ---: | ---: | --- |
| **Pos (Familiar)** | **94%** | 47 / 50 | Familiar LIBERO-Pro tasks under novel object positions ([paired breakdown](results/familiar/README.md)) |
| **Task (Unseen)** | **94%** | 47 / 50 | First-shot open authoring on 5 newly composed LIBERO tasks ([panel breakdown](results/cdef7db/README.md)) |
| **Cross-Benchmark** | **90%** | 45 / 50 | Multi-task transfer to 5 Robosuite tasks including bimanual handover ([panel breakdown](results/cdef7db/README.md)) |

---

## Quick Start

### 1. Offline Result Verification (No GPU Required)

Verify the archived per-slot evaluation tables, program SHA-256 manifests, and independent pass-rate summaries with Python 3.10+:

```bash
git clone https://github.com/Xuruiyi/VeriCaP.git
cd VeriCaP
python3 results/recount.py
```

### 2. Simulation Environments

Before running simulation rollouts or replay verification, configure your environment and desired benchmark backend:

- [Environment Setup](docs/environments.md) · [Host Setup](docs/host-setup.md)
- [LIBERO-Pro Setup](docs/libero-pro.md) · [Robosuite Setup](docs/robosuite.md) · [BEHAVIOR-1K Setup](docs/behavior.md)
- [API Reference](docs/api-reference.md) · [Verification & Paired Evaluation](docs/vericap-adaptive.md) · [Program Learning & Freezing](docs/vericap-learning.md)

---

## Repository Structure

```text
VeriCaP/
├── src/cap_harness/      # Core VeriCaP runtime, tool calibration, adapters, and independent replay verifier
├── configs/              # Environment, validation, and VeriCaP task configurations
├── docs/                 # Setup guides, API reference, and VeriCaP verification documentation
├── examples/             # Public skill libraries and task program examples
├── results/              # Offline verifiable evaluation tables, manifests, frozen programs, and recount.py
├── scripts/              # Simulation, authoring, replay verification, and service bootstrap scripts
├── tests/                # Unit and contract test suite
└── third_party/          # Pinned third-party Git submodules (see .gitmodules)
```

---

## Citation & Attribution

```bibtex
@misc{vericap2026,
  title  = {VeriCaP: Verifiable Code as Policies for Reliable Robotic Manipulation},
  author = {Chongqing University},
  year   = {2026},
  note   = {Evaluated on LIBERO-Pro (Pos 94%, Task 94%) and Robosuite (Cross-Benchmark 90%)}
}
```

VeriCaP is built upon [NVIDIA ASPIRE v1.0](https://github.com/NVlabs/ASPIRE) ([arXiv:2607.00272](https://arxiv.org/abs/2607.00272)). Original copyright notices and Apache-2.0 licensing are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), [UPSTREAM_CHANGES.md](UPSTREAM_CHANGES.md), and [RELEASE.md](RELEASE.md).
