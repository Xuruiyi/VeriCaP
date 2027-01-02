# VeriCaP

**Verifiable Code as Policies for Reliable Robotic Manipulation**

[![Project Website](https://img.shields.io/badge/Project-Website-008e89?style=flat-square)](https://xuruiyi.github.io/VeriCaP/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](LICENSE)

VeriCaP turns language instructions into robot programs. The robot uses RGB-D observations and joint states to guide its actions. A separate simulation replays the commands to verify that the robot moved the right object, released it safely and preserved earlier goals.

Built on [NVIDIA ASPIRE](https://github.com/NVlabs/ASPIRE), VeriCaP tests each skill revision against the original from the same starting state.

![VeriCaP system overview showing offline skill development, closed-loop execution, independent replay and paired validation](docs/figures/VeriCaP-Framework-v4.png)

[Project website](https://xuruiyi.github.io/VeriCaP/) · [Multi-view recordings](https://xuruiyi.github.io/VeriCaP/#videos)

---

## Evaluation Summary

**LIBERO-Pro · 97.3% interim**. Of 367 completed trials, 357 passed and 10 failed. Each trial counts once across versions, including retests on known layouts. [Trial results and scoring](results/formal/README.md)

### Completed studies

| Evaluation Benchmark | Independent Pass Rate | Layouts | Protection Breaches | Details |
| --- | ---: | ---: | ---: | --- |
| **LIBERO 40-Task Suite (`r01`)** | **99.5%** | **796 / 800** | **0** | All 40 standard LIBERO tasks × 20 unseen layouts; 40/40 qualified ([full report](results/libero40/README.md)) |
| &nbsp;&nbsp;↳ LIBERO-10 (Long) | **100.0%** | 200 / 200 | 0 | 10 long-horizon multi-step tasks × 20 layouts |
| &nbsp;&nbsp;↳ LIBERO-Goal | **100.0%** | 200 / 200 | 0 | 10 goal-conditioned tasks × 20 layouts |
| &nbsp;&nbsp;↳ LIBERO-Object | **100.0%** | 200 / 200 | 0 | 10 cluttered object tasks × 20 layouts |
| &nbsp;&nbsp;↳ LIBERO-Spatial | **98.0%** | 196 / 200 | 0 | 10 spatial bowl tasks × 20 layouts (3 reset-eject + 1 conservative abort) |
| **Pos · Paired (LIBERO-Pro)** | **94.0%** | 47 / 50 | 1 | 5 familiar LIBERO-Pro tasks under novel positions ([paired breakdown](results/familiar/README.md)) |
| **Task · Unseen (First-Shot)** | **94.0%** | 47 / 50 | 0 | 5 newly composed unseen LIBERO tasks, zero target debugging ([panel breakdown](results/cdef7db/README.md)) |
| **Cross-Benchmark (Robosuite)** | **90.0%** | 45 / 50 | 1 | 5 Robosuite tasks including fixed-wiper cleaning & bimanual handover ([panel breakdown](results/cdef7db/README.md)) |

---

## Quick Start

### 1. Offline Result Verification (No GPU Required)

Verify all archived per-slot evaluation tables, LIBERO-40 acceptance ledgers (800 formal `r01` slots + 13 validation panels), program SHA-256 manifests, and independent pass-rate counts with Python 3.10+:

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
├── src/cap_harness/      # Core VeriCaP runtime, tool calibration, LIBERO-40 skills, and independent replay verifier
├── configs/              # Environment, validation, and VeriCaP task configurations
├── docs/                 # Setup guides, API reference, and VeriCaP verification documentation
├── examples/             # Public skill libraries and task program examples
├── results/              # Offline verifiable evaluation tables (LIBERO-40, Pos, Unseen, Cross), manifests, and recount.py
├── scripts/              # Simulation, authoring, LIBERO-40 acceptance/freeze/audit, and service bootstrap scripts
├── tests/                # Unit and contract test suite (including 146 dedicated LIBERO-40 tests)
└── third_party/          # Pinned third-party Git submodules (see .gitmodules)
```

---

## Citation & Attribution

```bibtex
@misc{vericap2026,
  title  = {VeriCaP: Verifiable Code as Policies for Reliable Robotic Manipulation},
  author = {Chongqing University},
  year   = {2026},
  note   = {Evaluated on LIBERO 40-Task Suite (99.5%, 796/800, 0 breaches), Unseen Tasks (94%), and Robosuite Cross-Benchmark (90%)}
}
```

VeriCaP is built upon [NVIDIA ASPIRE v1.0](https://github.com/NVlabs/ASPIRE) ([arXiv:2607.00272](https://arxiv.org/abs/2607.00272)). Original copyright notices and Apache-2.0 licensing are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), [UPSTREAM_CHANGES.md](UPSTREAM_CHANGES.md), and [RELEASE.md](RELEASE.md).
