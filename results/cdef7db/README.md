# Three-Panel Confirmation (`cdef7db`) — Unseen Task & Cross-Benchmark Breakdown

This confirmation archive evaluates 150 held-out layouts across three panels (50 layouts each) under strictly public RGB-D execution and independent 20 Hz physics replay: **94% (47/50)** on newly composed unseen LIBERO tasks and **90% (45/50)** on Robosuite cross-benchmark transfer.

| Panel | Native First-Hit | Terminal Stop | +10-Tick Stable | Independent Pass | Protection Loss | Control Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar baseline (LIBERO-Pro) | 46 / 50 | 45 / 50 | 45 / 50 | 42 / 50 (84%) | 4 | 32,655 |
| **Task · Unseen (LIBERO Novel 5–9)** | **47 / 50** | **47 / 50** | **47 / 50** | **47 / 50 (94%)** | **0** | **28,965** |
| **Cross-Benchmark (Robosuite)** | **45 / 50** | **45 / 50** | **45 / 50** | **45 / 50 (90%)** | **1** | **41,420** |
| **Integrated Total** | **138 / 150** | **137 / 150** | **137 / 150** | **134 / 150 (89.3%)** | **5** | **103,040** |

*(For familiar tasks, Portfolio B in [results/familiar/README.md](../familiar/README.md) subsequently reached 47 / 50 = 94% on 50 held-out layouts.)*

## Per-Task Independent Pass Counts (Unseen & Cross-Benchmark)

| Task | Panel | Independent Pass | Protection Loss | Frozen Policy |
| --- | --- | ---: | ---: | --- |
| `libero_novel-5` · Ketchup on plate (preserve soup can) | Task (Unseen) | **10 / 10** | 0 | [libero_novel-5.py](programs/libero_novel-5.py) |
| `libero_novel-6` · Pudding on wooden cabinet | Task (Unseen) | **9 / 10** | 0 | [libero_novel-6.py](programs/libero_novel-6.py) |
| `libero_novel-7` · Red mug on yellow plate (preserve mug) | Task (Unseen) | **10 / 10** | 0 | [libero_novel-7.py](programs/libero_novel-7.py) |
| `libero_novel-8` · Close middle drawer (preserve ketchup) | Task (Unseen) | **10 / 10** | 0 | [libero_novel-8.py](programs/libero_novel-8.py) |
| `libero_novel-9` · Butter on plate & milk in tray | Task (Unseen) | **8 / 10** | 0 | [libero_novel-9.py](programs/libero_novel-9.py) |
| `nut_assembly-0` · Square nut assembly | Cross-Benchmark | **8 / 10** | 0 | [nut_assembly-0.py](programs/nut_assembly-0.py) |
| `spill_wipe-0` · Tabletop spill wiping (fixed wiper) | Cross-Benchmark | **10 / 10** | 0 | [spill_wipe-0.py](programs/spill_wipe-0.py) |
| `two_arm_handover-0` · Bimanual synchronized handover | Cross-Benchmark | **9 / 10** | 0 | [two_arm_handover-0.py](programs/two_arm_handover-0.py) |
| `cube_stack-0` · Precision cube stacking | Cross-Benchmark | **8 / 10** | 1 | [cube_stack-0.py](programs/cube_stack-0.py) |
| `cube_restack-0` · Multi-stage cube restacking | Cross-Benchmark | **10 / 10** | 0 | [cube_restack-0.py](programs/cube_restack-0.py) |

## Archived Files

- [per-slot.csv](per-slot.csv) · [manifest.json](manifest.json) · [counts.json](counts.json) · [checks.json](checks.json) · `programs/`
- Run `python3 results/recount.py` from the repository root to verify all counts and SHA-256 digests offline.
