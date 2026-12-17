# Pos (Familiar Tasks) — Paired Study Breakdown

Fifty held-out LIBERO-Pro layouts (5 familiar tasks × 10 novel initial positions) were evaluated identically across Portfolio A and Portfolio B using the same initial states and control prefix rules. **Portfolio B achieved 47 / 50 (94.0%)** vs. **44 / 50 (88.0%)** for Portfolio A across 100 independently replayed episodes.

| Task | Portfolio A | VeriCaP (Portfolio B) | Single-Skill Update in B |
| --- | ---: | ---: | --- |
| `libero_90-8` · Open top drawer & place bowl | 10 / 10 (100%) | **10 / 10 (100%)** | Contact-stage joint path tracking |
| `libero_90-28` · Close top drawer | 8 / 10 (80%) | **8 / 10 (80%)** | Retained baseline withdraw *(reached 10/10 in follow-up contact-control study)* |
| `libero_90-40` · Frying pan on shelf | 8 / 10 (80%) | **10 / 10 (100%)** | Fixed +36 mm lateral clearance offset (+2 rescues, 0 loss) |
| `libero_90-63` · Nested bowls onto plate | 8 / 10 (80%) | **9 / 10 (90%)** | Lift-stage tracking (+2 rescues, 1 protection loss) |
| `libero_goal-2` · Wine bottle on cabinet | 10 / 10 (100%) | **10 / 10 (100%)** | Retained frozen open draft |
| **Total** | **44 / 50 (88%)** | **47 / 50 (94%)** | **43 both-win · 4 B-only rescues · 1 A-only · 2 both-fail** |

*(In a subsequent contact-control study on a separate 50-layout set, depth-layered handle separation with precision convergence raised `libero_90-28` Close Top Drawer to **10 / 10** while saving 16.6% control steps; both contact-study arms reached 46 / 50 overall. For full 40-task LIBERO evaluation, see [results/libero40/README.md](../libero40/README.md).)*

## Archived Files

- [per-slot.csv](per-slot.csv): Per-episode outcomes, step counts, native stability flags, protection loss ticks, and action-divergence ticks (`difference_from_a`, `first_changed_tick`).
- [manifest.json](manifest.json): Task definitions, seeds, step limit, and policy profile bindings.
- [counts.json](counts.json): Aggregated arm totals and paired outcome counts verified by `python3 results/recount.py`.
