# LIBERO 40-Task Full Suite (`r01`) — Unified Freeze Acceptance

**First-round unified freeze acceptance (`r01`, 2026-12-17): 796 / 800 (99.5%), all 40 / 40 tasks qualified (≥ 18/20 per task), 0 formal protection breaches.**

All 800 physically deduplicated unseen layouts were executed once under frozen 20 Hz public RGB-D code with zero in-loop LLM queries and verified via isolated physics replay from $s_0$. The unified 222-file freeze and 800-slot serial-per-task acceptance run were verified and presided by **GPT-6.3-Astra (high)**. None of the 40 tasks triggered the pre-registered third-failure early-stop rule (0 omitted slots). All 4 formal failures are retained verbatim with zero re-rolling.

Interactive 800-slot acceptance matrix, failure videos, and synchronized dual-camera rollouts for all 40 tasks are hosted on the [VeriCaP Project Website](https://xuruiyi.github.io/VeriCaP/#matrix).

---

## Suite Summary

| LIBERO Suite | Tasks | Formal `r01` Pass | Pass Rate | Protection Breaches | Replayed Steps | Avg Steps / Ep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LIBERO-10 (Long)** | 10 | **200 / 200** | **100.0%** | 0 | 169,749 | 848.7 |
| **LIBERO-Goal** | 10 | **200 / 200** | **100.0%** | 0 | 118,232 | 591.2 |
| **LIBERO-Object** | 10 | **200 / 200** | **100.0%** | 0 | 90,512 | 452.6 |
| **LIBERO-Spatial** | 10 | **196 / 200** | **98.0%** | 0 | 87,653 | 438.3 |
| **Total (`r01`)** | **40** | **796 / 800** | **99.5%** | **0** | **466,146** *(+8,000 settle)* | **582.7** |
| Pre-Freeze Admission Gate | 40 | 398 / 400 | 99.5% | 0 | 233,095 | 582.7 |

---

## Analysis of All 4 Formal Failures (Retained Verbatim)

| Task / Slot | Scope | Seed | Steps | Root Cause & Physical Evidence | Protection Breach |
| --- | --- | ---: | ---: | --- | ---: |
| **Task 34 · Slot 1** | `libero_spatial:0` | `1164783041` | 27 | **Reset anomaly**: target bowl already airborne at tick 0 (`+188 mm`, `1.335 m/s`, table ≈ `−12 mm`) and fell off the table by tick 5 (`−285 mm`). Policy held joints stationary (`max |Δq| < 10⁻¹²`) and aborted safely without touching the distractor. | 0 |
| **Task 36 · Slot 9** | `libero_spatial:8` | `1137719721` | 27 | **Reset anomaly**: target bowl already below table at tick 0 (`−607 mm`, `3.207 m/s`, tick 5 `−904 mm`). Policy refused to mis-grasp the surviving distractor and stopped cleanly at tick 27. | 0 |
| **Task 36 · Slot 12** | `libero_spatial:8` | `1887001927` | 27 | **Reset anomaly**: target bowl already below table at tick 0 (`−509 mm`, `2.684 m/s`, tick 5 `−914 mm`). Policy stayed stationary and exited safely at tick 27. | 0 |
| **Task 38 · Slot 2** | `libero_spatial:2` | `1500939562` | 27 | **Conservative identity guard**: both bowls remained on the table, but the outer reference bowl settled slightly (`4.12 mm`, `10.47°`, within the `20 mm / 15°` protection threshold; apparent rim shift `~9.6 mm`). Strict identity guard refused to commit and exited safely at tick 27. | 0 |

---

## Single-Variable Experience Transfer (`transfer.json`)

In paired same-seed development studies (`bowls01` vs `rimClearance01`, recorded in [transfer.json](transfer.json)), raising the final wrist placement target by a single public metric parameter (**+13 mm**) eliminated rim-pinning stalls without releasing:
- **12 paired bowl opportunities**: independent pass jumped from **5 / 12 → 12 / 12** (+7 rescues: source Task 10 plus cross-task transfer to Tasks 12, 18, 32, 37, 38, and 39; 5/5 prior wins retained; 0 regressions; 0 protection breaches).
- Every pair maintained bit-identical controls and states until the exact first placement-descent tick (e.g., tick 267 on Task 10, tick 308 on Task 38).
- Only the verified scalar parameter (`0.013 m`) was exported to [experience.py](../../src/cap_harness/vericap/libero40/experience.py).

---

## Full Historical Transparency & Archival Accounting

All pre-freeze campaigns are retained verbatim in the exported CSV ledgers without mixing historical development denominators into formal acceptance scores:
- **Pre-freeze admission gate**: **398 / 400 (99.5%)**, 0 protection breaches across 5 frozen batches (`v01Kitchen` 80/80, `v05Slide` 10/10, `v09Food` 140/140, `v10Oven` 10/10, `v13Bowls` 158/160).
- **Historical protection breaches**: **9 total** across pre-freeze development (5) and earlier validation rounds (4) on Tasks 34 & 38 ([losses.csv](losses.csv), [guard-details.csv](guard-details.csv)); **0** in formal `r01`.
- **Development technical interruptions**: **10** interrupted development slots (all counted with zero win credit in [interruptions.csv](interruptions.csv)); **0** in validation or formal `r01`.
- **Layout isolation**: **2,829** physically deduplicated layouts across dev/validation/final (+220 archived historical layouts cross-checked).
- **Complete simulation & archival totals** ([resources.json](resources.json)): 123 closed batches, 3,050 registered slots, **1,742,366** returned & independently replayed control steps (`3,611,065` total 20 Hz simulation ticks), and **6,090** recorded dual-view videos (`3,490,822` frames; 1,600 videos / 933,892 frames in `r01`).
- **Scope & limits**: All 40 tasks are familiar instructions tested on unseen simulation layouts (no real-robot or liquid-handling tests). Task 2 uses angled seating of an empty mug with continuous verified microwave-floor support.

---

## Per-Task Acceptance Breakdown (All 40 Tasks)

| # | Scope | Dataset Instruction | Pre-Freeze Gate | Formal `r01` | Failed Slots | Breaches | Avg Steps |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: |
| 0 | `libero_10:4` | put the white mug on the left plate and put the yellow and white mug on the right plate | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 689 |
| 1 | `libero_10:6` | put the white mug on the plate and put the chocolate pudding to the right of the plate | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 801 |
| 2 | `libero_10:9` | put the yellow and white mug in the microwave and close it | 10/10 (`v10Oven`) | **20/20 (100%)** | — | 0 | 1444 |
| 3 | `libero_10:2` | turn on the stove and put the moka pot on it | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 836 |
| 4 | `libero_10:7` | put both the alphabet soup and the cream cheese box in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 964 |
| 5 | `libero_10:0` | put both the alphabet soup and the tomato sauce in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 929 |
| 6 | `libero_10:8` | put both moka pots on the stove | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 881 |
| 7 | `libero_10:1` | put both the cream cheese box and the butter in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 776 |
| 8 | `libero_10:3` | put the black bowl in the bottom drawer of the cabinet and close it | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 709 |
| 9 | `libero_10:5` | pick up the book and place it in the back compartment of the caddy | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 457 |
| 10 | `libero_goal:8` | put the bowl on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 372 |
| 11 | `libero_goal:9` | put the wine bottle on the rack | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 573 |
| 12 | `libero_goal:3` | open the top drawer and put the bowl inside | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 1283 |
| 13 | `libero_goal:6` | put the cream cheese in the bowl | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 434 |
| 14 | `libero_goal:2` | put the wine bottle on top of the cabinet | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 478 |
| 15 | `libero_goal:5` | push the plate to the front of the stove | 10/10 (`v05Slide`) | **20/20 (100%)** | — | 0 | 860 |
| 16 | `libero_goal:7` | turn on the stove | 10/10 (`v01Kitchen`) | **20/20 (100%)** | — | 0 | 653 |
| 17 | `libero_goal:1` | put the bowl on the stove | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 376 |
| 18 | `libero_goal:4` | put the bowl on top of the cabinet | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 454 |
| 19 | `libero_goal:0` | open the middle drawer of the cabinet | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 428 |
| 20 | `libero_object:9` | pick up the orange juice and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 491 |
| 21 | `libero_object:4` | pick up the ketchup and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 481 |
| 22 | `libero_object:1` | pick up the cream cheese and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 390 |
| 23 | `libero_object:3` | pick up the bbq sauce and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 476 |
| 24 | `libero_object:0` | pick up the alphabet soup and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 438 |
| 25 | `libero_object:7` | pick up the milk and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 517 |
| 26 | `libero_object:2` | pick up the salad dressing and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 461 |
| 27 | `libero_object:6` | pick up the butter and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 442 |
| 28 | `libero_object:5` | pick up the tomato sauce and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 408 |
| 29 | `libero_object:8` | pick up the chocolate pudding and place it in the basket | 10/10 (`v09Food`) | **20/20 (100%)** | — | 0 | 422 |
| 30 | `libero_spatial:6` | pick up the black bowl next to the cookie box and place it on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 491 |
| 31 | `libero_spatial:4` | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 412 |
| 32 | `libero_spatial:5` | pick up the black bowl on the ramekin and place it on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 443 |
| 33 | `libero_spatial:7` | pick up the black bowl on the stove and place it on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 484 |
| 34 | `libero_spatial:0` | pick up the black bowl between the plate and the ramekin and place it on the plate | 9/10 (`v13Bowls`) | **19/20 (95%)** | 1 | 0 | 425 |
| 35 | `libero_spatial:3` | pick up the black bowl on the cookie box and place it on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 389 |
| 36 | `libero_spatial:8` | pick up the black bowl next to the plate and place it on the plate | 10/10 (`v13Bowls`) | **18/20 (90%)** | 9, 12 | 0 | 380 |
| 37 | `libero_spatial:1` | pick up the black bowl next to the ramekin and place it on the plate | 9/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 442 |
| 38 | `libero_spatial:2` | pick up the black bowl from table center and place it on the plate | 10/10 (`v13Bowls`) | **19/20 (95%)** | 2 | 0 | 394 |
| 39 | `libero_spatial:9` | pick up the black bowl on the wooden cabinet and place it on the plate | 10/10 (`v13Bowls`) | **20/20 (100%)** | — | 0 | 521 |

---

## Archived Files & Offline Verification

- [tasks.json](tasks.json): Registered mapping of all 40 dataset indices to LIBERO-Pro scopes, BDDL files, and goal predicates.
- [panels.csv](panels.csv) & [panels-slots.csv](panels-slots.csv): Complete per-task and per-slot adjudication across all 13 validation panels (1,340 slots) and formal `r01` (800 slots).
- [slots.csv](slots.csv) & [batches.csv](batches.csv): Full 3,050-slot execution ledger across all 123 batches.
- [losses.csv](losses.csv), [guard-details.csv](guard-details.csv) & [interruptions.csv](interruptions.csv): Complete historical protection breach diagnostics and development technical interruptions.
- [transfer.json](transfer.json), [revisions.csv](revisions.csv) & [resources.json](resources.json): Paired `+13 mm` transfer evidence, adjacent dev version diffs, and simulation compute accounting.

Run the zero-dependency verifier from the repository root (Python 3.10+, no GPU required):

```bash
python3 results/libero40/recount.py
# Or verify all benchmarks (LIBERO-40 + 3-Panel + Familiar Paired) together:
python3 results/recount.py
```

With the LIBERO environment configured ([docs/libero-pro.md](../../docs/libero-pro.md)), run the 146 dedicated unit and contract tests:

```bash
PYTHONPATH=src:scripts pytest -q tests/test_libero40_*.py tests/test_contact_panel.py
```
