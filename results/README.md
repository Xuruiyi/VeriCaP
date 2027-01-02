# Simulation Results

**[LIBERO-Pro interim formal evaluation](formal/README.md)** · 97.3% (357 of 367 completed trials). The cumulative result includes retests on known layouts and counts each trial once.

## Completed studies

Every rollout in the following studies is evaluated by resetting an isolated simulator process to the exact initial state $s_0$, replaying the exact issued 20 Hz control sequence, and verifying terminal goal satisfaction, +10-tick post-stop stability, clean release and physical support ($\ge 50\%$ direct target-surface weight support), and continuous protection of required relations.

| Benchmark / Panel | Independent Pass Rate | Protection Breaches | Verification Scope | Report |
| --- | ---: | ---: | --- | --- |
| **LIBERO 40-Task Suite (`r01`)** | **99.5% (796 / 800)** | **0** | All 40 standard LIBERO tasks (Long, Goal, Object, Spatial) × 20 fresh layouts after unified freeze | [results/libero40/README.md](libero40/README.md) |
| **Pos · Paired (LIBERO-Pro)** | **94.0% (47 / 50)** | 1 | 5 familiar LIBERO-Pro tasks under novel object positions (Portfolio B paired study) | [results/familiar/README.md](familiar/README.md) |
| **Task · Unseen (First-Shot)** | **94.0% (47 / 50)** | **0** | 5 newly composed unseen LIBERO tasks via first-shot open authoring | [results/cdef7db/README.md](cdef7db/README.md) |
| **Cross-Benchmark (Robosuite)** | **90.0% (45 / 50)** | 1 | 5 Robosuite tasks including fixed-wiper cleaning and bimanual handover | [results/cdef7db/README.md](cdef7db/README.md) |

## Offline Integrity Check

Run the zero-dependency recount script from the repository root (Python 3.10+, no GPU required):

```bash
python3 results/recount.py
```

`results/recount.py` checks the following records.

- The **367** LIBERO-Pro slots, including the outcomes and failure categories for the reported attempts.
- All **250** archived three-panel & familiar-paired replay records (100 paired familiar episodes + 150 three-panel confirmation episodes) and SHA-256 digests of archived frozen policies;
- All **2,140** LIBERO-40 adjudicated panel slots (**800** formal `r01` acceptance slots + **1,340** validation slots across 13 panels, including the **398/400** pre-freeze admission gate), checking seed uniqueness across panels, per-task early-stop boundaries, protection breach consistency, and positive-evidence invariants.
