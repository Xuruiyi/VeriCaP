# Simulation Results

Each evaluation panel consists of 5 tasks × 10 held-out initial layouts (50 layouts per panel). Every rollout is evaluated by resetting an isolated simulator process to the exact initial state $s_0$, replaying the exact issued 20 Hz control sequence, and verifying terminal goal satisfaction, +10-tick post-stop stability, clean release and physical support, and continuous protection of required relations.

| Evaluation Panel | Independent Pass Rate | Verification Scope | Report |
| --- | ---: | --- | --- |
| **Pos (Familiar)** | **94% (47 / 50)** | 5 familiar LIBERO-Pro tasks under novel object positions (Portfolio B paired study) | [results/familiar/README.md](familiar/README.md) |
| **Task (Unseen)** | **94% (47 / 50)** | 5 newly composed unseen LIBERO tasks via first-shot open authoring | [results/cdef7db/README.md](cdef7db/README.md) |
| **Cross-Benchmark** | **90% (45 / 50)** | 5 Robosuite tasks including fixed-wiper cleaning and bimanual handover | [results/cdef7db/README.md](cdef7db/README.md) |

## Offline Integrity Check

Run the zero-dependency recount script from the repository root (Python 3.10+, no GPU required):

```bash
python3 results/recount.py
```

`recount.py` verifies all 250 archived replay records (100 paired familiar episodes + 150 three-panel confirmation episodes), checks every task denominator, validates logical consistency between native first-hit / terminal stop / +10-tick stability / protection loss / independent verdict, and confirms SHA-256 digests of all archived frozen policies.
