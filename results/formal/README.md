# LIBERO-Pro interim formal evaluation

**97.3%** of the 367 trials completed by January 2, 2027 passed independent physical verification. The evaluation is incomplete. This figure covers the Spatial, Object and Goal trials completed so far.

The [trial table](per-slot.csv) counts each slot once across six rounds. After policy updates, we retested failed trials on known starting layouts. Of the 357 passes, 241 came on the first evaluation and 116 on a retest. The 10 failures include three release failures, two support failures and five trials in which the policy issued no actions.

Each row gives the slot number, suite, task ID, instruction, round of the reported result, number of scored attempts, control steps, outcome and failure reason. Run `python3 results/recount.py` from the repository root to check the totals.

In the [video gallery](https://xuruiyi.github.io/VeriCaP/#videos), select **LIBERO-Pro** or search by slot number. Each pair shows the reported attempt from the external and wrist cameras at 20 frames per second. Slots 251–255 contain only the initial frame. The earlier [paired position study](../familiar/README.md) has a separate set of trials.
