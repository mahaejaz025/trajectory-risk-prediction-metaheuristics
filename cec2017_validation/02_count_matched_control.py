# -*- coding: utf-8 -*-
"""Step 2. Run the count-matched random-timing control on CEC2017.

For every learned run in cec_elite_shell.parquet, fires the elite shell at full strength
exactly as many times as that run fired, at a schedule drawn uniformly from the placements
the gate allows (the five-iteration check grid from iteration 45, no two firings closer than
the 25-iteration cooldown). Firing count and evaluation budget are therefore identical to
the learned run's by construction; only the moments differ. Each run's schedule comes from
its own seeded generator, so the control is reproducible.

    python 02_count_matched_control.py --data <folder with the CEC parquet files>

Writes cec_random_countmatched.parquet to --out. About 15 minutes on two cores.
"""
import os, time, zlib
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find the modules beside this script
import cec_common as cc
fc = cc.fc

a = cc.args(__doc__.splitlines()[0])
funcs = a.functions or cc.ALL_FUNCTIONS

# the feasible firing grid, derived from the gate exactly as in the notebook's exact-count cell
lo = max(fc.WARMUP, fc.MIN_HISTORY + 1)
GRID = [t for t in range(1, fc.ITERS + 1) if t >= lo and t % fc.CHECK_EVERY == 0]
STEP = fc.COOLDOWN // fc.CHECK_EVERY
KMAX = 1 + (len(GRID) - 1) // STEP
print(f"grid {GRID[0]}..{GRID[-1]} every {fc.CHECK_EVERY} ({len(GRID)} points), "
      f"minimum gap {fc.COOLDOWN}, at most {KMAX} firings")

L = pd.read_parquet(os.path.join(a.data, "cec_elite_shell.parquet"),
                    columns=["run_id", "iteration", "intervened", "n_interventions", "nfe"])
K = L.groupby("run_id").n_interventions.first().to_dict()
T = L[L.intervened == 1].groupby("run_id").iteration.apply(list).to_dict()
off = sorted({t for v in T.values() for t in v if t not in GRID})
tight = [r for r, v in T.items() if any(y - x < fc.COOLDOWN for x, y in zip(v, v[1:]))]
assert not off and not tight, "the grid does not reproduce the learned arm's own firings"
print(f"learned arm: {len(K)} runs, mean {np.mean(list(K.values())):.3f} firings; "
      "its firings all lie on the grid")


def sample_schedule(k, rng):
    """k grid points with pairwise gaps >= cooldown, uniform over all such sets."""
    if k == 0:
        return []
    m = len(GRID) - (k - 1) * (STEP - 1)
    pick = np.sort(rng.choice(m, size=k, replace=False))
    return [GRID[int(p) + j * (STEP - 1)] for j, p in enumerate(pick)]


class CountMatched:
    """Fires the elite shell at strength 1.0 at a fixed schedule; archive kept as the controller does."""
    def __init__(self, schedule, bounds, rng):
        self.sched, self.bounds, self.rng = list(schedule), bounds, rng
        self.events, self.archive, self._i = [], [], 0

    def step(self, it, pop, fit, hist):
        if len(self.archive) < 40 and it % 10 == 0:
            self.archive.append(pop[int(np.argmin(fit))].copy())
        if self._i >= len(self.sched) or it != self.sched[self._i]:
            return pop, {}
        self._i += 1
        pop, sig = fc.MECHANISMS["elite_shell"](pop, fit, self.rng, self.bounds,
                                                strength=1.0, archive=self.archive)
        self.events.append(dict(iteration=it, mechanism="elite_shell", strength=1.0))
        return pop, sig


def factory(p, d, o, s):
    rid = f"{p}_d{d}_{o}_s{s}"
    rng = np.random.default_rng(zlib.crc32(f"{rid}|cec_countmatched|0".encode()))
    return CountMatched(sample_schedule(K[rid], rng), fc.BENCHMARKS[p]["bounds"], rng)


t0 = time.time()
r = fc.run_batch(funcs, [cc.DIM], fc.OPTIMIZERS, fc.SEEDS, fc.ITERS,
                 factory=factory, tag="cec_random_countmatched", n_jobs=a.jobs)
print(f"control: {r.run_id.nunique()} runs in {time.time() - t0:.0f} s")
r.to_parquet(os.path.join(a.out, "cec_random_countmatched.parquet"), index=False)
k_ctrl = r.groupby("run_id").n_interventions.first()
nfe_ctrl = r.groupby("run_id").nfe.max()
k_learn = pd.Series(K).reindex(k_ctrl.index)
nfe_learn = L.groupby("run_id").nfe.max().reindex(nfe_ctrl.index)
print(f"firing count equal to the learned run's: {int((k_ctrl == k_learn).sum())} of {len(k_ctrl)}")
print(f"evaluation count equal: {int((nfe_ctrl == nfe_learn).sum())} of {len(nfe_ctrl)}")
