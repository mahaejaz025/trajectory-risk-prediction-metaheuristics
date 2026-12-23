# -*- coding: utf-8 -*-
"""Step 1. Re-run the CEC2017 baseline and check it matches the stored runs exactly.

Runs every function, optimizer and seed (29 x 4 x 12 = 1,392 runs) with no controller and
compares best fitness and evaluation count at every iteration with cec_baseline.parquet.
If this check fails, the harness differs from the one that produced the stored arms and
the later steps should not be trusted.

    python 01_reproduce_baseline.py --data <folder with the CEC parquet files>

About 15 minutes on two cores (opfunu evaluates one solution at a time).
"""
import os, time
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find the modules beside this script
import cec_common as cc
fc = cc.fc

a = cc.args(__doc__.splitlines()[0])
funcs = a.functions or cc.ALL_FUNCTIONS
t0 = time.time()
b = fc.run_batch(funcs, [cc.DIM], fc.OPTIMIZERS, fc.SEEDS, fc.ITERS,
                 factory=None, tag="baseline", n_jobs=a.jobs)
print(f"re-ran {b.run_id.nunique()} baseline runs in {time.time() - t0:.0f} s")

stored = pd.read_parquet(os.path.join(a.data, "cec_baseline.parquet"),
                         columns=["run_id", "iteration", "best_fitness", "nfe"])
stored = stored[stored.run_id.isin(b.run_id.unique())]
m = stored.merge(b[["run_id", "iteration", "best_fitness", "nfe"]],
                 on=["run_id", "iteration"], suffixes=("_stored", "_rerun"))
rel = (np.abs(m.best_fitness_stored - m.best_fitness_rerun)
       / np.maximum(np.abs(m.best_fitness_stored), 1e-12))
ok = len(m) == len(stored) and rel.max() < 1e-12 and (m.nfe_stored == m.nfe_rerun).all()
print(f"values compared: {len(m)} of {len(stored)}")
print(f"largest relative difference in best fitness: {rel.max():.3g}")
print(f"evaluation counts identical: {bool((m.nfe_stored == m.nfe_rerun).all())}")
print("REPRODUCED EXACTLY" if ok else "DOES NOT MATCH - stop here")

# runs whose final value lies below the published optimum (the reason four functions are excluded)
fin = b.sort_values(["run_id", "iteration"]).groupby("run_id").agg(
    problem=("problem", "first"), f_final=("best_fitness", "last"))
below = fin[fin.f_final < fin.problem.map(cc.f_ref)]
print(f"runs ending below the published optimum: {len(below)}"
      + (f", on {sorted(below.problem.unique(), key=lambda s: int(s[5:]))}" if len(below) else ""))
b.to_parquet(os.path.join(a.out, "rerun_cec_baseline.parquet"), index=False)
