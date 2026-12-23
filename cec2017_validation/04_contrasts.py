# -*- coding: utf-8 -*-
"""Step 4. The CEC2017 intervention contrasts reported in Section IV-E and Table III.

Mechanism: learned elite shell against its own budget-matched baseline.
Timing: learned elite shell against the count-matched random control of step 2.
Both on the 25 retained functions (F9, F15, F19 and F21 excluded), at the run level
(Wilcoxon signed-rank, signed rank-biserial r, untied pairs) and with the function as
the unit (grouped bootstrap interval, Wilcoxon, sign-flip permutation). Negative favors
the learned arm.

    python 04_contrasts.py --data <CEC folder> --control <step 2 output folder>
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find the modules beside this script
import cec_common as cc

a = cc.args(__doc__.splitlines()[0])
ctrl_path = os.path.join(a.control or a.data, "cec_random_countmatched.parquet")

F = {"base": cc.final_values(os.path.join(a.data, "cec_baseline.parquet")),
     "learned": cc.final_values(os.path.join(a.data, "cec_elite_shell.parquet")),
     "matched": cc.final_values(os.path.join(a.data, "cec_matched_elite_shell.parquet")),
     "control": cc.final_values(ctrl_path)}
idx = F["base"].index
prob = F["base"].problem
ref = prob.map(cc.f_ref)
f0 = F["base"].f_first          # every arm is normalized by the baseline run's starting value
gap = {k: (v.f_final.reindex(idx) - ref) / np.maximum(f0 - ref, 1e-12) for k, v in F.items()}
keep = prob.isin(cc.KEPT)
print("runs ending below the published optimum on the 25 kept functions, any arm:",
      int(sum((F[k].f_final.reindex(idx) < ref)[keep].sum() for k in F)))
print("firings per run on the 25 kept functions: learned "
      f"{F['learned'].fires.reindex(idx)[keep].mean():.3f}, control {F['control'].fires.reindex(idx)[keep].mean():.3f}")


def run_level(d, name):
    nz = d[d != 0]
    r = rankdata(np.abs(nz))
    wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
    print(f"{name:44s} pairs {len(d)}  mean {d.mean():+.4f}  untied {len(nz)}  "
          f"r {(wp - wm) / (wp + wm):+.3f}  Wilcoxon p {wilcoxon(nz).pvalue:.2e}")


def unit_level(d, name):
    pm = d.groupby(prob[d.index]).mean()
    v = pm.values
    rng = np.random.default_rng(0)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    flips = rng.choice([-1, 1], size=(200000, len(v)))
    sf = (np.sum(np.abs((flips * v).mean(axis=1)) >= abs(v.mean()) - 1e-15) + 1) / 200001
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{name:44s} {len(v)} functions  mean {v.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  "
          f"learned better on {(v < 0).sum()}/{len(v)}  Wilcoxon {wilcoxon(v).pvalue:.4f}  sign-flip {sf:.4f}")
    return pm


m = (gap["learned"] - gap["matched"])[keep]
t = (gap["learned"] - gap["control"])[keep]
run_level(m, "mechanism, run level")
run_level(t, "timing (count-matched), run level")
pm_m = unit_level(m, "mechanism, function level")
pm_t = unit_level(t, "timing (count-matched), function level")
out = pd.DataFrame({"mechanism_learned_minus_matched_baseline": pm_m,
                    "timing_learned_minus_countmatched_random": pm_t})
out.index = [f"F{p[5:]}" for p in out.index]
out = out.loc[sorted(out.index, key=lambda s: int(s[1:]))].rename_axis("function")
out.round(6).to_csv(os.path.join(a.out, "cec2017_25_functions_contrasts.csv"))
print("written", os.path.join(a.out, "cec2017_25_functions_contrasts.csv"))
