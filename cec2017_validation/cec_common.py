# -*- coding: utf-8 -*-
"""Shared setup for the CEC2017 validation scripts.

Registers opfunu 1.0.1's CEC2017 F1-F29 at d = 30 with the study's run harness
(framework_core.run_batch), and reads the stored run files.
"""
import os
import sys
import argparse

# Make framework_core importable here and in joblib's worker processes.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = _HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):     # the notebook cells print set-up notes
    import framework_core as fc
from opfunu.cec_based import cec2017 as C17

DIM = 30
ALL_FUNCTIONS = [f"cec_f{k}" for k in range(1, 30)]
# opfunu 1.0.1 reaches values below the published optimum on these four (Section IV-E)
EXCLUDED = ["cec_f9", "cec_f15", "cec_f19", "cec_f21"]
KEPT = [f for f in ALL_FUNCTIONS if f not in EXCLUDED]


class CECfn:
    """Population-aware wrapper: run_batch calls fn on an (n, d) array."""
    def __init__(self, k):
        self.k = k
        self.f = getattr(C17, f"F{k}2017")(ndim=DIM)

    def __call__(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim > 1:
            return np.array([self.f.evaluate(x) for x in X])
        return float(self.f.evaluate(X))


for _k in range(1, 30):
    fc.BENCHMARKS[f"cec_f{_k}"] = dict(fn=CECfn(_k), bounds=(-100, 100),
                                       fopt=100.0 * _k, kind="cec2017")


# joblib's worker processes import framework_core afresh, without the CEC2017 entries above.
# run_batch looks up _one_run at call time, so routing it through this module makes each
# worker import cec_common (and so register CEC2017) before running a job.
_ONE_RUN = fc._one_run


def _one_run_with_cec(*args, **kwargs):
    return _ONE_RUN(*args, **kwargs)


fc._one_run = _one_run_with_cec


def f_ref(problem):
    """Published optimum of a CEC2017 function: 100 times its index."""
    return 100.0 * int(problem.replace("cec_f", ""))


def args(description, need_labels=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", required=True,
                   help="folder holding cec_baseline.parquet, cec_elite_shell.parquet, "
                        "cec_matched_elite_shell.parquet (and, for script 04, "
                        "cec_random_countmatched.parquet)")
    p.add_argument("--out", default="outputs", help="folder for results (created if absent)")
    p.add_argument("--functions", nargs="*", default=None,
                   help="restrict to these functions, e.g. cec_f1 cec_f3 (for a quick test)")
    p.add_argument("--jobs", type=int, default=2, help="parallel workers")
    p.add_argument("--control", default=None,
                   help="folder holding cec_random_countmatched.parquet from step 2 "
                        "(script 04; defaults to --data)")
    if need_labels:
        p.add_argument("--labels", required=True,
                       help="labels.csv of the 499 labeled Part A runs (from the study's results)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    return a


def final_values(path, columns=("run_id", "iteration", "best_fitness", "problem",
                                "optimizer", "seed", "n_interventions", "nfe")):
    """Per run: first and last best fitness, firing count and evaluations used."""
    d = pd.read_parquet(path, columns=list(columns)).sort_values(["run_id", "iteration"])
    g = d.groupby("run_id")
    return pd.DataFrame({"problem": g.problem.first(), "optimizer": g.optimizer.first(),
                         "seed": g.seed.first(), "f_first": g.best_fitness.first(),
                         "f_final": g.best_fitness.last(), "fires": g.n_interventions.first(),
                         "nfe": g.nfe.max()})
