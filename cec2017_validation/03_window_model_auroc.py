# -*- coding: utf-8 -*-
"""Step 3. Rebuild the controller's window model and score it on CEC2017.

Re-runs the 960 Part A baseline runs (ten functions, d = 10 and 30, four optimizers, seeds 0-11),
checks their final fitness against labels.csv, builds the decision windows of the 499 labeled
runs at iterations 40, 50, ..., 120 (4,491 windows), fits the calibrated window model on all of
them, and scores the decision windows of the labeled CEC2017 runs. CEC2017 runs are labeled by
Algorithm 1 within each function, against the published optimum.

    python 03_window_model_auroc.py --data <CEC folder> --labels <labels.csv>

About 3 minutes on two cores.
"""
import os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import sys, io, argparse, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find the modules beside this script
os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ.get("PYTHONPATH", "")
with contextlib.redirect_stdout(io.StringIO()):     # the notebook cells print set-up notes
    import framework_core as fc
# This step reads the stored CEC2017 runs and evaluates no CEC2017 function, so it needs no opfunu.
KEPT = [f"cec_f{k}" for k in range(1, 30) if k not in (9, 15, 19, 21)]
def f_ref(problem):
    return 100.0 * int(problem.replace("cec_f", ""))

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--data", required=True, help="folder holding cec_baseline.parquet")
p.add_argument("--labels", required=True, help="labels.csv of the 499 labeled Part A runs")
p.add_argument("--out", default="outputs")
p.add_argument("--jobs", type=int, default=2)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
lab = pd.read_csv(a.labels)
t0 = time.time()
traj = fc.run_batch(sorted(lab.problem.unique()), sorted(lab.dim.unique()), fc.OPTIMIZERS,
                    fc.SEEDS, fc.ITERS, factory=None, tag="baseline", n_jobs=a.jobs)
ff = traj.sort_values(["run_id", "iteration"]).groupby("run_id").best_fitness.last()
diff = float(np.max(np.abs(ff.reindex(lab.run_id).values - lab.f_final.values)))
print(f"Part A baseline: {traj.run_id.nunique()} runs in {time.time() - t0:.0f} s; "
      f"final fitness vs labels.csv, largest difference {diff:.3g}")


def windows(tr, labels, max_frac=fc.WINDOW_MAX_FRAC, stride=10):
    """Decision windows exactly as the notebook builds them (cell 153)."""
    rows = []
    for rid, g in tr.groupby("run_id"):
        if rid not in labels:
            continue
        g = g.sort_values("iteration").reset_index(drop=True)
        for t in range(fc.MIN_HISTORY, int(len(g) * max_frac) + 1, stride):
            r = fc.featurize(g.iloc[:t])
            r.update(run_id=rid, decision_iter=t, problem=g.problem.iloc[0], label=labels[rid])
            rows.append(r)
    return pd.DataFrame(rows)


W = windows(traj, lab.set_index("run_id").label.to_dict())
WFC = [c for c in W.columns if c not in ("run_id", "decision_iter", "problem", "optimizer", "label")]
print(f"Part A windows: {len(W)} ({len(WFC)} indicators)")
model = fc.make_calibrated()
model.fit(W[WFC].values, W.label.values)

# CEC2017 labels by Algorithm 1 within each function
cb = pd.read_parquet(os.path.join(a.data, "cec_baseline.parquet")).sort_values(["run_id", "iteration"])
g = cb.groupby("run_id")
prob = g.problem.first()
ref = prob.map(f_ref)
gap = (g.best_fitness.last() - ref) / np.maximum(g.best_fitness.first() - ref, 1e-12)
L = {}
for p, idx in gap.groupby(prob).groups.items():
    v = gap[idx]
    q30, q70 = np.percentile(v, 30), np.percentile(v, 70)
    for r in idx:
        if v[r] >= q70 and v[r] > 0.02:
            L[r] = 1
        elif v[r] <= q30:
            L[r] = 0
Wc = windows(cb, L)
Wc["p"] = model.predict_proba(Wc[WFC].values)[:, 1]


def report(d, name):
    au = roc_auc_score(d.label, d.p)
    rng = np.random.default_rng(0)
    groups = {f: x for f, x in d.groupby("problem")}
    fs = list(groups)
    bs = []
    for _ in range(2000):
        s = pd.concat([groups[f] for f in rng.choice(fs, len(fs))])
        if s.label.nunique() == 2:
            bs.append(roc_auc_score(s.label, s.p))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{name}: {d.run_id.nunique()} labeled runs, {len(d)} windows, base rate {d.label.mean():.4f}, "
          f"AUROC {au:.4f} [{lo:.3f}, {hi:.3f}], AUPRC {average_precision_score(d.label, d.p):.4f}")


report(Wc[Wc.problem.isin(KEPT)], "CEC2017, 25 functions (reported)")
report(Wc, "CEC2017, all 29 functions (for reference)")
Wc[["run_id", "problem", "decision_iter", "label", "p"]].to_csv(
    os.path.join(a.out, "cec_window_scores.csv"), index=False)
