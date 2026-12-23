# -*- coding: utf-8 -*-
"""Core definitions from the study notebook (full_framework, v26), needed by the CEC2017 scripts.

Copied verbatim from notebook cells 6, 13, 15, 18, 20, 22 and 24 (imports and constants, the
diagnosis model, the benchmark suite, the trajectory recorder and featurizer, the corrective
mechanisms and controller, and the four optimizers with the parallel batch runner) and from
steps 1 to 6 of cell 27 (the shift that moves every Part A optimum away from the origin).
Nothing was changed. The additions are the short preamble below, which stands in for the
notebook's Google Drive settings so the cells run outside Colab, and the omission of cell 27's
step 7, a pre-flight batch that would otherwise run every time this module is imported.
"""
import os, tempfile
DRIVE_ROOT = os.environ.get("CEC_WORKDIR", os.path.join(tempfile.gettempdir(), "cec2017_validation_work"))
RESULTS_TAG = "work"
DRIVE_OUT = os.path.join(DRIVE_ROOT, RESULTS_TAG)
os.makedirs(DRIVE_OUT, exist_ok=True)
def drive_save(*a, **k): pass
def display(*a, **k): pass


# ============================================================================
# Notebook cell 6
# ============================================================================
import numpy as np, pandas as pd, matplotlib.pyplot as plt, time, json, os, itertools
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                             precision_recall_curve, auc, confusion_matrix)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from scipy.stats import wilcoxon

np.random.seed(0); plt.rcParams["figure.figsize"] = (9, 4)
OUT = DRIVE_OUT; os.makedirs(OUT, exist_ok=True)
print("ready")
# ============================================================================
# Notebook cell 13
# ============================================================================
QUICK = False

PROBLEMS   = ["sphere","rastrigin","ackley","griewank","rosenbrock","schwefel",
              "happycat","weierstrass","schaffer","salomon"]
DIMS       = [10, 30]
OPTIMIZERS = ["GA", "PSO", "DE", "GWO"]
POP_SIZE, ITERS = 40, 200
SEEDS      = list(range(12))

REF_ITERS, REF_SEEDS = 1200, list(range(8))   # extended budget for the reference optimum
USE_REF_CACHE = True
USE_DRIVE     = True        # persist outputs to Google Drive so a reconnect is cheap
assert "RESULTS_TAG" in globals(), "run the Drive-mount cell first: it defines RESULTS_TAG"
DRIVE_DIR     = f"{DRIVE_ROOT}/{RESULTS_TAG}"
OUT           = DRIVE_DIR   # all outputs are written here; drive_restore() is then a no-op

OBSERVE_FRAC = 0.5                # offline model sees the first 50% of a run
WINDOW_MAX_FRAC = 0.6             # online window model trains on t up to 60% of a run
                                  # (single source of truth; see the window cell)

# Part A labelling bands (Part A only)
LOW_Q, HIGH_Q, MIN_GAP = 0.30, 0.70, 0.02     # labelling bands + absolute floor

# Part B labelling bands, separate from Part A so changing them cannot alter Part A.
# Labels were redefined within each algorithm after pooled labels split almost perfectly
# by optimizer (see the labelling disclosure before the PRIMARY record). Both results are reported.
FS_LOW_Q, FS_HIGH_Q = 0.30, 0.70
FS_MIN_GAP = MIN_GAP                 # same absolute floor as Part A, kept deliberately

# Recall target used by tune_threshold() in the threshold-tuning cell
TARGET_RECALL = 0.80

# --- objectives 4-5 ---
ADAPT_DIMS  = [30]
RUN_CICIDS  = True          # Part B: real feature-selection case study

# Controller intervention gate (used inside the optimizer runs).
# CALIBRATED, not a placeholder. Chosen by the notebook's own pre-specified rule:
# the highest threshold whose out-of-fold recall still meets TARGET_RECALL = 0.80,
# which is exactly what tune_threshold(mode="recall") returns (max of the passing set).
# From the leave-one-problem-out sweep on 473 labelled runs:
#     thr 0.75 -> recall 0.844, precision 0.719, F1 0.777, FPR 0.190   <- chosen
#     thr 0.85 -> recall 0.775  (fails the 0.80 recall floor)
#     thr 0.43 -> best F1 0.796, but selecting on F1 is a post-hoc choice
# The rule was fixed before reading the table, so this is not tuned on the outcome.
RISK_THR    = 0.75

# Operating threshold for the sweep table and the lead-time analysis.
# Keep it equal to RISK_THR so the notebook has one operating point.
THR_MAIN    = RISK_THR
assert THR_MAIN == RISK_THR, "THR_MAIN and RISK_THR must match: one operating point"

WARMUP      = 40
CHECK_EVERY = 5
COOLDOWN    = 25
MIN_HISTORY = 40
EXPLORE_LEN, EXPLORE_SIGMA, EXPLORE_MUT, EXPLORE_W = 15, 1.5, 2.0, 1.15

# --- Part B: CICIDS2017 feature selection ---
# Seeds doubled from 80 to 160 for the final run. The 80-seed results remain a
# sensitivity row, labelled as such.
FS_POP, FS_ITERS, FS_SEEDS = 24, 35, list(range(160))
FS_REF_ITERS, FS_REF_SEEDS = 120, list(range(4))
FS_ALPHA, FS_BETA = 0.9, 0.1      # fitness = alpha*error + beta*feature_ratio
FS_WITHIN_OPT = True              # label within each algorithm (see the disclosure cell)
FS_MAX_ROWS, FS_FIT_ROWS = 40000, 900
FS_CSV_PATH = "/content/drive/MyDrive/cicids2017_cleaned.csv"   # None = auto-detect
FS_BENIGN_LABEL = None      # None = auto-detect ("BENIGN", "Normal Traffic", ...)
FS_CHUNK_ROWS   = 200_000   # read large files in chunks; keeps peak memory bounded

if QUICK:
    PROBLEMS = ["sphere","rastrigin","happycat","schwefel"]
    DIMS, ADAPT_DIMS = [10], [10]
    SEEDS, ITERS, REF_ITERS, REF_SEEDS = list(range(6)), 120, 400, list(range(3))
    FS_POP, FS_ITERS, FS_SEEDS = 12, 15, list(range(3))
    FS_REF_ITERS, FS_REF_SEEDS, FS_FIT_ROWS = 30, list(range(2)), 700

assert EXPLORE_LEN < COOLDOWN, "exploration boost must not outlast the cooldown"

# Part B controllers. The boost and cooldown are both scaled to the short run, and the
# boost must end before the controller can fire again, or exploration never stops.
# Defined after the QUICK block so QUICK's FS_ITERS is respected.
FS_EXPLORE_LEN = 3                                   # ~9% of a 35-iter run (Part A: 15/200 = 7.5%)
FS_COOLDOWN    = max(FS_ITERS // 6, FS_EXPLORE_LEN + 1)
assert FS_EXPLORE_LEN < FS_COOLDOWN, "Part B: exploration boost must not outlast the cooldown"

# Part B controller cadence, scaled to a 35-iteration run (Part A's WARMUP=40 never fires here)
FS_WARMUP  = 10
FS_CHECK   = 3
FS_MINHIST = 10

assert 0 < FS_LOW_Q < FS_HIGH_Q < 1, "Part B labelling bands must satisfy 0 < LOW < HIGH < 1"

os.makedirs(OUT, exist_ok=True)   # needs os imported; add "import os" at the top of this cell if it is not already imported earlier

print(f"Part A: {len(PROBLEMS)*len(DIMS)*len(OPTIMIZERS)*len(SEEDS)} baseline runs, "
      f"{len(OPTIMIZERS)} optimizers")
print(f"Part B: CICIDS2017 {'ON' if RUN_CICIDS else 'OFF'} | labelling bands "
      f"{FS_LOW_Q:.2f}/{FS_HIGH_Q:.2f} | seeds per optimizer {len(FS_SEEDS)}")
print(f"operating threshold: RISK_THR = THR_MAIN = {RISK_THR}")
print(f"output folder: {OUT}")
# ============================================================================
# Notebook cell 15
# ============================================================================
def make_headline(**kw):
    """RAW diagnosis model. 100 iterations is where validation AUROC peaks
    (complexity curve); beyond that, log-loss rises while AUROC stays flat.
    Its predict_proba output is a SCORE, not a calibrated probability: the scale
    varies between training folds, so a probability threshold is not transferable
    across them. Use make_calibrated() wherever a threshold is applied."""
    return HistGradientBoostingClassifier(max_iter=100, random_state=0, **kw)

from sklearn.calibration import CalibratedClassifierCV

def make_calibrated(**kw):
    """Headline model wrapped in Platt (sigmoid) calibration.

    Why: the per-fold F1-optimal thresholds from the RAW model ranged 0.05 to 0.74
    (sd 0.25 on a mean of 0.32), with four of ten folds pinned to the grid floor.
    That spread is the score SCALE moving between folds, not the decision boundary.
    Sigmoid calibration is monotonic, so AUROC is unchanged, but the thresholds
    become comparable and a single operating point becomes meaningful.

    The calibrator is fitted by internal CV on the TRAINING rows only, so no
    held-out problem informs its own calibration. Limitation to state: that internal
    CV is stratified, not grouped by problem, so the calibration map is fitted on
    folds that mix problems."""
    return CalibratedClassifierCV(make_headline(**kw), method="sigmoid", cv=5)


def base_max_iter(model):
    """max_iter of the underlying HistGradBoost, wrapped or not.

    CalibratedClassifierCV.get_params() has no "max_iter" of its own - the base
    estimator's parameters appear under the "estimator__" prefix - so a plain
    get_params()["max_iter"] returns None for a calibrated model and any assertion
    built on it fails even though the model is correct."""
    p = model.get_params()
    return p.get("max_iter", p.get("estimator__max_iter"))


def is_calibrated(model):
    return isinstance(model, CalibratedClassifierCV)

# ============================================================================
# Notebook cell 18
# ============================================================================
import numpy as np

# ---- Benchmarks: 10 minimisation problems with known optima ----
# Each function accepts a population of shape (n, d) or a single point of shape (d,).

def sphere(x):
    return np.sum(x**2, axis=-1)

def rastrigin(x):
    return 10*x.shape[-1] + np.sum(x**2 - 10*np.cos(2*np.pi*x), axis=-1)

def rosenbrock(x):
    return np.sum(100*(x[..., 1:] - x[..., :-1]**2)**2 + (1 - x[..., :-1])**2, axis=-1)

def ackley(x):
    d = x.shape[-1]
    return (-20*np.exp(-0.2*np.sqrt(np.sum(x**2, axis=-1)/d))
            - np.exp(np.sum(np.cos(2*np.pi*x), axis=-1)/d) + 20 + np.e)

def griewank(x):
    d = x.shape[-1]
    i = np.arange(1, d+1)
    return np.sum(x**2, axis=-1)/4000 - np.prod(np.cos(x/np.sqrt(i)), axis=-1) + 1

def schwefel(x):
    d = x.shape[-1]
    return 418.9829*d - np.sum(x*np.sin(np.sqrt(np.abs(x))), axis=-1)

def happycat(x):
    d = x.shape[-1]
    s2 = np.sum(x**2, axis=-1)
    s1 = np.sum(x, axis=-1)
    return np.abs(s2 - d)**0.25 + (0.5*s2 + s1)/d + 0.5

def weierstrass(x, a=0.5, b=3.0, kmax=20):
    x = np.asarray(x)
    d = x.shape[-1]
    k = np.arange(kmax + 1)
    ak, bk = a**k, b**k
    # x[..., None] has shape (..., d, 1), so the sum over the k axis handles both shapes
    inner = np.sum(ak*np.cos(2*np.pi*bk*(x[..., None] + 0.5)), axis=-1)   # shape (..., d)
    return np.sum(inner, axis=-1) - d*np.sum(ak*np.cos(np.pi*bk))

def schaffer(x):
    s = np.sqrt(x[..., :-1]**2 + x[..., 1:]**2)
    # sin**2, not sin: with plain sin the bracket vanishes wherever sin = -1, which
    # creates a shell of spurious global optima (f = 7e-19 at x = (7.43e-6, 0)) that
    # SOLVED_TOL = 1e-9 counts as solved. sin**2 keeps the minimum unique at the origin.
    return (np.mean(np.sqrt(s)*(np.sin(50*s**0.2)**2 + 1), axis=-1))**2

def salomon(x):
    n = np.sqrt(np.sum(x**2, axis=-1))
    return 1 - np.cos(2*np.pi*n) + 0.1*n


class Counted:
    """Wraps an objective and counts every individual evaluated.
    A population of n points counts as n evaluations, so the equal-budget comparison
    counts individuals, not calls."""
    def __init__(self, fn):
        self.fn = fn
        self.evals = 0
    def __call__(self, x):
        x = np.asarray(x)
        n = x.shape[0] if x.ndim > 1 else 1
        self.evals += n
        return self.fn(x)


BENCHMARKS = {
    "sphere":      dict(fn=sphere,      bounds=(-100, 100),   fopt=0.0, kind="unimodal"),
    "rosenbrock":  dict(fn=rosenbrock,  bounds=(-5, 10),      fopt=0.0, kind="valley"),
    "rastrigin":   dict(fn=rastrigin,   bounds=(-5.12, 5.12), fopt=0.0, kind="multimodal"),
    "ackley":      dict(fn=ackley,      bounds=(-32, 32),     fopt=0.0, kind="multimodal"),
    "griewank":    dict(fn=griewank,    bounds=(-600, 600),   fopt=0.0, kind="multimodal"),
    "schwefel":    dict(fn=schwefel,    bounds=(-500, 500),   fopt=0.0, kind="deceptive"),
    "happycat":    dict(fn=happycat,    bounds=(-2, 2),       fopt=0.0, kind="shell"),
    "weierstrass": dict(fn=weierstrass, bounds=(-0.5, 0.5),   fopt=0.0, kind="rugged"),
    "schaffer":    dict(fn=schaffer,    bounds=(-100, 100),   fopt=0.0, kind="rugged"),
    "salomon":     dict(fn=salomon,     bounds=(-100, 100),   fopt=0.0, kind="ring"),
}

# Location of the optimum for each function. Schwefel's is given to full precision,
# because its optimum value is sensitive to rounding at d = 30.
XOPT = {"sphere": 0.0, "rosenbrock": 1.0, "rastrigin": 0.0, "ackley": 0.0, "griewank": 0.0,
        "schwefel": 420.96874636, "happycat": -1.0, "weierstrass": 0.0,
        "schaffer": 0.0, "salomon": 0.0}

rng_chk = np.random.default_rng(0)
for name, b in BENCHMARKS.items():
    for d in (10, 30):
        # 1. the stated optimum must evaluate to fopt
        f_opt = float(b["fn"](np.full((1, d), XOPT[name]))[0])
        assert abs(f_opt - b["fopt"]) < 1e-3, f"{name} d={d}: optimum gives {f_opt}, expected {b['fopt']}"
        # 2. no point may evaluate below fopt (the optimum is the minimum)
        lo, hi = b["bounds"]
        pts = rng_chk.uniform(lo, hi, size=(200, d))
        assert np.all(b["fn"](pts) >= b["fopt"] - 1e-9), f"{name} d={d}: a random point is below fopt"

# 3. single-point and population inputs must agree
x1 = np.linspace(-1, 1, 10)
assert abs(float(weierstrass(x1)) - float(weierstrass(x1[None, :])[0])) < 1e-9, "weierstrass shape mismatch"

print(f"{len(BENCHMARKS)} benchmarks: optima verified at d=10 and d=30, minimum checked on 200 random points each")
# ============================================================================
# Notebook cell 20
# ============================================================================
# ---- Trajectory recorder and featurizer (features only; labels come from outcomes elsewhere) ----
import numpy as np, pandas as pd

class TrajectoryRecorder:
    """Per-iteration search indicators. These are FEATURES, never labels.
    The population subsample uses an injected, seeded generator, so features depend only on
    the run's seed."""
    def __init__(self, bounds, dim, rng=None):
        self.lo, self.hi = bounds
        self.dim = dim
        self.diag = np.sqrt(dim) * (self.hi - self.lo)
        self.rows = []
        self._prev_best = np.inf
        self._stagnant = 0
        self._d0 = None
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def record(self, it, pop, fit, nfe):
        best = float(np.min(fit))
        improved = best < self._prev_best - 1e-12
        self._stagnant = 0 if improved else self._stagnant + 1
        rel = 0.0 if not np.isfinite(self._prev_best) else \
              (self._prev_best - best) / (abs(self._prev_best) + 1e-12)
        self._prev_best = min(best, self._prev_best)

        cen = pop.mean(axis=0)
        div = float(np.mean(np.linalg.norm(pop - cen, axis=1)) / self.diag)
        if self._d0 is None:
            self._d0 = max(div, 1e-12)

        idx = self.rng.choice(len(pop), size=min(len(pop), 30), replace=False)
        sub = pop[idx]
        pw = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
        el = pop[int(np.argmin(fit))]

        # Exploratory landscape analysis measure (Mersmann et al. 2011): fitness-distance correlation
        d_el = np.linalg.norm(pop - el, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            fdc = (float(np.corrcoef(fit, d_el)[0, 1])
                   if np.std(fit) > 1e-12 and np.std(d_el) > 1e-12 else 0.0)
        if not np.isfinite(fdc):
            fdc = 0.0

        # Dispersion: spread of the best 10% of the population, relative to the subsample spread.
        # Note: the numerator uses the full top group, the denominator the 30-point subsample,
        # so the estimate is noisy when the top group is small (about 4 points at n=40).
        k = max(2, len(pop) // 10)
        top = pop[np.argsort(fit)[:k]]
        dtop = (np.linalg.norm(top[:, None, :] - top[None, :, :], axis=-1)[
                    np.triu_indices(len(top), 1)].mean() if len(top) > 1 else 0.0)
        dall = pw[np.triu_indices(len(sub), 1)].mean()
        disp = float(dtop / (dall + 1e-12))

        self.rows.append(dict(
            iteration=it, nfe=nfe, best_fitness=self._prev_best,
            mean_fitness=float(np.mean(fit)), std_fitness=float(np.std(fit)),
            diversity=div,
            diversity_ratio=div / self._d0,
            mean_pairwise_dist=float(pw[np.triu_indices(len(sub), 1)].mean() / self.diag),
            dist_to_elite=float(np.mean(np.linalg.norm(pop - el, axis=1)) / self.diag),
            coverage=float(np.mean(pop.max(axis=0) - pop.min(axis=0)) / (self.hi - self.lo)),
            redundancy=1.0 - len(np.unique(np.round(pop, 4), axis=0)) / len(pop),
            stagnation=self._stagnant,
            rel_improvement=float(max(rel, 0.0)), improved=int(improved),
            fdc=fdc, dispersion=disp))

    def to_frame(self):
        return pd.DataFrame(self.rows)


FEATURE_COLS = ["diversity", "diversity_ratio", "mean_pairwise_dist", "dist_to_elite",
                "coverage", "redundancy", "stagnation", "rel_improvement", "std_fitness",
                "improved", "fdc", "dispersion"]


def featurize(w):
    """ONE featurizer for both the offline model (first 50% of a run) and the online
    controller (iterations 0..t). Identical schema, so the two are comparable."""
    xs = np.arange(len(w))
    half = max(len(w) // 2, 1)
    early, late = w.iloc[:half], w.iloc[half:]
    row = {}
    for c in FEATURE_COLS:
        v = w[c].values
        row[f"{c}_mean"] = v.mean()
        row[f"{c}_last"] = v[-1]              # also gives fdc_last and dispersion_last
        row[f"{c}_slope"] = np.polyfit(xs, v, 1)[0] if len(w) > 1 else 0.0
        row[f"{c}_delta"] = late[c].mean() - early[c].mean()
    row["max_stagnation"] = w.stagnation.max()
    row["improve_rate"] = w.improved.mean()
    row["log_best_drop"] = np.log1p(max(w.best_fitness.iloc[0] - w.best_fitness.iloc[-1], 0))

    # Shape-aware summaries of the diversity ratio. A linear slope on an exponentially
    # decaying curve discards most of the signal, so the decay rate is used instead.
    dv = np.clip(w.diversity_ratio.values, 1e-9, None)
    if len(dv) > 3:
        row["div_decay_rate"] = float(np.polyfit(xs, np.log(dv), 1)[0])
        row["div_curvature"] = float(np.polyfit(xs, dv, 2)[0])
        below = np.flatnonzero(dv <= 0.5)
        # NaN means the ratio never fell to 0.5 in the window. It is kept distinct from a
        # run that fell at the last iteration, so the two cases are not confused.
        row["div_half_life"] = float(below[0] / len(dv)) if below.size else np.nan
        row["div_final_frac"] = float(dv[-1])
    else:
        row.update(div_decay_rate=0.0, div_curvature=0.0,
                   div_half_life=np.nan, div_final_frac=1.0)

    bf = w.best_fitness.values
    d = np.diff(bf)
    if len(d) > 5 and np.std(d[:-1]) > 1e-12 and np.std(d[1:]) > 1e-12:
        with np.errstate(invalid="ignore", divide="ignore"):
            ac = float(np.corrcoef(d[:-1], d[1:])[0, 1])
        row["fit_autocorr1"] = ac if np.isfinite(ac) else 0.0
        row["fit_step_cv"] = float(np.std(d) / (abs(np.mean(d)) + 1e-12))
    else:
        row.update(fit_autocorr1=0.0, fit_step_cv=0.0)

    # Burstiness needs at least two gaps between improvements to be defined
    imp = w.improved.values
    gaps = np.diff(np.flatnonzero(imp)) if imp.sum() > 2 else np.array([])
    row["improve_burstiness"] = float(np.std(gaps) / (np.mean(gaps) + 1e-12)) if gaps.size > 1 else 0.0

    # fdc_last and dispersion_last come from the loop above. Do not add them again:
    # a duplicate column double-counts in permutation importance.
    return row


# Smoke test only: confirms the code path runs. A constant table cannot detect a feature bug.
_smoke = pd.DataFrame([dict.fromkeys(FEATURE_COLS + ["best_fitness"], 1.0)] * 5)
print(f"{len(FEATURE_COLS)} base indicators -> {len(featurize(_smoke))} features (smoke test)")
# ============================================================================
# Notebook cell 22
# ============================================================================
# ---- Intervention mechanisms and the adaptive controller ----
# Every mechanism takes strength in [0, 1], scaled from the predicted risk.
import numpy as np, pandas as pd

def m_rediversify(pop, fit, rng, bounds, strength=1.0, archive=None):
    lo, hi = bounds
    k = max(1, int(len(pop) * 0.5 * strength))
    worst = np.argsort(fit)[-k:]
    pop = pop.copy()
    pop[worst] = rng.uniform(lo, hi, size=(k, pop.shape[1]))
    return pop, {}

def m_restart(pop, fit, rng, bounds, strength=1.0, archive=None):
    lo, hi = bounds
    keep = max(1, int(len(pop) * (1 - 0.9 * strength)))
    best = np.argsort(fit)[:keep]                  # best first
    new = rng.uniform(lo, hi, size=pop.shape)
    new[:keep] = pop[best]
    return new, {}

def m_perturb(pop, fit, rng, bounds, strength=1.0, archive=None):
    lo, hi = bounds
    b = int(np.argmin(fit))
    out = pop + rng.normal(0, 0.15 * strength * (hi - lo), size=pop.shape)
    out[b] = pop[b]                                # never perturb the elite
    return np.clip(out, lo, hi), {}

def m_explore(pop, fit, rng, bounds, strength=1.0, archive=None):
    # Changes operator strength in the optimizer, not the population
    return pop, {"explore_boost": float(strength)}

def m_elite_shell(pop, fit, rng, bounds, strength=1.0, archive=None):
    # Re-explore AROUND the elite instead of uniformly. Uniform re-diversification discards
    # the good region; this keeps it and resamples a shell whose radius scales with risk.
    lo, hi = bounds
    el = pop[int(np.argmin(fit))]
    k = max(1, int(len(pop) * 0.5 * strength))
    worst = np.argsort(fit)[-k:]
    pop = pop.copy()
    r = (0.05 + 0.45 * strength) * (hi - lo)
    step = rng.normal(0, 1, size=(k, pop.shape[1]))
    step /= (np.linalg.norm(step, axis=1, keepdims=True) + 1e-12)
    pop[worst] = np.clip(el + step * r * rng.random((k, 1)), lo, hi)
    return pop, {}

def m_archive_inject(pop, fit, rng, bounds, strength=1.0, archive=None):
    # Re-seed from previously discovered elites. Returns the name it actually used.
    if not archive:
        pop2, sig = m_elite_shell(pop, fit, rng, bounds, strength)
        return pop2, {"used": "elite_shell"}
    k = max(1, int(len(pop) * 0.4 * strength))
    worst = np.argsort(fit)[-k:]
    pop = pop.copy()
    src = np.array([archive[i] for i in rng.integers(0, len(archive), k)])
    jit = rng.normal(0, 0.05 * (bounds[1] - bounds[0]), size=src.shape)
    pop[worst] = np.clip(src + jit, bounds[0], bounds[1])
    return pop, {"used": "archive"}

MECHANISMS = {"rediversify": m_rediversify, "restart": m_restart,
              "perturb": m_perturb, "explore": m_explore,
              "elite_shell": m_elite_shell, "archive": m_archive_inject}


class Controller:
    """Adaptive controller. mode='model' fires on predicted risk; mode='random' fires on a
    random trigger at a fixed rate (the matched control); mode='off' never fires."""
    # NOTE: threshold=RISK_THR is bound when THIS CELL runs. If you change RISK_THR
    # later you MUST re-run this cell, or every controller keeps the old threshold.
    # The adaptive-arms cell asserts that the bound default still matches RISK_THR.
    # max_it caps the last iteration at which the controller may fire. The window
    # model is trained on t = MIN_HISTORY .. int(ITERS*WINDOW_MAX_FRAC); beyond that
    # it is extrapolating. None = no cap (the behaviour used for the current results).
    def __init__(self, model, fc, bounds, threshold=RISK_THR, warmup=WARMUP,
                 check_every=CHECK_EVERY, cooldown=COOLDOWN,
                 mechanisms=("rediversify",), mode="model", rng=None, fire_rate=None,
                 min_history=MIN_HISTORY, verbose=False, max_it=None):
        if mode == "random" and fire_rate is None:
            raise ValueError("mode='random' needs fire_rate, the matched firing probability")
        if mode not in ("model", "random", "off"):
            raise ValueError(f"unknown mode {mode!r}")
        if rng is None:
            raise ValueError("pass an explicit seeded rng: a shared default stream breaks run independence")
        self.model, self.fc, self.bounds = model, fc, bounds
        self.thr, self.warmup = threshold, warmup
        self.check_every, self.cooldown = check_every, cooldown
        self.mechs, self.mode = list(mechanisms), mode
        self.rng = rng
        self.fire_rate = fire_rate
        self.min_history = min_history
        self.verbose = verbose                     # diagnostic prints: off for batch runs
        self.max_it = max_it                       # last iteration allowed to fire
        self.last_fire = -10**9
        self.events = []
        self.archive = []

    def step(self, it, pop, fit, hist):
        if self.mode == "off":
            return pop, {}
        if len(self.archive) < 40 and it % 10 == 0:
            self.archive.append(pop[int(np.argmin(fit))].copy())
        if it < self.warmup or len(hist) < self.min_history:
            return pop, {}
        if self.max_it is not None and it > self.max_it:
            return pop, {}                         # outside the model's trained window
        if it - self.last_fire < self.cooldown or it % self.check_every:
            return pop, {}

        if self.mode == "random":
            fire, risk = (self.rng.random() < self.fire_rate), np.nan
            # The random control draws its strength from the learned arm's own distribution,
            # so it is matched on intervention strength as well as firing rate.
            strength = float(self.rng.choice(self._strength_pool)) if getattr(self, "_strength_pool", None) \
                       else 1.0
        else:
            x = pd.DataFrame([featurize(pd.DataFrame(hist))])[self.fc].values
            risk = float(self.model.predict_proba(x)[0, 1])
            fire = risk > self.thr
            if self.verbose and (fire or risk > 0.999):
                print(f"it {it} | risk {risk:.3f} | features:",
                      {c: round(float(v), 3) for c, v in zip(self.fc, x[0])})
            # scale the response to the evidence: a 0.56 risk should not trigger the
            # same disruption as a 0.95 risk
            strength = float(np.clip((risk - self.thr) / max(1 - self.thr, 1e-6), 0.15, 1.0))

        if not fire:
            return pop, {}
        name = self.mechs[len(self.events) % len(self.mechs)]
        pop, sig = MECHANISMS[name](pop, fit, self.rng, self.bounds,
                                    strength=strength, archive=self.archive)
        self.last_fire = it
        self.events.append(dict(iteration=it, mechanism=name,
                                used=sig.get("used", name), risk=risk, strength=strength))
        return pop, sig

print("controller and mechanisms defined")
# ============================================================================
# Notebook cell 24
# ============================================================================
import itertools
import numpy as np, pandas as pd
from joblib import Parallel, delayed

# ---- Optimizers and the parallel batch runner ----
# Intervention contract (applies to all four optimizers):
#   1. The controller may replace the population before the optimizer's own update.
#   2. Any replaced population is re-scored, so fit is always current.
#   3. Those re-scores are evaluations, so an adaptive run uses more evaluations than the
#      baseline by POP_SIZE per fire. This is recorded (extra_evals) and compared against the
#      matched-budget baseline, not hidden.

def _diversity(pop):
    """Mean distance to the population centroid. Used only to measure intervention survival."""
    return float(np.mean(np.linalg.norm(pop - pop.mean(axis=0), axis=1)))

def run_ga(fn, bounds, dim, pop_size=POP_SIZE, iters=ITERS, seed=0, controller=None,
           cx_rate=0.9, mut_rate=0.1, tourn=3, elite=2):
    counter = Counted(fn); fn = counter
    rng = np.random.default_rng(seed); lo, hi = bounds
    pop = rng.uniform(lo, hi, size=(pop_size, dim)); fit = fn(pop)
    rec = TrajectoryRecorder(bounds, dim, rng=np.random.default_rng(seed + 90_000))
    sigma0 = 0.1 * (hi - lo); boost = 0.0
    for it in range(1, iters + 1):
        if controller is not None:
            old = pop; pop, sig = controller.step(it, pop, fit, rec.rows)
            if not np.array_equal(old, pop):
                fit = fn(pop)                      # re-score: counts toward evaluations
            if sig.get("explore_boost"): boost = EXPLORE_LEN
        sigma = sigma0 * (EXPLORE_SIGMA if boost > 0 else 1.0)
        mr = min(mut_rate * (EXPLORE_MUT if boost > 0 else 1.0), 0.5)
        boost = max(boost - 1, 0)
        order = np.argsort(fit); new = [pop[order[i]].copy() for i in range(elite)]
        while len(new) < pop_size:
            par = []
            for _ in range(2):
                c = rng.integers(0, pop_size, tourn); par.append(pop[c[np.argmin(fit[c])]])
            a, b = par[0].copy(), par[1].copy()
            if rng.random() < cx_rate:
                al = rng.random(dim); a, b = al * a + (1 - al) * b, al * b + (1 - al) * a
            for ch in (a, b):
                m = rng.random(dim) < mr
                ch[m] += rng.normal(0, sigma, m.sum()); np.clip(ch, lo, hi, out=ch)
                if len(new) < pop_size: new.append(ch)
        pop = np.array(new); fit = fn(pop)
        rec.record(it, pop, fit, counter.evals)
    return rec.to_frame()

def run_pso(fn, bounds, dim, pop_size=POP_SIZE, iters=ITERS, seed=0, controller=None,
            w=0.72, c1=1.49, c2=1.49):
    counter = Counted(fn); fn = counter
    rng = np.random.default_rng(seed); lo, hi = bounds
    pop = rng.uniform(lo, hi, size=(pop_size, dim))
    vel = rng.uniform(-(hi - lo) * 0.1, (hi - lo) * 0.1, size=(pop_size, dim))
    fit = fn(pop)
    pbest, pbest_f = pop.copy(), fit.copy()
    g = int(np.argmin(fit)); gbest, gbest_f = pop[g].copy(), fit[g]
    rec = TrajectoryRecorder(bounds, dim, rng=np.random.default_rng(seed + 90_000))
    vmax = 0.2 * (hi - lo); boost = 0.0
    for it in range(1, iters + 1):
        if controller is not None:
            old = pop; pop, sig = controller.step(it, pop, fit, rec.rows)
            moved = np.any(pop != old, axis=1)
            if moved.any():
                vel[moved] = rng.uniform(-vmax, vmax, size=(moved.sum(), dim))
                fit = fn(pop)                      # re-score: counts toward evaluations
                pbest[moved], pbest_f[moved] = pop[moved], fit[moved]
            if sig.get("explore_boost"): boost = EXPLORE_LEN
        w_eff = min(w * (EXPLORE_W if boost > 0 else 1.0), 0.95); boost = max(boost - 1, 0)
        r1, r2 = rng.random((pop_size, dim)), rng.random((pop_size, dim))
        vel = w_eff * vel + c1 * r1 * (pbest - pop) + c2 * r2 * (gbest - pop)
        np.clip(vel, -vmax, vmax, out=vel); pop = np.clip(pop + vel, lo, hi)
        fit = fn(pop)
        imp = fit < pbest_f; pbest[imp], pbest_f[imp] = pop[imp], fit[imp]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f: gbest, gbest_f = pbest[g].copy(), pbest_f[g]
        rec.record(it, pop, fit, counter.evals)
    return rec.to_frame()

def run_de(fn, bounds, dim, pop_size=POP_SIZE, iters=ITERS, seed=0, controller=None,
           F=0.5, CR=0.9):
    counter = Counted(fn); fn = counter
    rng = np.random.default_rng(seed); lo, hi = bounds
    pop = rng.uniform(lo, hi, size=(pop_size, dim)); fit = fn(pop)
    rec = TrajectoryRecorder(bounds, dim, rng=np.random.default_rng(seed + 90_000)); boost = 0.0
    for it in range(1, iters + 1):
        if controller is not None:
            old = pop; pop, sig = controller.step(it, pop, fit, rec.rows)
            if not np.array_equal(old, pop):
                fit = fn(pop)                      # re-score: counts toward evaluations
            if sig.get("explore_boost"): boost = EXPLORE_LEN
        F_eff = F * (EXPLORE_SIGMA if boost > 0 else 1.0); boost = max(boost - 1, 0)
        idx = np.arange(pop_size)
        r = np.array([rng.choice(idx[idx != i], 3, replace=False) for i in idx])
        donor = np.clip(pop[r[:, 0]] + F_eff * (pop[r[:, 1]] - pop[r[:, 2]]), lo, hi)
        cross = rng.random((pop_size, dim)) < CR
        cross[np.arange(pop_size), rng.integers(0, dim, pop_size)] = True
        trial = np.where(cross, donor, pop)
        tf = fn(trial)
        im = tf < fit; pop[im], fit[im] = trial[im], tf[im]
        rec.record(it, pop, fit, counter.evals)
    return rec.to_frame()

def run_gwo(fn, bounds, dim, pop_size=POP_SIZE, iters=ITERS, seed=0, controller=None):
    counter = Counted(fn); fn = counter
    rng = np.random.default_rng(seed); lo, hi = bounds
    pop = rng.uniform(lo, hi, size=(pop_size, dim)); fit = fn(pop)
    rec = TrajectoryRecorder(bounds, dim, rng=np.random.default_rng(seed + 90_000)); boost = 0.0
    pending = None                                 # diversity right after an intervention, awaiting the update
    for it in range(1, iters + 1):
        if controller is not None:
            old = pop; pop, sig = controller.step(it, pop, fit, rec.rows)
            if not np.array_equal(old, pop):
                fit = fn(pop)                      # re-score: counts toward evaluations
                pending = (it, _diversity(pop))
            if sig.get("explore_boost"): boost = EXPLORE_LEN
        a = 2 - 2 * it / iters
        a = min(a * (EXPLORE_SIGMA if boost > 0 else 1.0), 2.0); boost = max(boost - 1, 0)
        o = np.argsort(fit); leads = (pop[o[0]], pop[o[1]], pop[o[2]])
        Xs = []
        for L in leads:
            A = 2 * a * rng.random((pop_size, dim)) - a; Cc = 2 * rng.random((pop_size, dim))
            Xs.append(L - A * np.abs(Cc * L - pop))
        pop = np.clip((Xs[0] + Xs[1] + Xs[2]) / 3.0, lo, hi)
        fit = fn(pop)
        rec.record(it, pop, fit, counter.evals)
        # Survival check: GWO rebuilds the population from its three leaders, so an intervention
        # can be overwritten in the same iteration. Record how much diversity remains after the update.
        if pending is not None and pending[0] == it:
            retained = _diversity(pop) / max(pending[1], 1e-12)
            rec.rows[-1]["retained"] = retained
            pending = None
    return rec.to_frame()

OPT = {"GA": run_ga, "PSO": run_pso, "DE": run_de, "GWO": run_gwo}

# ---- Parallel batch runner. Each run is seeded, so results match the serial version. ----
def _one_run(p, d, o, s, factory, iters, tag):
    b = BENCHMARKS[p]
    ctrl = factory(p, d, o, s) if factory else None
    tr = OPT[o](b["fn"], b["bounds"], d, iters=iters, seed=s, controller=ctrl)
    tr["problem"], tr["dim"], tr["optimizer"], tr["seed"] = p, d, o, s
    tr["run_id"] = f"{p}_d{d}_{o}_s{s}"; tr["strategy"] = tag
    tr["intervened"] = 0; tr["n_interventions"] = 0
    if ctrl is not None:
        tr["n_interventions"] = len(ctrl.events)
        tr.loc[tr.iteration.isin([e["iteration"] for e in ctrl.events]), "intervened"] = 1
        # Strength of each intervention, kept per run so the random control can be matched
        # on strength as well as on firing rate (see make_factory(strength_pool=...)).
        tr["fire_strength"] = np.nan
        for e in ctrl.events:
            tr.loc[tr.iteration == e["iteration"], "fire_strength"] = e.get("strength", np.nan)
    # Evaluation budget. The baseline spends POP_SIZE*(iters+1) evaluations. Adaptive runs
    # spend more by POP_SIZE per fire, so the comparison must use the matched-budget baseline.
    nfe_final = int(tr.nfe.max())
    tr["nfe_final"] = nfe_final
    tr["extra_evals"] = nfe_final - POP_SIZE * (iters + 1)
    return tr

def run_batch(problems, dims, opts, seeds, iters, factory=None, tag="baseline", n_jobs=2):
    jobs = list(itertools.product(problems, dims, opts, seeds))
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_one_run)(p, d, o, s, factory, iters, tag) for p, d, o, s in jobs)
    return pd.concat(out, ignore_index=True)

# ---- Reports: call these after a batch run ----
def budget_report(df):
    """Per strategy and optimizer: runs, runs with at least one intervention, mean extra evaluations."""
    runs = df.drop_duplicates("run_id")
    return runs.groupby(["strategy", "optimizer"]).agg(
        runs=("run_id", "nunique"),
        runs_intervened=("n_interventions", lambda s: int((s > 0).sum())),
        mean_extra_evals=("extra_evals", "mean")).round(1)

def gwo_retention_report(df, threshold=0.9):
    """Share of GWO interventions whose diversity survives the same-iteration position update."""
    if "retained" not in df.columns:
        return "no GWO interventions recorded"
    g = df[(df.optimizer == "GWO") & df.retained.notna()]
    if g.empty:
        return "no GWO interventions recorded"
    return (f"GWO interventions: {len(g)} | retained (>= {threshold:.0%} of diversity after the "
            f"intervention): {(g.retained >= threshold).mean():.2f}")

print("optimizers, batch runner and reports defined")
# ============================================================================
# Notebook cell 27, steps 1 to 6: the optimum shift of the Part A benchmarks.
# Step 7 (a pre-flight batch proving the shift reaches worker processes) and the manifest
# write are left out: run at import time they would start a batch in every worker.
# ============================================================================
# ============================================================================
#  SCOPE C — shifted-benchmark re-run.  INSERT THIS CELL, THEN "RUN AFTER".
#
#  WHERE: immediately after the optimizers cell — the one that prints
#         "optimizers, batch runner and reports defined"  (cell 21).
#         It must come AFTER BENCHMARKS, OPT, run_batch and OUT are defined,
#         and BEFORE the trajectories cell.
#
#  THEN:  Runtime -> "Run after" from this cell. Let it run to the end.
#
#  SAFETY: writes to a NEW Drive folder. Your existing thesis_results_v35 is
#          never opened for writing by this run.
# ============================================================================
import os, numpy as np, pandas as pd

SHIFT_FRAC   = 0.20                      # same 20% used by the Table 4.6 check
SHIFTED_TAG  = "thesis_results_v36_timing"

# ---------------------------------------------------------------- 1. guard
_orig_out = OUT
assert "RESULTS_TAG" in globals() and "DRIVE_ROOT" in globals(), \
    "run the Drive-mount cell first"
assert SHIFTED_TAG != RESULTS_TAG, "shifted tag must differ from the original"

# ------------------------------------------------- 2. picklable shifted fn
# A class, not a lambda: run_batch sends this to loky worker processes, and a
# named class pickles reliably where a closure is at the mercy of cloudpickle.
class ShiftedBenchmark:
    __slots__ = ("fn", "off", "name")
    def __init__(self, fn, off, name):
        self.fn, self.off, self.name = fn, off, name
    def __call__(self, x):
        return self.fn(np.asarray(x) - self.off)
    def __repr__(self):
        return f"<shifted {self.name} by {self.off:g}>"

# ------------------------------------------- 3. find the origin-centred set
_probe_d = DIMS[0]
origin_centred = []
for p, b in BENCHMARKS.items():
    z = np.zeros((1, _probe_d))
    try:
        if abs(float(np.ravel(b["fn"](z))[0]) - float(b["fopt"])) < 1e-6:
            origin_centred.append(p)
    except Exception as e:
        print(f"  {p}: could not evaluate at the origin ({type(e).__name__})")
print("origin-centred benchmarks:", origin_centred)
assert origin_centred, "nothing to shift"

# ------------------------------------------------------- 4. apply the shift
# Only the origin-centred ones are shifted. rosenbrock, schwefel and happycat
# already have displaced optima and shifting them could push the optimum
# outside the bounds.
manifest = []
for p in origin_centred:
    b = BENCHMARKS[p]
    lo, hi = b["bounds"]
    off = SHIFT_FRAC * (hi - lo)
    assert lo < off < hi, f"{p}: shifted optimum {off:.4g} outside bounds [{lo}, {hi}]"
    fn_new = ShiftedBenchmark(b["fn"], off, p)
    # the shift must move the optimum's LOCATION without changing its VALUE
    for d in DIMS:
        z = np.full((1, d), off)
        got = float(np.ravel(fn_new(z))[0])
        assert abs(got - float(b["fopt"])) < 1e-6, \
            f"{p} d={d}: shifted optimum value {got:.3g} != fopt {b['fopt']}"
    BENCHMARKS[p] = {**b, "fn": fn_new}          # replace in place
    manifest.append(dict(problem=p, bounds=f"[{lo}, {hi}]", offset=round(off, 4),
                         optimum_was="origin", optimum_now=f"{off:g} in every axis"))

for p in BENCHMARKS:
    if p not in origin_centred:
        manifest.append(dict(problem=p, bounds=str(BENCHMARKS[p]["bounds"]),
                             offset=0.0, optimum_was="displaced",
                             optimum_now="unchanged"))

MAN = pd.DataFrame(manifest).set_index("problem").loc[list(BENCHMARKS)]
print("\nshift manifest:")
print(MAN.to_string())

# -------------------------------------- 5. no benchmark is origin-centred now
_still = [p for p, b in BENCHMARKS.items()
          if abs(float(np.ravel(b["fn"](np.zeros((1, _probe_d))))[0]) - float(b["fopt"])) < 1e-6]
assert not _still, f"still origin-centred after shifting: {_still}"
print("\nno benchmark now has its optimum at the origin:", not _still)

# ------------------------------------------------ 6. repoint every output path
RESULTS_TAG = SHIFTED_TAG
OUT         = f"{DRIVE_ROOT}/{RESULTS_TAG}"
DRIVE_DIR   = OUT
os.makedirs(OUT, exist_ok=True)
assert os.path.abspath(OUT) != os.path.abspath(_orig_out), "OUT did not move"
print(f"\noriginal results (untouched): {_orig_out}")
print(f"this run writes to:           {OUT}")
