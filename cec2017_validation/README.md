# CEC2017 external validation

Scripts behind the CEC2017 results in Section IV-E and the last row of Table III of
*Trajectory-Based Prediction of Poor Outcomes in Population Metaheuristics: Evaluating
Learned Triggers Against Progressively Matched Controls*.

The main notebook in this repository produces the Part A and Part B results. The CEC2017
analysis was run separately on the same code, and this folder reproduces it.

## What it does

The frozen controller from Part A was applied to the CEC2017 suite (F1 to F29 as provided
by opfunu 1.0.1) at 30 dimensions: 29 functions × 4 optimizers × 12 seeds = 1,392 runs per arm.

Two corrections were made before the figures in the paper were computed:

- **Four functions are excluded.** On F9, F15, F19 and F21, opfunu 1.0.1 returns values
  below the published optimum inside the search box, so these functions do not attain their
  minimum at the stated point. In 41 of the 1,392 baseline runs the search ended below the
  published optimum, by up to 2,684 on F9. Every reported figure uses the other 25
  functions (1,200 runs per arm); on those, no run of any arm ends below its optimum.
- **The timing control is count-matched.** For each learned run, the control fires the elite
  shell at full strength exactly as many times as that run fired, at a schedule drawn
  uniformly from the placements the gate allows. Firing count and evaluation budget are
  identical to the learned run's by construction; only the moments differ.

## Files

| File | Purpose |
|---|---|
| `framework_core.py` | Core definitions copied verbatim from notebook cells 6, 13, 15, 18, 20, 22, 24 and steps 1 to 6 of cell 27: the run harness, optimizers, mechanisms, recorder and featurizer, the diagnosis model, and the shift of the Part A optima |
| `cec_common.py` | Registers opfunu's CEC2017 F1–F29 with that harness; shared helpers |
| `01_reproduce_baseline.py` | Re-runs the 1,392 baseline runs and checks every recorded value against the stored runs |
| `02_count_matched_control.py` | Runs the count-matched random-timing control |
| `03_window_model_auroc.py` | Rebuilds the controller's window model from Part A and scores it on CEC2017 |
| `04_contrasts.py` | The mechanism and timing contrasts, run level and function level |
| `05_opfunu_below_optimum.py` | Shows directly that opfunu 1.0.1 goes below the published optimum on F9 and F21 |
| `results/cec2017_25_functions_contrasts.csv` | Both contrasts for each of the 25 functions, as reported |

## Data needed

The scripts read the stored CEC2017 run files, which are too large for this repository:

- `cec_baseline.parquet`, `cec_elite_shell.parquet`, `cec_matched_elite_shell.parquet`
  (one folder, passed as `--data`)
- `labels.csv`, the 499 labeled Part A runs from the study's results (script 03 only)

## Running

```bash
pip install -r requirements.txt
python 01_reproduce_baseline.py   --data <CEC folder>                       # about 15 min
python 02_count_matched_control.py --data <CEC folder> --out outputs        # about 15 min
python 03_window_model_auroc.py    --data <CEC folder> --labels labels.csv   # about 3 min
python 04_contrasts.py             --data <CEC folder> --control outputs
python 05_opfunu_below_optimum.py
```

Times are for two CPU cores. Add `--functions cec_f1 cec_f3` to scripts 01 and 02 for a
quick test on a few functions (under a minute each). Every run and every control schedule is
seeded, so results repeat exactly in the same environment.

Importing `framework_core` replays the notebook's set-up messages, including the shift
manifest of the Part A benchmarks and a placeholder threshold of 0.75. These scripts do not
use that threshold: the controller's committed threshold of 0.229 is already in the stored
learned arm.

## Expected results (25 functions)

| Result | Value |
|---|---|
| Window-model AUROC | 0.790 [0.725, 0.854], 5,418 decision windows of 602 labeled runs |
| Mechanism: learned vs budget-matched baseline | −0.0045 [−0.0074, −0.0019], better on 17 of 25 functions |
| Timing: learned vs count-matched random | +0.0019 [+0.0008, +0.0032], learned better on 3 of 25 functions, sign-flip p = 0.0002 |
| Timing, run level (Table III) | 1,200 pairs, r = +0.207, 835 untied pairs |

Negative values favor the learned arm. Intervals are grouped-bootstrap 95% intervals with
the function as the unit.

## Environment

Use the versions in `requirements.txt`, which are the study's (Python 3.13, NumPy 2.4.6,
pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, joblib 1.6.0, opfunu 1.0.1).

- **Scripts 01, 02 and 04** were run with NumPy 2.5.3 and pandas 3.0.5. In that environment
  script 01 reproduces the stored CEC2017 baseline, which was produced with the study's
  versions, exactly (largest relative difference 4.9 × 10⁻¹⁶), so the optimizer runs do not
  depend on the difference. The count-matched control used in the paper was produced there.
- **Script 03** depends on the versions. It gives the reported 0.790 with the study's versions
  and 0.797 with NumPy 2.5.3 and pandas 3.0.5, because the calibrated classifier is refitted
  and small numerical differences change it.
- **Script 03 needs no opfunu**, since it reads the stored runs and evaluates no CEC2017 function.

## Tested

Before release, each script was run and checked against the results in the paper:

- 01: on two functions, every recorded value equals the stored baseline.
- 02: on two functions, every recorded value equals the control used in the paper.
- 03: in full, with the study's versions, it gives 0.7904.
- 04: in full, every figure and the results table match.
- 05: in full.
