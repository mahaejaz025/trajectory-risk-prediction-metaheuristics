Early Warning and Correction of Premature Convergence in Population Metaheuristics

Analysis code for the thesis of the same subject. One notebook runs both parts of the study end to end: the benchmark experiments (Part A) and the CICIDS2017 feature-selection case study (Part B).

What is here
File	Contents
full_framework.ipynb	The complete study. Every result in the thesis comes from this notebook.
README.md	This file.

Result files are not committed. The notebook writes them to the output folder named in its first configuration cell (see below), and they total several gigabytes.

Requirements

The run reported in the thesis used Google Colab with the following:

Python          3.13.18
scikit-learn    1.6.1
xgboost         3.4.1
numpy           2.4.6
pandas          2.2.3

Hardware for the timing results in Section 4.14: 2 logical cores, 13.6 GB RAM. The computational-cost figures are hardware-dependent; nothing else in the study is.

Running it
Open the notebook in Colab (or a local Jupyter with the versions above).
Set the output folder. The first configuration cell is the single place the results directories are named; every other cell derives its paths from it. Change it to a folder you can write to.
Provide the dataset for Part B. Download the cleaned CICIDS2017 derivative (see Data below) and place it where the Part B loader expects it, or set Part B to off in the configuration cell to run Part A alone.
Run all cells in order.

Expect roughly 3 hours for Part A, plus about 1.5 hours if Part B runs, on the hardware above.

Two things to know before you run
The operating threshold is committed mid-notebook, not in the configuration cell. The configuration cell sets a placeholder value. The nested-calibration cell later overwrites it with the committed threshold, the mean of the per-fold F1-optimal thresholds, and the controller cell prints controller threshold in force: so you can confirm which value the experiments actually used. If you run cells out of order, check that line before trusting any downstream result.
Benchmark optima are displaced before any experiment runs. Seven of the ten functions are origin-centred in their textbook form; each is translated by 20% of its axis range so that no optimum sits at the centre of a symmetric domain. The shift cell asserts that the displacement reached the parallel workers before the runs begin. Removing it reproduces the origin-centred comparison discussed in Section 4.2, not the thesis results.
Outputs

Each run writes, keyed by problem, optimizer and seed:

the trajectory table, with the search indicators recorded per iteration
the intervention log, recording every firing and its mechanism
a per-run summary, including final fitness, normalized gap and evaluations consumed
the permutation-importance and ablation tables
the model comparison, bootstrap confidence intervals and Holm-adjusted test results
Data

The CICIDS2017 dataset is publicly available from the Canadian Institute for Cybersecurity. This study uses a publicly distributed cleaned and preprocessed derivative of that release rather than the raw files; the preprocessing protocol is given in Table 3.3 of the thesis, and known label and extraction errors in the original release are documented by Rosay et al. (2021). Two columns are dropped before use: destination port as a leakage risk, and attack type as the label source.

Reproducibility notes

Every run is identified by problem, dimension, optimizer and seed, and every optimizer and controller receives an explicitly seeded random number generator rather than drawing on a shared default stream, so runs are independent and individually reproducible.

Development seeds and confirmation seeds are separated. The decision rule evaluated on the confirmation seeds was declared before those runs were executed.
