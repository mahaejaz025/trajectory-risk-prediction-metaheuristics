# -*- coding: utf-8 -*-
"""Step 5. Show directly that opfunu 1.0.1 goes below the published optimum on some functions.

Evaluates each excluded function at its stated optimum, then runs a short seeded random local
search from random starting points inside the box [-100, 100]^30. On F9 and F21 the search finds
values below the published optimum within seconds; on F15 and F19 the study's optimizers did
(see step 1's output), which a search this short may not.

    python 05_opfunu_below_optimum.py
"""
import numpy as np
from opfunu.cec_based import cec2017 as C17

rng = np.random.default_rng(0)


def search(f, x0, steps=4000, sd=5.0):
    x, fx = x0.copy(), f.evaluate(x0)
    lo, hi = f.bounds[:, 0], f.bounds[:, 1]
    for i in range(steps):
        y = np.clip(x + rng.normal(0, sd * (1 - i / steps) + 0.01, x.size), lo, hi)
        fy = f.evaluate(y)
        if fy < fx:
            x, fx = y, fy
    return fx


for k in (9, 15, 19, 21):
    f = getattr(C17, f"F{k}2017")(ndim=30)
    lo, hi = f.bounds[:, 0], f.bounds[:, 1]
    best = min(search(f, rng.uniform(lo, hi)) for _ in range(3))
    print(f"F{k}: f(x*) = {f.evaluate(f.x_global):.4f}, published optimum {f.f_global:.0f}, "
          f"short search found {best:.2f} -> below the optimum: {best < f.f_global}")
