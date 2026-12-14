# SSTGAM

[![PyPI](https://img.shields.io/pypi/v/sstgam)](https://pypi.org/project/sstgam/)
[![Python](https://img.shields.io/pypi/pyversions/sstgam)](https://pypi.org/project/sstgam/)
[![CI](https://github.com/mimo1999/sstgam/actions/workflows/ci.yml/badge.svg)](https://github.com/mimo1999/sstgam/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/mimo1999/sstgam/blob/main/LICENSE)

**Shared-Shape Temporal Generalized Additive Model**: an interpretable model
for outcomes driven by features measured repeatedly over time (labs, vitals,
sensor readings). It provides a binary classifier (`SSTGAM`) and a regressor
for continuous or count outcomes (`SSTGAMRegressor`), both scikit-learn
compatible.

## How it differs

Give EBM or pyGAM a lab measured on 15 days and it sees 15 unrelated columns,
each with its own shape function learned only from that day's data. SSTGAM
learns **one value-by-time surface per feature** from every observed day at
once. Neighbouring days share strength, the effect can still drift over time,
and each feature is explained by a single picture. Every prediction stays a
sum of inspectable parts.

<p align="center">
  <img src="https://raw.githubusercontent.com/mimo1999/sstgam/main/docs/sstgam_vs_ebm_synthetic.png"
       alt="Synthetic lab over 15 days: true effect, SSTGAM spline surface, SSTGAM tree table and EBM's 15 per-day functions"
       width="900">
</p>

## When to use it

Good fit:

- the same feature is measured at many time points and its effect has a
  similar shape over time;
- training data are limited (hundreds to a few thousand rows) or events are rare;
- you need one explainable effect plot per feature, e.g. for clinicians or auditors.

Poor fit: effects driven mainly by interactions between features, sharp
thresholds, effect shapes that change completely over time, or very large
datasets where a flexible black box has data to spare.

## Comparison

Held-out log loss (lower is better) against the number of training patients
on two MIMIC-IV ICU tasks, with identical inputs for all models: acute kidney
injury progression (AKI) and death after ICU day 14 (L14).

<p align="center">
  <img src="https://raw.githubusercontent.com/mimo1999/sstgam/main/docs/sstgam_learning_curves.svg"
       alt="Held-out log loss against training size for SSTGAM-Spline, EBM and CatBoost on the AKI and L14 tasks"
       width="800">
</p>

Points at 1,000 to 4,000 patients are means of five fits (bars: one standard
deviation); the last point is one fit on all development patients. SSTGAM is
lowest everywhere except AKI at 1,000 patients, where it ties with CatBoost.
The gap is largest with little training data.

## Installation

```bash
pip install sstgam            # NumPy, SciPy and scikit-learn only
pip install "sstgam[viz]"     # optional Plotly 3D surface plots
```

Requires Python 3.10 or later.

## Quick start

Pass a wide table. Temporal columns are named `<feature>_<time>` (e.g.
`creatinine_0`, `creatinine_24`); every other column is a static covariate.
Unmeasured cells are `NaN`.

```python
import pandas as pd
from sstgam import SSTGAM

X = pd.DataFrame({
    "lactate_0":  [1.2, 3.1, 0.9, 2.7],
    "lactate_24": [1.0, None, 1.1, 3.4],
    "age":        [54, 71, 38, 66],
})
y = [0, 1, 0, 1]

model = SSTGAM(random_state=0).fit(X, y)
model.predict_proba(X)[:, 1]                                  # risk
model.temporal_surface("lactate", values=[1, 2, 3], time_coordinates=[0, 24])  # learned effect
model.explain(X)                                              # per-row additive breakdown
```

For long data with irregular timestamps, `sstgam.bin_timestamps` builds the
wide table. `SSTGAMRegressor(family="gaussian" | "poisson")` takes the same input.

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/mimo1999/sstgam/main/docs/sstgam_architecture.svg"
       alt="SSTGAM architecture: each feature's observed values pass through that feature's shared value-by-time shape function and the contributions are summed"
       width="700">
</p>

```text
link(prediction) = intercept
                 + sum over features f, times t of  observed[f, t] * s_f(value[f, t], t)
                 + sum over static covariates j of  h_j(static[j])
```

Each temporal feature has one surface `s_f(value, time)`, applied to every
time it was measured; missing cells add nothing. Two estimators fit it:

- `method="spline"` (default): a smooth tensor-product B-spline surface,
  fitted as a penalized GAM with smoothness chosen by REML or held-out loss,
  and returned with pointwise 95% bands.
- `method="tree"`: a value-bin by time table fitted by shallow-tree boosting,
  for step-like effects.

Optional terms cover informative missingness (`missing_effects`), change
since the previous measurement (`context_channels=("change",)`) and pairwise
interactions (`interactions`).

## License

MIT
