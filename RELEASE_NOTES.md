# NeuroTabular 2.2.0

Regression scores handle nearly constant targets and zero-weight rows.
Permutation importance computes residuals before averaging.

## Inspect a fitted model

Use validation rows to find which columns matter to the model. With
`permutation_importance`, the reported change is an increase in log loss for
classification or mean absolute error for regression. Permute related columns
as a group when independent shuffling would break their relationship.

Use `explain` to compare a prediction with one explicit baseline row. For
multiclass models, supply a label from `classes_`. Contributions refer to the
chosen class probability or to the regression target in its original units.
Check the residual and the change between integration grids. These are model
attributions, not causal effects. Both functions are optional and require no
extra package. See [examples and limitations](docs/USAGE.md#model-inspection).

## Control prediction memory in regression

`neurotabular.memory.predict_bounded(regressor, X)` normalizes eligible dense
numerical CPU inputs in tiles. The fitted estimator and its ordinary
`predict` method keep their existing behavior. The fast path applies to
standard DataFrames with more than 262,144 numerical cells and compatible
NumPy dtypes. Other layouts use the regular transformation. This option bounds
temporary normalization storage, not total memory or prediction time.

## Regression and numerical stability

The regression metrics handle extreme finite targets and mixed weights.
The default regression patience is eight validation checks, with a maximum
of 30 epochs. See [the API reference](docs/API.md) for accepted inputs.

## Compatibility

Python 3.11 or newer is required. See the [CPU support scope](docs/policies/SUPPORT_SCOPE.md).
Use only trusted model files with matching dependencies. Existing estimators and
default calls require no migration. Benchmark results apply to the versions,
data and hardware identified in the corresponding reports.
