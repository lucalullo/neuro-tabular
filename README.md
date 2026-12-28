<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lucalullo/neuro-tabular/main/docs/assets/branding/logo-dark.svg">
    <img alt="NeuroTabular" src="https://raw.githubusercontent.com/lucalullo/neuro-tabular/main/docs/assets/branding/logo.png" width="420">
  </picture>
</h1>

[![PyPI version](https://img.shields.io/pypi/v/neurotabular)](https://pypi.org/project/neurotabular/)

**Neural networks for tabular data, with automatic preprocessing and a scikit-learn-style API.**

## Why NeuroTabular?

NeuroTabular uses PyTorch to train neural models for binary classification, multiclass classification and single-output regression on pandas DataFrames. Numerical and categorical features, missing values, validation and early stopping are handled inside the estimator, with preprocessing learned only from training data.

## Project status

NeuroTabular 2.2.0 runs locally with Python 3.11 or later.

The standard estimators support binary classification, multiclass classification
and regression. Optional diagnostics work with a fitted model. The regression
memory helper uses the same estimator and preserves the default prediction API.

NeuroTabular supports weighted fitting, weighted validation and optional internal K-fold diagnostics. Regression uses up to 30 epochs with a default patience of eight validation checks. See the [release notes](https://github.com/lucalullo/neuro-tabular/blob/main/RELEASE_NOTES.md).

## Install

```bash
python -m pip install neurotabular
```

Requires Python 3.11 or later. CPU checks cover Linux and Windows on x86-64. Coverage varies by Python version. See the [installation and compatibility guidance](https://github.com/lucalullo/neuro-tabular/blob/main/docs/policies/SUPPORT_SCOPE.md).

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from neurotabular import NeuroTabularClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = NeuroTabularClassifier().fit(X_train, y_train)
print("Test accuracy:", model.score(X_test, y_test))
```

The classifier also supports multiclass targets. For regression, use `NeuroTabularRegressor` with a numerical target. See [usage and examples](https://github.com/lucalullo/neuro-tabular/blob/main/docs/USAGE.md). This example demonstrates the API, not the benchmark protocol.

## Highlights

- [Regression with bounded work buffers](https://github.com/lucalullo/neuro-tabular/blob/main/docs/USAGE.md#regression-prediction-with-bounded-work-buffers) for large numerical CPU tables. The transformed matrix still grows with the input.
- Optional [model inspection](https://github.com/lucalullo/neuro-tabular/blob/main/docs/USAGE.md#model-inspection) for global permutation importance and local feature contributions.
- Binary and multiclass classification; single-output regression.
- Automatic mixed-DataFrame preprocessing and missing-value handling.
- scikit-learn-style estimators, cloning, pipelines and cross-validation.
- Validation, early stopping, batching and checkpoint restoration.
- Optional internal K-fold diagnostics (`cv=K`), with K+1 training passes (doubled for `full_data_refit=True`) and one final network.
- Sample weights, optional balanced class weights and explicit validation weights (`cv=None`).
- CPU execution and pickle/joblib persistence. CUDA selection is optional and outside the CPU validation scope.
- Categorical inputs: at most 128 categorical columns (not 128 total columns). See [limitations](#limitations) and the [qualification roadmap](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/README.md#qualification-roadmap).

## Benchmarks

When evaluating NeuroTabular 2.2.0, time model fitting, first prediction and repeated predictions separately. Check throughput and peak memory on batches typical of your workload. Account for optional model inspection and bounded regression prediction if you use them.

The [benchmark overview](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/README.md) collects historical studies, including
[coverage and follow-up](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/README.md#scope-and-coverage), the [measurement audit and follow-up](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/competitive/MEASUREMENT_SCOPE.md#inference-timing-control-audit),
the [paired NLL figure](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/competitive/results/intervals/default-binary-primary-paired-intervals.png) and the [balanced accuracy figure](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/competitive/results/default-binary-balanced_accuracy-training_total_cpu_s.png).
The figures describe the versions and protocols identified in those studies.
See [when to choose NeuroTabular](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/competitive/WHEN_TO_CHOOSE.md) for task-specific trade-offs.

## When to use it

Use it for neural learning on mixed pandas data with a familiar estimator interface, or where the measured metric-specific advantages above match your needs. The [selection guide](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/competitive/WHEN_TO_CHOOSE.md) explains the evidence, computational trade-offs and when another model is preferable.

## When to consider alternatives

Consider alternatives for multi-output learning, other neural architectures or advanced AutoML. The measured trees perform substantially better on Anneal and Glass. RealMLP and TabM have no admitted real-data results and FT-Transformer coverage is partial. Their absence is a coverage limitation, not a predictive loss; see the [benchmark follow-up](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/README.md#qualification-roadmap).

## Limitations

- Requires a pandas DataFrame; multilabel and multi-output learning are unsupported.
- No universal accuracy, latency, throughput or RAM advantage is established.
- Physical NVIDIA GPU validation and formal end-to-end no-network certification are incomplete.
- At most 128 categorical columns; high cardinality may substantially increase memory. Larger schemas fall outside the supported range. See the [qualification roadmap](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/README.md#qualification-roadmap).
- Concurrent `fit()` calls in one process are not guaranteed thread-safe.

## Documentation

- [Usage and examples](https://github.com/lucalullo/neuro-tabular/blob/main/docs/USAGE.md)
- [API reference](https://github.com/lucalullo/neuro-tabular/blob/main/docs/API.md)
- [Support scope](https://github.com/lucalullo/neuro-tabular/blob/main/docs/policies/SUPPORT_SCOPE.md)
- [API stability and maintenance policies](https://github.com/lucalullo/neuro-tabular/blob/main/docs/policies/README.md)
- [Internal K-fold diagnostics](https://github.com/lucalullo/neuro-tabular/blob/main/docs/INTERNAL_CV.md)
- [Benchmarks](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/README.md)
- [When to choose NeuroTabular](https://github.com/lucalullo/neuro-tabular/blob/main/benchmarks/competitive/WHEN_TO_CHOOSE.md)
- [Historical evidence](https://github.com/lucalullo/neuro-tabular/blob/main/docs/BENCHMARK_0_3.md)
- [Performance](https://github.com/lucalullo/neuro-tabular/blob/main/docs/PERFORMANCE_0_3_1.md)
- [Release notes](https://github.com/lucalullo/neuro-tabular/blob/main/RELEASE_NOTES.md)
- [Changelog](https://github.com/lucalullo/neuro-tabular/blob/main/CHANGELOG.md)

## License

NeuroTabular is created by Luca Lullo. Its original components are released under the [MIT License](https://github.com/lucalullo/neuro-tabular/blob/main/LICENSE), Copyright (c) 2026 Luca Lullo. Third-party components retain their licenses; see the [third-party notices](https://github.com/lucalullo/neuro-tabular/blob/main/THIRD_PARTY_NOTICES.md).

## Author

Created by [Luca Lullo](https://github.com/lucalullo).

[Portfolio](https://www.lucalullo.dev/) · [Kaggle](https://www.kaggle.com/lucalullo) · [GitHub](https://github.com/lucalullo)
