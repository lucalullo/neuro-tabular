# API maintenance policy

NeuroTabular 2.2.0 retains the estimator interface and validation rules.
The optional inspection and bounded regression helpers are experimental.
The exact stable/experimental/internal boundary is [API_BOUNDARY](../API_BOUNDARY.md).

The stable exports are `NeuroTabularClassifier`, `NeuroTabularRegressor` and
`__version__`. Documented constructor parameters, methods, outputs, error families
and fitted observations have the scopes in the [API reference](../API.md). Constructor storage/clone,
DataFrame schema alignment, train-only preprocessing, positional target/weight
alignment, class order, single-output shapes, transactional refit and caller
CPU RNG restoration must remain tested. set_params changes pending next-fit
settings and retains the current trained predictor; clone is unfitted.

All fitted state is read-only by convention. Live class/device/target state is
not a reconfiguration interface. The detached optional input_schema_ snapshot
does not control prediction. Timing/profile structures and heuristics are
diagnostics, not numerical or service guarantees. Internal fit-version metadata
does not control loading. Private implementation modules are not stable APIs.

Before changing a documented public item, classify compatibility, update tests
and docs, follow [deprecation](DEPRECATION_POLICY.md) and
[versioning](VERSIONING_POLICY.md), and validate affected persistence/device/
sklearn behavior. Experimental public parameters still need explicit notice.
Do not claim full sklearn check_estimator or automatic eval_set transformation
from the tested subset of workflows.

The reviewed stable contract does not require every input type, calibration,
mandatory CUDA, a new backbone, SOTA or universal tree superiority. Experimental
features remain available with explicit limits and notice discipline. Technical
validation and public release decisions remain separate.

The [project vision](../NEUROTABULAR_VISION.md) describes research goals.
Only documented, supported behavior forms part of the compatibility contract.
See [release notes](../../RELEASE_NOTES.md) for numerical corrections.
