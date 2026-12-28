# Versioning and stabilization policy

Semantic versioning classifies changes. It does not establish
that a platform/artifact has been tested. Published older identities remain immutable.

| Change class | Rule |
| --- | --- |
| PATCH | Compatible bugfix, usability, documentation, packaging or performance work; preserve documented defaults/contracts and scientific behavior. Do not disguise an algorithm or breaking change as optimization |
| MINOR | Backward-compatible features/optional capabilities under the existing defaults/contracts. Pre-1.0 intentional incompatible evolution needs explicit review, notice and migration; experimental is not a silent-removal exemption |
| MAJOR | First explicit public contract stabilization at 1.0, or later incompatible public contract changes. 1.0 may stabilize the current backbone; it does not imply SOTA, universal tree superiority, every feature or mandatory CUDA |

After 1.0, changed public shapes/dtypes/class order/schema/weight semantics,
incompatible defaults or removals require a major version plus the deprecation
notice floor. Before 1.0, a breaking minor can occur only after an announced
full intervening minor series of notice and explicit migration review. Patches
never shorten notice. Verify actual shipped history across major transitions;
version arithmetic alone cannot prove notice. Correctness/security exceptions
need explicit documented maintainer decisions and recovery advice.

Reaching 1.0 means a reviewed stable scope, reliable packaging and trustworthy
behavior, clear platform/dependency/persistence boundaries, compatibility and
deprecation discipline, documentation and evidence for the claims made. It is
not blanket backward pickle portability or validation of untested platforms.
API and serialized-artifact compatibility are separate policies.

Each release has matching package metadata/version module/CITATION,
changelog/release notes/docs, artifacts and immutable tag/commit. Official tags
and published files must not move or be overwritten. Use source and artifact
hashes to identify the exact build for each version.

## Release checks

Review the [release notes](../../RELEASE_NOTES.md), API, examples and supported
environments together. Check the exact source commit, package metadata,
distribution contents and clean installations. Follow the [publication
procedure](../PUBLICATION.md) to promote the same artifacts across indexes.

## Compatibility in 2.2.0

Python 3.11 is the minimum. The estimator interface and the regression stopping
default from 2.1.0 are retained. The [optional modules](../API.md#optional-modules)
have experimental status. Numerical corrections can change scores for extreme
values. See the [support scope](SUPPORT_SCOPE.md).

## Regression default introduced in 2.1.0

Regression uses eight validation checks for early stopping by default, up to
30 epochs. Use `NeuroTabularRegressor(patience=4)` for the older stopping rule.
The change applies to new fits and refits. It does not change classifier defaults.
See the [changelog](../../CHANGELOG.md) for the historical migration.
