# Release publication on main

Two manually dispatched workflows publish verified distributions directly using
PyPI Trusted Publishing. Neither runs on push or requires a personal API token.
The workflow dispatch is the maintainer's explicit publication decision for the
selected index. Both preserve the exact-commit 16-job CI gate.

## Trusted Publisher identities

The two manual workflows use the following Trusted Publisher identities for
`neurotabular`. Keep the existing publisher registrations and environment protections.

| Field | TestPyPI | PyPI |
| --- | --- | --- |
| Owner | `lucalullo` | `lucalullo` |
| Repository | `neuro-tabular` | `neuro-tabular` |
| Workflow filename | `publish-testpypi.yml` | `publish-pypi.yml` |
| Environment | `testpypi` | `pypi` |

See [Trusted Publishing setup](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).
Existing environment protection rules remain in effect. Keep the production
approval rules required by the repository's security policy. OIDC permissions
are granted only to the separate publication jobs; build and test jobs have
read-only permissions.

## Publication sequence for 2.2.0

The CI matrix starts at Python 3.11. The manual workflows use Python 3.12.
The 16 jobs cover lint, distribution builds, Linux, Windows, macOS, and
minimum dependency combinations. The wheel and source archive must identify
NeuroTabular 2.2.0. Update the source manifest before pushing changed sources.
Use the same commit for both manual workflows.

1. Push the final repository to `main` and wait for all 16 CI jobs to succeed on
   the exact commit.
2. In Actions, select **Publish to TestPyPI**, leave the branch set to `main`,
   and click **Run workflow**. The job checks CI, source hashes, lint, tests,
   metadata, archive contents and installation. A separate job automatically
   uploads the verified wheel and sdist to TestPyPI using Trusted Publishing.
3. Review the successful run and the TestPyPI project page. Do not change `main`
   or rebuild the distributions before production promotion.
4. In Actions, select **Publish to PyPI** on the same `main` commit and click
   **Run workflow**. It automatically finds the successful TestPyPI publication
   on that exact commit, downloads its original locked bundle, and verifies
   the build manifest, run attempt, source identity and hashes against the files
   downloaded from TestPyPI. Only those verified files are promoted. A missing,
   ambiguous, expired or mismatched source stops promotion. No rebuild is allowed.
   The separate production job publishes the identical files to PyPI.
5. Create the GitHub version tag and release on the verified commit when ready.

If the source changed after TestPyPI, stop. A workflow edit also changes the
commit. A run for an earlier commit, a different attempt or an expired artifact
cannot substitute for the locked build. The receipt binds the repository,
commit, version, source manifest and both file digests. The production job
receives only the verified distributions for its own run and attempt.

No additional branch, tag, manual upload or user-entered run ID is required for
these two workflows. The separate **Manual trusted publication** workflow retains
its original tag, release-branch CI and immutable-promotion guards.

Published versions cannot be overwritten with changed files. Do not retry an
upload blindly after a partial publication. Investigate the registry and the
workflow receipts first. Do not commit downloaded distributions or credentials.
