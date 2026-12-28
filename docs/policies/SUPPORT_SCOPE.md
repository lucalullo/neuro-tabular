# Support scope

The package requires Python 3.11 or newer. The CPU test suite covers Linux and
Windows on x86-64 across multiple environments. The release checks include
Linux CPython 3.12 and Windows CPython 3.13. Installation checks also cover
Windows CPython 3.12. The CI matrix targets CPython 3.11 through 3.14.
Coverage varies by platform and Python version. A compatible PyTorch build
is required for the selected interpreter and device.
See the dependency markers in pyproject.toml.

Some numerical checks rely on extended precision available on Linux x86-64.
Estimators can select CUDA when available. Physical GPU operation and peak
VRAM use are unverified.

When loading a persisted estimator, use a trusted file and the original software
environment. Pickle and joblib can execute code when loading an object.
