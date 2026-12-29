# Reproducibility evidence — 29 December 2026
- Official archive downloaded directly via UCI dataset page; archive and extracted CSV hashes checked.
- Execution environment: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0. Direct scientific dependencies pinned; fresh venv install not verified in this network-restricted environment.
- Extraction via the CLI with the downloaded archive succeeded.
- Real-data test and six general tests passed locally; see test output.
- Two independent executions in the same environment produced byte-identical metrics.json; SHA-256 81a128fded12b29534be8e21d32b8a060641752a017d11c08b9279c9db3b15b5. This verifies same-environment repeatability, not independent external validation.
- Proposed GitHub Actions workflow not executed because repository has not been created/published.
