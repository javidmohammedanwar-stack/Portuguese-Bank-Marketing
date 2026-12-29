# Portuguese Bank Marketing — chronological pre-contact benchmark

An independently implemented, AI-assisted educational classification benchmark using the official UCI Bank Marketing dataset. Built for Mohammed Anwar Javid Kaleemi's portfolio; not copied from a training-provider submission. No claim of bank deployment or production fitness.

## What this project asks

Can a model rank historical contact records by subscription likelihood using a small set of potentially available pre-contact fields? The benchmark avoids post-call duration, current-campaign count, demographic fields and uncertain calendar/macroeconomic fields. It compares a prior-only baseline, logistic regression and histogram gradient boosting.

## Data

Use the **bank-additional-full.csv** variant from the official UCI archive. The 41,188 rows are ordered chronologically, with 20 original inputs and a binary outcome. UCI lists the dataset under CC BY 4.0. No dataset rows, training-provider materials, trained model or notebook outputs are included.

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306. [Source](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Architecture and toolkit

Python, pandas, NumPy and scikit-learn.

```text
Official archive → checksum + schema checks → chronological split
  → leakage-aware preprocessing → baseline / candidate models
  → validation selection → final holdout → aggregate metrics
```

## Reproduce locally

Tested with Python 3.12.16 and the scientific dependency versions in requirements.txt (existing local environment; fresh installation not independently verified here).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.fetch_data
python -m unittest discover -s tests -v
python -m src.benchmark
```

If network download is unavailable, download the original ZIP directly from UCI and use `python -m src.fetch_data --archive /path/to/bank+marketing.zip`. The downloader verifies both archive and CSV SHA-256; it rejects changes and refuses to overwrite a different local dataset. See [data source notes](data/README.md).

## Results

Model selection uses average precision on the chronological validation block (not test performance). Logistic regression was selected. The final untouched block was evaluated once per reproducibility run, after selecting model and threshold.

| Held-out metric | Logistic regression | Prior-only baseline |
|---|---:|---:|
| Average precision | 0.4042 | 0.3083 |
| ROC-AUC | 0.5754 | 0.5000 |
| Brier score (lower is better) | 0.2630 | 0.2810 |

The test subscription rate is 30.83%, compared with 4.81% in training. Performance is modest, calibration is weak and threshold transfer is unreliable: threshold 0.04 selects 7,133 of 8,238 rows. A retrospective top-10% rank selects 824 rows, of which 536 were positive; however 1,629 rows tie at the boundary, and the tie-break uses original row order. This is not a valid estimate of live randomized lift or customer response to outreach. See [methodology and limitations](docs/METHODOLOGY.md) and [actual aggregate results](results/metrics.json).

![Held-out average precision and ROC-AUC: baseline 0.3083 and 0.5000, logistic regression 0.4042 and 0.5754.](benchmark.png)

## Business and learning insights

The ranking experiment shows why pre-contact feature availability, time-aware validation, class-prior changes and calibration matter in campaign analysis. It does not establish causal targeting lift or readiness for customer outreach.

Next steps: validate on newer independent records, assess calibration drift, clarify repeated-customer risks, and evaluate consent and fairness with appropriate governance before any practical use.

## Tests

Seven local tests include source integrity, chronological separation, feature leakage controls, sentinel handling, unseen categories and ranking/threshold logic. All seven tests passed locally with the real dataset. The public [GitHub Actions run](https://github.com/javidmohammedanwar-stack/Portuguese-Bank-Marketing/actions/runs/52452134426/job/162260568933) passed six tests and skipped the real-data integrity test because the data was absent; CI does not by itself reproduce the real-data metrics.

## Responsible use

This exercise is for learning only, not financial decisions, credit eligibility, real customer targeting, or automated contact. The proxy variables can encode socioeconomic differences. No causal impact, consent, fairness or live data availability has been established. No customer identifiers are provided; repeated people and repeated records cannot be excluded. See methodology.

**Code license:** MIT (see [LICENSE](LICENSE)). The data has its own upstream CC BY 4.0 license; do not apply the code license to the dataset.
