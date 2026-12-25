# FraudShield â€” Credit Card Fraud Detection

An end-to-end machine learning portfolio project that scores anonymized credit card
transactions, identifies records for review, and presents model performance in a
Streamlit dashboard. This is an upgrade of
[CreditCard_Fraud_Detection](https://github.com/Durgabhavani-1/CreditCard_Fraud_Detection).

**Author:** Gopidesi Durga Bhavani Â· B.Tech CSE (AI & ML), VVIT

**Status:** Application development, local model training and automated testing completed. Public deployment is not required. The original repository
was cloned at commit `19978ddbca132f7c9aece7a46551decabab715c5`; all five
notebook source cells match the uploaded notebook.

## Features

- Single transaction screening: 28 transformed features and transaction amount.
- Bulk CSV screening (up to 10,000 rows), decision threshold adjustment, flagged count and downloadable CSV findings.
- Three models: Logistic Regression, RBF Support Vector Machine, Random Forest.
- Leakage-aware preprocessing, stratified train/validation/test partitions,
  class-weighted classifiers, validation-only model and decision-threshold selection.
- Evaluation dashboard: validation comparison, precision, recall, F1, average
  precision, ROC AUC, accuracy, confusion matrix, ROC and precisionâ€“recall curves.
- Validated schema, consistent feature ordering and saved preprocessing/model bundle.
- Built-in, clearly labelled synthetic demonstration; no dataset or credentials needed to start.
- Automated unit and Streamlit interaction tests; GitHub Actions and Docker configuration.

## Architecture

```mermaid
flowchart TD
    A[Labelled CSV] --> B[Schema validation and exact deduplication]
    B --> C[Stratified 70 / 15 / 15 split]
    C --> D[Training only: fit three pipelines]
    C --> E[Validation: compare AP and tune F1 threshold]
    D --> E
    E --> F[Lock winning model and threshold]
    C --> G[Holdout test]
    F --> G
    F --> H[Trusted model bundle]
    G --> H
    H --> I[Streamlit single and batch inference]
    I --> J[Review flags and CSV report]
```

## Technology stack

Python 3.12, scikit-learn, NumPy, pandas, SciPy, joblib, Streamlit,
unittest, Git/GitHub, GitHub Actions, Docker.

## Dataset and feature contract

The uploaded original notebook read `creditcard_2023.csv` and reported 33,079
rows, with 33,078 labelled rows (32,976 legitimate and 102 fraud). These are
**historical notebook output counts**, not independently verified CSV statistics.
The dataset itself is not bundled. Obtain your original copy and check its
source/license before sharing it.

| Column | Purpose |
|---|---|
| V1 to V28 | Numeric precomputed anonymized features |
| Amount | Finite non-negative transaction amount, in original dataset units |
| Class | Training only: 0 legitimate, 1 fraud |
| id | Optional identifier, excluded from model |
| Other columns | Ignored by estimator and not echoed in reports |

The training CSV must contain the required features and Class. Rows with missing
labels are removed; malformed or missing required feature values are rejected.
Exact repeated feature vectors with the same label are removed; conflicting
labels on identical vectors are rejected. At least 10 distinct rows per class
are required. The prediction CSV needs only the 29 inputs. Because the original
anonymization transform is not available, this application cannot derive V1â€“V28
from a normal payment/card form. It accepts compatible precomputed values only.

## Local installation (Windows)

Install Python 3.12 and Git for Windows. Open PowerShell in the repository
containing this README and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. No database, Maven or Java installation is needed.
Using the venv's Python directly avoids PowerShell activation-policy errors.

The default app automatically trains on synthetic data in memory if a local
model does not exist. Use **Single transaction** with a synthetic example or
**Batch screening** with the included sample. These examples are not real transactions.

## Train using your original dataset

Stop the app with Ctrl+C. Copy the original file into
`data/creditcard_2023.csv`, then run:

```powershell
.\.venv\Scripts\python.exe train.py --data data/creditcard_2023.csv
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The training command prints the selected model and holdout scores. It outputs
`artifacts/fraudshield.joblib` (model, preprocessing, schema and report) and
`artifacts/fraudshield.metrics.json` (human-readable metrics).
Select **Saved local model** in the sidebar. If running already, refresh after
training. To explicitly exercise artifact creation using artificial data instead:

```powershell
.\.venv\Scripts\python.exe train.py --demo --output artifacts/demo.joblib
```

For a large real CSV, RBF SVM can be slow. The default SVM cap is 20,000
stratified training rows; its actual training size is reported and the other
two models use the entire training partition. Change the cap with
`--svm-limit 10000` if necessary. Never tune after observing the test results.

## Evaluation methodology

1. Validate the schema, exclude identifiers, remove missing labels and exact duplicates.
2. Stratified random split: 70% training, 15% validation, 15% test (approximately).
3. Fit scaler only inside the training pipelines for LR and SVM; RF needs no scaling.
4. Handle imbalance with class weights rather than duplicating test/validation rows.
5. Compare models using validation average precision (AP). Tune each model's
   decision threshold to maximize validation F1, with deterministic tie ordering.
6. Freeze the selected model and threshold. Evaluate that single model on the held-out test.
7. Persist the fitted pipeline (without refitting on validation or test), locked
   threshold, data fingerprint for real CSVs, partition sizes and evaluation report.

AP summarizes precision across recall levels. For imbalanced data, it is more
informative than accuracy alone. Precision = TP/(TP+FP); recall = TP/(TP+FN);
F1 = harmonic mean of precision and recall. AP is not trapezoidal PR AUC.
Confusion matrix rows are actual classes, columns predicted classes (0 then 1).
A fraud score is not a calibrated probability; the threshold is a portfolio
demonstration criterion rather than a business-cost optimized policy.

## Original notebook audit

The notebook fit `StandardScaler` before splitting, included `id`, and selected
the best model using test accuracy. The replacement fixes these issues.
The GitHub notebook `fraud_detection.ipynb` is preserved byte-for-byte for traceability;
it is not the
recommended training entry point. Historical notebook scores are not current
benchmark results. See [migration notes](docs/NOTEBOOK_AUDIT.md).

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover feature schema, invalid inputs, duplicate detection, split isolation,
scaler training statistics, deterministic selection, artifact round trip,
consistent single/batch inference and Streamlit page interactions. CI runs
these tests after pushes and pull requests.

## Deployment

### Streamlit Community Cloud (synthetic public demo)

1. Commit the source to the existing GitHub repository; keep the original notebook.
2. Open https://share.streamlit.io and connect your GitHub account.
3. Create an app, choose your repository and its actual default branch.
4. Set Main file path to `app.py`; in Advanced settings choose Python 3.12.
5. Deploy. Wait for successful startup and manually try single and batch screening.
6. Copy a real public URL only after opening and verifying it.

The public version runs the clearly labelled synthetic demonstration without
uploading real data. The real local model, CSV and metrics are ignored by Git.
Do not commit sensitive transaction data, unreviewed model weights or secrets.
If publishing a real-trained model is explicitly authorized, first review its
dataset/license and artifact privacy/security; publish the artifact through a
trusted release/deployment mechanism and verify dependency versions. Do not
load model files uploaded by app users (joblib is unsafe for untrusted files).

Official deployment guide:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

### Docker (optional synthetic demo)

```bash
docker build -t fraudshield .
docker run --rm -p 8501:8501 fraudshield
```

## Repository structure

```text
app.py                     Streamlit dashboard
train.py                   Training CLI
fraudshield/
  schema.py                Input validation and data cleanup
  demo.py                  Synthetic data and examples
  training.py              Splits, models, evaluation and persistence
  predict.py               Inference and export
tests/                     Unit and application tests
data/                      CSV template and synthetic examples
artifacts/                 Generated model and metrics (ignored)
fraud_detection.ipynb      Original GitHub notebook (unchanged)
docs/                      Audit and Windows instructions
.streamlit/config.toml     Theme and upload configuration
.github/workflows/         Continuous integration
Dockerfile                 Container deployment
requirements.txt           Pinned dependencies
```

## Limitations

- Precomputed V features require the same upstream feature generation; upstream
  leakage in the original dataset cannot be audited without its provenance.
- Random splitting is not a temporal or card-/customer-grouped evaluation.
- A high score does not prove fraud; unflagged does not prove legitimacy.
- Real-world drift, calibration, fairness, deployment security, and bank-specific
  transaction costs are not validated. No production decisioning or payment
  blocking is implemented.
- Batch findings are processed in memory; row numbers link outputs to input
  order. Do not upload sensitive payment or personal data to any public demo.

## Local Model Evaluation Results

| Metric | Result |
|---|---|
| Selected Model | Random Forest |
| Training Records | 398040 |
| Validation Records | 85294 |
| Testing Records | 85295 |
| Accuracy | 99.9848% |
| Precision | 99.9695% |
| Recall | 100.0000% |
| F1 Score | 99.9848% |
| Average Precision | 100.0000% |
| ROC AUC | 1.000000 |
| Decision Threshold | 0.63 |
| Automated Tests | 14/14 Passed |

Results were obtained from a held-out test partition
after validation-based model and threshold selection.

These dataset-specific results do not guarantee
real-world fraud detection performance.

