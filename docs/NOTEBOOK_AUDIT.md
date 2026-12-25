# Original experiment audit

Source: user-uploaded notebook JSON (`Pasted text(6).txt`). The original GitHub notebook at commit 19978ddb is preserved unchanged as
`fraud_detection.ipynb`. All its five source cells match the uploaded notebook. It
is a historical reference and may contain original syntax/logic issues.

| Original code | Risk | Replacement |
|---|---|---|
| scaler.fit_transform(X) before train_test_split | Test distribution leaks into preprocessing | Pipeline.fit(training rows) only |
| X = df.drop('Class', axis=1) | Identifier id can encode dataset ordering or collection artifacts | Explicit 29-column allowlist |
| Best model selected by test accuracy | Holdout used in selection; majority class dominates accuracy | Validation average precision |
| predict() at default threshold | May not reflect minority-class detection | Validation-only F1 threshold |
| Manual array scaled separately | Schema/order mismatch | Named DataFrame shared validation |
| No persistent pipeline | Reproducibility and deployment risks | Versioned trusted joblib bundle and JSON report |

Notebook output: 33,079 input rows, 33,078 labelled; 32,976 normal and 102 fraud.
The reported Random Forest scores (historical, not reproduced) were accuracy
0.999093, precision 0.923077, recall 0.774194, F1 0.842105. There were 31
fraud samples in its test split. Those results used the old methodology;
they cannot be copied as corrected model metrics into a resume or README.

This project has not independently verified the source CSV. Obtain the original
file, run the corrected training command, and cite only the new generated
holdout results with their evaluation context.
