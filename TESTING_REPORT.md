# Testing Report

## Scope
This report describes repeatable checks for the Student Attendance & Performance Predictor. It is not a claim that a live deployment or mentor acceptance has occurred.

## Checks to perform
| ID | Test | Expected result |
|---|---|---|
| T01 | Install `requirements.txt` | Dependencies install without errors |
| T02 | Run `python -m py_compile app.py` | No syntax errors |
| T03 | Run `pytest -q` | Dataset schema/range tests pass |
| T04 | Run `streamlit run app.py` | Dashboard starts |
| T05 | Use bundled CSV | Dataset loads and validates |
| T06 | Upload CSV missing a required column | Clear validation message |
| T07 | Submit valid individual inputs | Predicted marks and category display |
| T08 | Upload batch CSV with required features | Predictions can be generated and exported |
| T09 | Open Model Performance tab | Test metrics and cross-validation metrics display |
| T10 | Download CSV reports | Downloaded files contain expected columns |

## Dataset checks
The included CSV is a synthetic demonstration dataset. Its schema is validated by `tests/test_dataset.py`.

## Results
Run the commands in README.md on the target machine and record actual results here before final submission. Do not mark unexecuted tests as passed.
