from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "student_performance.csv"
REQUIRED = {
    "attendance",
    "study_hours",
    "previous_marks",
    "assignment_completion",
    "final_marks",
}

def test_dataset_exists_and_has_required_columns():
    assert DATASET.exists()
    df = pd.read_csv(DATASET)
    assert REQUIRED.issubset(df.columns)

def test_dataset_has_enough_records():
    df = pd.read_csv(DATASET)
    assert len(df) >= 12

def test_percentage_columns_are_in_range():
    df = pd.read_csv(DATASET)
    for column in ["attendance", "previous_marks", "assignment_completion", "final_marks"]:
        assert df[column].dropna().between(0, 100).all()

def test_study_hours_are_non_negative_and_reasonable():
    df = pd.read_csv(DATASET)
    assert df["study_hours"].dropna().between(0, 16).all()
