"""
Student Attendance & Performance Predictor
Modern Education SaaS Dashboard built with Streamlit, Scikit-learn, Pandas, NumPy, and Plotly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Attendance & Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = APP_DIR / "student_performance.csv"

FEATURE_COLS = [
    "attendance",
    "study_hours",
    "previous_marks",
    "assignment_completion",
]
TARGET_COL = "final_marks"
REQUIRED_COLS = FEATURE_COLS + [TARGET_COL]

COLUMN_LABELS = {
    "attendance": "Attendance (%)",
    "study_hours": "Daily Study Hours",
    "previous_marks": "Previous Marks (%)",
    "assignment_completion": "Assignment Completion (%)",
    "final_marks": "Final Marks (%)",
}

FEATURE_BOUNDS = {
    "attendance": (0.0, 100.0),
    "study_hours": (0.0, 16.0),
    "previous_marks": (0.0, 100.0),
    "assignment_completion": (0.0, 100.0),
    "final_marks": (0.0, 100.0),
}

DEFAULT_INPUTS = {
    "attendance": 78.0,
    "study_hours": 3.5,
    "previous_marks": 72.0,
    "assignment_completion": 80.0,
}

MODEL_NAMES = [
    "Linear Regression",
    "Random Forest Regression",
    "Decision Tree Regression",
]

PALETTE = {
    "navy": "#142D4E",
    "royal_blue": "#2563EB",
    "sky_blue": "#38BDF8",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#172033",
    "muted": "#64748B",
    "excellent": "#059669",
    "excellent_bg": "#ECFDF5",
    "good": "#2563EB",
    "good_bg": "#EFF6FF",
    "average": "#D97706",
    "average_bg": "#FFFBEB",
    "needs_imp": "#DC2626",
    "needs_imp_bg": "#FEF2F2",
}

CATEGORY_ORDER = ["Excellent", "Good", "Average", "Needs Improvement"]
CATEGORY_COLORS = {
    "Excellent": PALETTE["excellent"],
    "Good": PALETTE["good"],
    "Average": PALETTE["average"],
    "Needs Improvement": PALETTE["needs_imp"],
}


# ---------------------------------------------------------------------------
# Styling (Modern Education SaaS Dashboard)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply cohesive light SaaS theme with a dark navy sidebar, resilient to OS dark mode."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {{
            color-scheme: light;
        }}

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        /* Force Light SaaS Main Canvas regardless of OS/Browser dark mode */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background-color: {PALETTE["bg"]} !important;
            color: {PALETTE["text"]} !important;
        }}

        [data-testid="stHeader"] {{
            background-color: rgba(248, 250, 252, 0.9) !important;
        }}

        [data-testid="stMain"] .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }}

        /* Crisp Dark Text on Light Main Canvas */
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4,
        [data-testid="stMain"] p,
        [data-testid="stMain"] label,
        [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] strong {{
            color: {PALETTE["text"]} !important;
        }}

        [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
        [data-testid="stMain"] small {{
            color: {PALETTE["muted"]} !important;
        }}

        /* Main Canvas Inputs & Popovers */
        [data-testid="stMain"] div[data-baseweb="input"] > div,
        [data-testid="stMain"] div[data-baseweb="select"] > div {{
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }}

        [data-testid="stMain"] div[data-baseweb="input"] input,
        [data-testid="stMain"] div[data-baseweb="select"] span,
        [data-testid="stMain"] div[data-baseweb="select"] div {{
            color: {PALETTE["text"]} !important;
            font-weight: 500 !important;
        }}

        [data-testid="stMain"] div[data-testid="stNumberInput"] button {{
            background-color: #F1F5F9 !important;
            color: {PALETTE["navy"]} !important;
            border-color: #CBD5E1 !important;
        }}

        /* Dropdown Popover Menu */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li {{
            background-color: #FFFFFF !important;
            color: {PALETTE["text"]} !important;
        }}

        div[data-baseweb="popover"] li:hover {{
            background-color: #EFF6FF !important;
        }}

        /* Multiselect Tag Pills */
        [data-testid="stMain"] span[data-baseweb="tag"] {{
            background-color: #EFF6FF !important;
            color: {PALETTE["navy"]} !important;
            border: 1px solid #BFDBFE !important;
        }}

        [data-testid="stMain"] span[data-baseweb="tag"] span {{
            color: {PALETTE["navy"]} !important;
        }}

        /* Alert Banners (st.info / st.warning / st.error) */
        [data-testid="stMain"] div[data-testid="stAlert"],
        [data-testid="stMain"] div[data-testid="stAlert"] > div,
        [data-testid="stMain"] div[data-testid="stAlertContainer"] {{
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 10px !important;
            color: {PALETTE["navy"]} !important;
        }}

        [data-testid="stMain"] div[data-testid="stAlert"] p,
        [data-testid="stMain"] div[data-testid="stAlert"] svg {{
            color: {PALETTE["navy"]} !important;
            fill: {PALETTE["navy"]} !important;
        }}

        .notice-banner {{
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid {PALETTE["royal_blue"]};
            border-radius: 10px;
            padding: 0.8rem 1.05rem;
            color: {PALETTE["navy"]} !important;
            font-size: 0.88rem;
            margin-bottom: 1rem;
        }}

        /* Dark Navy Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["navy"]} !important;
            border-right: 1px solid #0F233D;
        }}

        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2rem;
        }}

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] .stMarkdown {{
            color: #F1F5F9 !important;
        }}

        section[data-testid="stSidebar"] small,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: #CBD5E1 !important;
        }}

        /* Sidebar Inputs */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] div[data-baseweb="input"] > div {{
            background-color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.28) !important;
            border-radius: 8px !important;
        }}

        section[data-testid="stSidebar"] div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] div[data-baseweb="select"] div,
        section[data-testid="stSidebar"] div[data-baseweb="select"] input,
        section[data-testid="stSidebar"] div[data-baseweb="input"] input {{
            color: {PALETTE["text"]} !important;
            font-weight: 500 !important;
        }}

        section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] {{
            background-color: rgba(255, 255, 255, 0.08) !important;
            border: 1px dashed rgba(148, 163, 184, 0.6) !important;
            border-radius: 10px !important;
        }}

        section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] button {{
            background-color: {PALETTE["royal_blue"]} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 7px !important;
        }}

        section[data-testid="stSidebar"] .stButton > button,
        section[data-testid="stSidebar"] .stDownloadButton > button {{
            width: 100%;
            background-color: rgba(255, 255, 255, 0.12) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.25) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}

        section[data-testid="stSidebar"] .stButton > button p {{
            color: #FFFFFF !important;
        }}

        section[data-testid="stSidebar"] .stButton > button:hover {{
            background-color: rgba(56, 189, 248, 0.22) !important;
            border-color: {PALETTE["sky_blue"]} !important;
        }}

        /* Main Canvas Buttons */
        [data-testid="stMain"] .stButton > button[kind="primary"],
        [data-testid="stMain"] div[data-testid="stFormSubmitButton"] > button {{
            background-color: {PALETTE["royal_blue"]} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 9px !important;
            padding: 0.55rem 1.25rem !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 2px rgba(37, 99, 235, 0.25);
        }}

        [data-testid="stMain"] div[data-testid="stFormSubmitButton"] > button p {{
            color: #FFFFFF !important;
        }}

        [data-testid="stMain"] .stButton > button[kind="primary"]:hover,
        [data-testid="stMain"] div[data-testid="stFormSubmitButton"] > button:hover {{
            background-color: #1D4ED8 !important;
        }}

        [data-testid="stMain"] .stDownloadButton > button {{
            background-color: {PALETTE["card"]} !important;
            color: {PALETTE["navy"]} !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}

        [data-testid="stMain"] .stDownloadButton > button p {{
            color: {PALETTE["navy"]} !important;
        }}

        [data-testid="stMain"] .stDownloadButton > button:hover {{
            border-color: {PALETTE["royal_blue"]} !important;
        }}

        /* Tabs */
        div[data-baseweb="tab-list"] {{
            gap: 0.5rem;
            background-color: {PALETTE["card"]} !important;
            padding: 0.4rem;
            border-radius: 12px;
            border: 1px solid {PALETTE["border"]};
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 1.25rem;
            flex-wrap: wrap;
        }}

        button[data-baseweb="tab"] {{
            border-radius: 8px !important;
            padding: 0.55rem 1rem !important;
            font-weight: 600 !important;
            background-color: transparent !important;
            border: none !important;
        }}

        button[data-baseweb="tab"] p,
        button[data-baseweb="tab"] span {{
            color: {PALETTE["muted"]} !important;
        }}

        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {PALETTE["navy"]} !important;
        }}

        button[data-baseweb="tab"][aria-selected="true"] p,
        button[data-baseweb="tab"][aria-selected="true"] span {{
            color: #FFFFFF !important;
        }}

        div[data-baseweb="tab-highlight"],
        div[data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Reusable SaaS Cards */
        .saas-header {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 1.15rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.9rem;
        }}

        h1.saas-header-title {{
            font-size: 1.42rem !important;
            font-weight: 700 !important;
            color: {PALETTE["navy"]} !important;
            margin: 0 !important;
            padding: 0 !important;
            letter-spacing: -0.02em;
            line-height: 1.25 !important;
        }}

        .saas-header-sub {{
            font-size: 0.88rem;
            color: {PALETTE["muted"]} !important;
            margin-top: 0.25rem;
        }}

        .pill-group {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }}

        .saas-pill {{
            display: inline-flex;
            align-items: center;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.34rem 0.75rem;
            border-radius: 999px;
            background-color: #EFF6FF;
            color: {PALETTE["royal_blue"]} !important;
            border: 1px solid #DBEAFE;
            white-space: nowrap;
        }}

        .saas-pill-neutral {{
            background-color: #F1F5F9;
            color: {PALETTE["navy"]} !important;
            border-color: #E2E8F0;
        }}

        .saas-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.9rem;
        }}

        .kpi-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            height: 100%;
            word-break: normal;
            overflow-wrap: normal;
        }}

        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETTE["muted"]} !important;
            margin-bottom: 0.35rem;
            line-height: 1.3;
        }}

        .kpi-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {PALETTE["navy"]} !important;
            line-height: 1.2;
        }}

        .kpi-sub {{
            font-size: 0.8rem;
            color: {PALETTE["muted"]} !important;
            margin-top: 0.3rem;
            line-height: 1.35;
        }}

        .section-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {PALETTE["navy"]} !important;
            margin-bottom: 0.2rem;
        }}

        .section-desc {{
            font-size: 0.86rem;
            color: {PALETTE["muted"]} !important;
            margin-bottom: 0.9rem;
        }}

        .category-badge {{
            display: inline-block;
            padding: 0.36rem 0.85rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            white-space: nowrap;
        }}

        .advice-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["royal_blue"]};
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.65rem;
        }}

        .advice-title {{
            font-size: 0.92rem;
            font-weight: 700;
            color: {PALETTE["navy"]} !important;
            margin-bottom: 0.2rem;
        }}

        .advice-body {{
            font-size: 0.85rem;
            color: {PALETTE["muted"]} !important;
            line-height: 1.45;
        }}

        .disclaimer-box {{
            background-color: #FFFFFF;
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 0.75rem 1rem;
            font-size: 0.82rem;
            color: {PALETTE["muted"]} !important;
            margin-top: 0.5rem;
        }}

        /* Streamlit Form border refinement */
        div[data-testid="stForm"] {{
            background-color: {PALETTE["card"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 12px;
            padding: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}

        /* Sidebar Branding Card */
        .sidebar-brand {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 1.1rem;
        }}

        .sidebar-divider {{
            border-top: 1px solid rgba(255, 255, 255, 0.14);
            margin: 1rem 0 0.85rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Core Logic: Data Loading, Validation, ML Pipeline, Recommendations
# ---------------------------------------------------------------------------
def classify_performance(marks: float) -> tuple[str, str, str]:
    """Map numeric marks [0, 100] to (category, text_color, bg_color)."""
    if marks >= 80.0:
        return "Excellent", PALETTE["excellent"], PALETTE["excellent_bg"]
    if marks >= 65.0:
        return "Good", PALETTE["good"], PALETTE["good_bg"]
    if marks >= 50.0:
        return "Average", PALETTE["average"], PALETTE["average_bg"]
    return "Needs Improvement", PALETTE["needs_imp"], PALETTE["needs_imp_bg"]


def validate_student_inputs(
    attendance: float,
    study_hours: float,
    previous_marks: float,
    assignment_completion: float,
) -> list[str]:
    """Validate manual student input ranges and return error messages if invalid."""
    errors: list[str] = []
    values = {
        "attendance": attendance,
        "study_hours": study_hours,
        "previous_marks": previous_marks,
        "assignment_completion": assignment_completion,
    }
    for col, val in values.items():
        low, high = FEATURE_BOUNDS[col]
        if val is None or np.isnan(val) or val < low or val > high:
            errors.append(f"{COLUMN_LABELS[col]} must be between {low:g} and {high:g}.")
    return errors


def validate_and_clean_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """
    Validate required columns, coerce numeric types, sanitize impossible bounds,
    and report clear warnings/errors without mutating the caller's DataFrame.
    """
    warnings: list[str] = []
    errors: list[str] = []

    if raw_df is None or raw_df.empty:
        errors.append("The dataset is empty. Please upload a CSV file containing student records.")
        return None, warnings, errors

    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing_cols:
        errors.append(
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Expected columns: attendance, study_hours, previous_marks, assignment_completion, final_marks."
        )
        return None, warnings, errors

    df = df[REQUIRED_COLS].copy()
    initial_rows = len(df)

    # Coerce to numeric safely
    non_numeric_counts: dict[str, int] = {}
    for col in REQUIRED_COLS:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        coerced_bad = after_na - before_na
        if coerced_bad > 0:
            non_numeric_counts[col] = coerced_bad

    if non_numeric_counts:
        details = ", ".join(f"{COLUMN_LABELS[k]} ({v})" for k, v in non_numeric_counts.items())
        warnings.append(f"Non-numeric entries were converted to missing values: {details}.")

    # Flag out-of-range values
    for col in FEATURE_COLS:
        low, high = FEATURE_BOUNDS[col]
        out_mask = df[col].notna() & ((df[col] < low) | (df[col] > high))
        out_count = int(out_mask.sum())
        if out_count > 0:
            df.loc[out_mask, col] = np.nan
            warnings.append(
                f"{out_count} out-of-range value(s) in {COLUMN_LABELS[col]} "
                f"(valid {low:g}–{high:g}) were treated as missing and imputed safely during training."
            )

    # Target column must be present and within [0, 100]
    invalid_target_mask = (
        df[TARGET_COL].isna()
        | (df[TARGET_COL] < FEATURE_BOUNDS[TARGET_COL][0])
        | (df[TARGET_COL] > FEATURE_BOUNDS[TARGET_COL][1])
    )
    dropped_target = int(invalid_target_mask.sum())
    if dropped_target > 0:
        df = df.loc[~invalid_target_mask].copy()
        warnings.append(
            f"Excluded {dropped_target} row(s) with missing or invalid Final Marks (must be 0–100)."
        )

    # Drop rows where ALL feature columns are missing
    all_feat_missing = df[FEATURE_COLS].isna().all(axis=1)
    dropped_all_missing = int(all_feat_missing.sum())
    if dropped_all_missing > 0:
        df = df.loc[~all_feat_missing].copy()
        warnings.append(f"Excluded {dropped_all_missing} row(s) with no usable input features.")

    missing_feature_cells = int(df[FEATURE_COLS].isna().sum().sum())
    if missing_feature_cells > 0:
        warnings.append(
            f"Detected {missing_feature_cells} missing input cell(s); median imputation is fit strictly on training data to prevent leakage."
        )

    df = df.reset_index(drop=True)

    if len(df) < 12:
        errors.append(
            f"Only {len(df)} valid student record(s) remain after validation (started with {initial_rows}). "
            "At least 12 valid records are required for train/test splitting and reliable evaluation."
        )
        return None, warnings, errors

    return df, warnings, errors


def load_default_dataset() -> pd.DataFrame:
    """Load the bundled synthetic student dataset."""
    if not DEFAULT_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Default dataset not found at {DEFAULT_DATASET_PATH}. Please restore student_performance.csv."
        )
    return pd.read_csv(DEFAULT_DATASET_PATH)


@st.cache_resource(show_spinner=False)
def train_and_evaluate_models(df_hash: str, df: pd.DataFrame) -> dict[str, Any]:
    """
    Split dataset into train/test sets BEFORE any preprocessing, fit all three
    regression pipelines strictly on training data, and return genuine test metrics.
    """
    del df_hash  # Used solely as a cache key
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    n_rows = len(df)

    if n_rows >= 25:
        test_size: float | int = 0.2
    else:
        test_count = max(3, min(n_rows - 8, int(round(0.2 * n_rows))))
        test_size = test_count

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    min_leaf = max(2, min(4, len(X_train) // 12))

    pipelines = {
        "Linear Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_leaf=max(2, min_leaf // 2),
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Decision Tree Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=5,
                        min_samples_leaf=min_leaf,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    metrics_rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_predictions[name] = y_pred

        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))

        metrics_rows.append(
            {
                "Model": name,
                "R2": r2,
                "MAE": mae,
                "RMSE": rmse,
            }
        )


    # Cross-validation on the complete cleaned dataset. Each fold fits its own
    # preprocessing pipeline, preventing information leakage between folds.
    cv_folds = min(5, n_rows)
    cv_rows: list[dict[str, Any]] = []
    cv_splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    for cv_name, cv_pipe in pipelines.items():
        cv_scores = cross_val_score(
            cv_pipe, X, y, cv=cv_splitter, scoring="r2", n_jobs=None
        )
        cv_rows.append({
            "Model": cv_name,
            "CV R2 Mean": float(np.mean(cv_scores)),
            "CV R2 Std": float(np.std(cv_scores)),
            "Folds": cv_folds,
        })
    cv_metrics_df = pd.DataFrame(cv_rows).sort_values(
        by="CV R2 Mean", ascending=False
    ).reset_index(drop=True)

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        by=["R2", "RMSE"], ascending=[False, True]
    ).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["Model"])

    rf_model = pipelines["Random Forest Regression"].named_steps["model"]
    rf_importance = pd.DataFrame(
        {
            "Feature": [COLUMN_LABELS[c] for c in FEATURE_COLS],
            "Column": FEATURE_COLS,
            "Importance": rf_model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    display_imputer = SimpleImputer(strategy="median").fit(X_train)
    imputed_features = pd.DataFrame(
        display_imputer.transform(X), columns=FEATURE_COLS, index=df.index
    )
    display_df = pd.concat([imputed_features, y], axis=1)
    display_df["performance_category"] = [
        classify_performance(float(m))[0] for m in display_df[TARGET_COL]
    ]

    return {
        "pipelines": pipelines,
        "metrics_df": metrics_df,
        "cv_metrics_df": cv_metrics_df,
        "best_model_name": best_model_name,
        "X_train_count": len(X_train),
        "X_test_count": len(X_test),
        "y_test": y_test.to_numpy(),
        "test_predictions": test_predictions,
        "rf_importance": rf_importance,
        "display_df": display_df,
        "small_dataset": n_rows < 30,
    }


def predict_student_marks(
    pipeline: Pipeline,
    attendance: float,
    study_hours: float,
    previous_marks: float,
    assignment_completion: float,
) -> float:
    """Predict final marks using the fitted sklearn pipeline, clipped to [0, 100]."""
    input_df = pd.DataFrame(
        [
            {
                "attendance": float(attendance),
                "study_hours": float(study_hours),
                "previous_marks": float(previous_marks),
                "assignment_completion": float(assignment_completion),
            }
        ]
    )
    raw_pred = float(pipeline.predict(input_df)[0])
    return float(np.clip(raw_pred, 0.0, 100.0))


def generate_personalized_suggestions(
    attendance: float,
    study_hours: float,
    previous_marks: float,
    assignment_completion: float,
    predicted_marks: float,
) -> list[dict[str, str]]:
    """Create actionable, student-friendly improvement advice based on inputs."""
    suggestions: list[dict[str, str]] = []

    if attendance < 75.0:
        suggestions.append(
            {
                "priority": "High Priority",
                "color": PALETTE["needs_imp"],
                "title": "Raise Class Attendance Above 75%",
                "body": (
                    f"Current attendance is {attendance:.1f}%. Regular lecture and lab attendance "
                    "helps clarify core BCA programming and theory concepts and avoids attendance shortages."
                ),
            }
        )
    elif attendance < 85.0:
        suggestions.append(
            {
                "priority": "Growth Opportunity",
                "color": PALETTE["average"],
                "title": "Push Attendance Toward 85%+",
                "body": (
                    f"Attendance is solid at {attendance:.1f}%. Attending practical sessions consistently "
                    "can strengthen internal assessment and conceptual recall."
                ),
            }
        )

    if study_hours < 2.5:
        suggestions.append(
            {
                "priority": "High Priority",
                "color": PALETTE["needs_imp"],
                "title": "Increase Focused Daily Study Time",
                "body": (
                    f"At {study_hours:.1f} hrs/day, adding 1 to 1.5 structured hours of daily revision "
                    "and coding practice can meaningfully raise exam readiness."
                ),
            }
        )
    elif study_hours > 8.5:
        suggestions.append(
            {
                "priority": "Balance Tip",
                "color": PALETTE["royal_blue"],
                "title": "Optimize Study Quality & Rest",
                "body": (
                    f"You entered {study_hours:.1f} hrs/day. Prioritize active recall, past-paper practice, "
                    "and adequate rest so long study hours stay effective without burnout."
                ),
            }
        )

    if assignment_completion < 75.0:
        suggestions.append(
            {
                "priority": "High Priority",
                "color": PALETTE["needs_imp"],
                "title": "Complete Pending Assignments on Time",
                "body": (
                    f"Assignment completion is {assignment_completion:.1f}%. Completing lab records and "
                    "weekly coursework directly supports internal marks and exam preparation."
                ),
            }
        )

    if previous_marks < 60.0:
        suggestions.append(
            {
                "priority": "Foundation Focus",
                "color": PALETTE["average"],
                "title": "Strengthen Core Prerequisite Topics",
                "body": (
                    f"With previous marks at {previous_marks:.1f}%, schedule weekly topic-wise mock tests "
                    "and seek faculty doubt-clearing sessions on weaker subjects."
                ),
            }
        )

    if not suggestions:
        suggestions.append(
            {
                "priority": "On Track",
                "color": PALETTE["excellent"],
                "title": "Strong Academic Habits Maintained",
                "body": (
                    f"All key indicators look healthy (estimated {predicted_marks:.1f}/100). "
                    "Keep up consistent revision, timed mock exams, and timely project submissions."
                ),
            }
        )

    return suggestions


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def apply_clean_layout(
    fig: go.Figure,
    height: int = 380,
    show_legend_bottom: bool = False,
    right_margin: int = 24,
) -> go.Figure:
    """Apply crisp light-mode SaaS typography, generous margins, and zero title-legend overlap."""
    legend_cfg = dict(
        orientation="h",
        yanchor="top" if show_legend_bottom else "bottom",
        y=-0.22 if show_legend_bottom else 1.02,
        xanchor="center" if show_legend_bottom else "left",
        x=0.5 if show_legend_bottom else 0.0,
        title_text="",
        font=dict(size=11, color=PALETTE["text"]),
    )

    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Plus Jakarta Sans, Inter, sans-serif",
            color=PALETTE["text"],
            size=12,
        ),
        title=dict(
            x=0.02,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=13, color=PALETTE["navy"]),
        ),
        margin=dict(
            l=24,
            r=right_margin,
            t=58 if show_legend_bottom else 68,
            b=64 if show_legend_bottom else 32,
        ),
        legend=legend_cfg,
    )
    fig.update_xaxes(
        automargin=True,
        showgrid=True,
        gridcolor="#F1F5F9",
        zeroline=False,
        title_font=dict(size=12, color=PALETTE["text"]),
        tickfont=dict(size=11, color=PALETTE["muted"]),
    )
    fig.update_yaxes(
        automargin=True,
        showgrid=True,
        gridcolor="#F1F5F9",
        zeroline=False,
        title_font=dict(size=12, color=PALETTE["text"]),
        tickfont=dict(size=11, color=PALETTE["muted"]),
    )
    return fig


def build_gauge_chart(predicted_marks: float, category_color: str) -> go.Figure:
    """Create a crisp performance gauge indicator with unobstructed center readout."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(predicted_marks, 1),
            number={"suffix": "%", "font": {"size": 30, "color": PALETTE["navy"]}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": PALETTE["muted"],
                    "tickfont": {"size": 11, "color": PALETTE["muted"]},
                },
                "bar": {"color": category_color, "thickness": 0.26},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#FEE2E2"},
                    {"range": [50, 65], "color": "#FEF3C7"},
                    {"range": [65, 80], "color": "#DBEAFE"},
                    {"range": [80, 100], "color": "#D1FAE5"},
                ],
                "threshold": {
                    "line": {"color": PALETTE["navy"], "width": 3},
                    "thickness": 0.72,
                    "value": predicted_marks,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=36, r=36, t=30, b=16),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
    )
    return fig


def build_scatter_with_trend(
    df: pd.DataFrame, x_col: str, y_col: str, title: str
) -> go.Figure:
    """Scatter plot colored by performance category with linear trendline."""
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color="performance_category",
        category_orders={"performance_category": CATEGORY_ORDER},
        color_discrete_map=CATEGORY_COLORS,
        labels={
            x_col: COLUMN_LABELS[x_col],
            y_col: COLUMN_LABELS[y_col],
            "performance_category": "Category",
        },
        title=title,
        opacity=0.84,
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0.6, color="#FFFFFF")))

    valid = df[[x_col, y_col]].dropna()
    if len(valid) >= 2 and valid[x_col].nunique() > 1:
        slope, intercept = np.polyfit(valid[x_col], valid[y_col], 1)
        x_line = np.linspace(valid[x_col].min(), valid[x_col].max(), 50)
        y_line = np.clip(slope * x_line + intercept, 0, 100)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Trendline",
                line=dict(color=PALETTE["navy"], width=2, dash="dash"),
            )
        )

    return apply_clean_layout(fig, height=390, show_legend_bottom=True)


# ---------------------------------------------------------------------------
# Session State Management (Sidebar <-> Prediction Form Sync + Reset)
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize canonical input values, uploader key, and prediction state."""
    defaults = {
        "att_val": DEFAULT_INPUTS["attendance"],
        "study_val": DEFAULT_INPUTS["study_hours"],
        "prev_val": DEFAULT_INPUTS["previous_marks"],
        "assign_val": DEFAULT_INPUTS["assignment_completion"],
        "selected_model": "Random Forest Regression",
        "uploader_key": 0,
        "has_predicted": True,
        "sb_att": DEFAULT_INPUTS["attendance"],
        "sb_study": DEFAULT_INPUTS["study_hours"],
        "sb_prev": DEFAULT_INPUTS["previous_marks"],
        "sb_assign": DEFAULT_INPUTS["assignment_completion"],
        "sb_model": "Random Forest Regression",
        "main_att": DEFAULT_INPUTS["attendance"],
        "main_study": DEFAULT_INPUTS["study_hours"],
        "main_prev": DEFAULT_INPUTS["previous_marks"],
        "main_assign": DEFAULT_INPUTS["assignment_completion"],
        "main_model": "Random Forest Regression",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_from_sidebar() -> None:
    """Synchronize sidebar inputs to canonical state and main prediction form."""
    st.session_state["att_val"] = float(st.session_state["sb_att"])
    st.session_state["study_val"] = float(st.session_state["sb_study"])
    st.session_state["prev_val"] = float(st.session_state["sb_prev"])
    st.session_state["assign_val"] = float(st.session_state["sb_assign"])
    st.session_state["selected_model"] = str(st.session_state["sb_model"])

    st.session_state["main_att"] = st.session_state["att_val"]
    st.session_state["main_study"] = st.session_state["study_val"]
    st.session_state["main_prev"] = st.session_state["prev_val"]
    st.session_state["main_assign"] = st.session_state["assign_val"]
    st.session_state["main_model"] = st.session_state["selected_model"]
    st.session_state["has_predicted"] = True


def sync_from_form() -> None:
    """Synchronize main form inputs to canonical state and sidebar widgets."""
    st.session_state["att_val"] = float(st.session_state["main_att"])
    st.session_state["study_val"] = float(st.session_state["main_study"])
    st.session_state["prev_val"] = float(st.session_state["main_prev"])
    st.session_state["assign_val"] = float(st.session_state["main_assign"])
    st.session_state["selected_model"] = str(st.session_state["main_model"])

    st.session_state["sb_att"] = st.session_state["att_val"]
    st.session_state["sb_study"] = st.session_state["study_val"]
    st.session_state["sb_prev"] = st.session_state["prev_val"]
    st.session_state["sb_assign"] = st.session_state["assign_val"]
    st.session_state["sb_model"] = st.session_state["selected_model"]
    st.session_state["has_predicted"] = True


def reset_all_controls() -> None:
    """Reset student inputs, model choice, and uploaded dataset back to defaults."""
    for state_key, val_key in [
        ("att_val", "attendance"),
        ("study_val", "study_hours"),
        ("prev_val", "previous_marks"),
        ("assign_val", "assignment_completion"),
        ("sb_att", "attendance"),
        ("sb_study", "study_hours"),
        ("sb_prev", "previous_marks"),
        ("sb_assign", "assignment_completion"),
        ("main_att", "attendance"),
        ("main_study", "study_hours"),
        ("main_prev", "previous_marks"),
        ("main_assign", "assignment_completion"),
    ]:
        st.session_state[state_key] = DEFAULT_INPUTS[val_key]

    st.session_state["selected_model"] = "Random Forest Regression"
    st.session_state["sb_model"] = "Random Forest Regression"
    st.session_state["main_model"] = "Random Forest Regression"
    st.session_state["uploader_key"] += 1
    st.session_state["has_predicted"] = True


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    init_session_state()

    # ---------------------- Sidebar ----------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div style="display:flex; align-items:center; gap:0.7rem;">
                    <div style="background:#2563EB; width:38px; height:38px; border-radius:9px;
                                display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF"
                             stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M22 10v6M2 10l10-5 10 5-10 5z"/>
                            <path d="M6 12v5c3 3 9 3 12 0v-5"/>
                        </svg>
                    </div>
                    <div>
                        <div style="font-size:0.95rem; font-weight:700; color:#FFFFFF; line-height:1.2;">
                            EduMetrics AI
                        </div>
                        <div style="font-size:0.72rem; color:#CBD5E1; margin-top:2px;">
                            BCA Academic Predictor
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Student Parameters")
        st.caption("Adjust values below or directly in the Prediction tab.")

        st.slider(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            key="sb_att",
            on_change=sync_from_sidebar,
        )
        st.slider(
            "Daily Study Hours",
            min_value=0.0,
            max_value=16.0,
            step=0.5,
            key="sb_study",
            on_change=sync_from_sidebar,
        )
        st.slider(
            "Previous Marks (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            key="sb_prev",
            on_change=sync_from_sidebar,
        )
        st.slider(
            "Assignment Completion (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            key="sb_assign",
            on_change=sync_from_sidebar,
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown("### Prediction Model")
        st.selectbox(
            "Select ML Algorithm",
            options=MODEL_NAMES,
            key="sb_model",
            on_change=sync_from_sidebar,
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown("### Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload Custom Student CSV",
            type=["csv"],
            key=f"csv_uploader_{st.session_state['uploader_key']}",
            help="Required columns: attendance, study_hours, previous_marks, assignment_completion, final_marks",
        )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.button("Reset Controls", on_click=reset_all_controls, width="stretch")

    # ---------------------- Load & Validate Dataset ----------------------
    dataset_label = "Sample Synthetic Dataset (200 Records)"
    is_custom_dataset = False

    try:
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file)
            dataset_label = f"Uploaded CSV: {uploaded_file.name}"
            is_custom_dataset = True
        else:
            raw_df = load_default_dataset()
    except Exception as exc:
        st.error(f"Unable to read CSV dataset: {exc}")
        st.stop()

    cleaned_df, data_warnings, data_errors = validate_and_clean_dataset(raw_df)

    # ---------------------- Top SaaS Header ----------------------
    active_model_name = st.session_state["selected_model"]
    record_badge = f"{len(cleaned_df)} Records" if cleaned_df is not None else "Invalid Dataset"

    st.markdown(
        f"""
        <div class="saas-header">
            <div>
                <h1 class="saas-header-title">Student Attendance & Performance Predictor</h1>
                <div class="saas-header-sub">
                    Academic performance estimation dashboard using supervised regression models
                </div>
            </div>
            <div class="pill-group">
                <span class="saas-pill">{dataset_label}</span>
                <span class="saas-pill saas-pill-neutral">{record_badge}</span>
                <span class="saas-pill saas-pill-neutral">Model: {active_model_name}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_custom_dataset:
        st.markdown(
            """
            <div class="notice-banner">
                <strong>Sample Dataset Notice:</strong> The built-in dataset (<code>student_performance.csv</code>)
                contains reproducible synthetic educational data for demonstration purposes — not actual college student records.
            </div>
            """,
            unsafe_allow_html=True,
        )

    for warn in data_warnings:
        st.warning(warn)

    if data_errors or cleaned_df is None:
        for err in data_errors:
            st.error(err)
        st.stop()

    # ---------------------- Train & Evaluate ML Pipelines ----------------------
    df_hash = pd.util.hash_pandas_object(cleaned_df, index=True).to_numpy().tobytes().hex()
    ml_bundle = train_and_evaluate_models(df_hash, cleaned_df)
    display_df: pd.DataFrame = ml_bundle["display_df"]
    metrics_df: pd.DataFrame = ml_bundle["metrics_df"]
    best_model_name: str = ml_bundle["best_model_name"]

    if ml_bundle["small_dataset"]:
        st.warning(
            f"Small Dataset Notice: Using {len(cleaned_df)} records "
            f"({ml_bundle['X_train_count']} train / {ml_bundle['X_test_count']} test). "
            "Metrics may vary with small sample sizes."
        )

    # ---------------------- Four Dashboard Sections ----------------------
    tab_pred, tab_explore, tab_models, tab_insights, tab_batch, tab_profile = st.tabs(
        [
            "Performance Prediction",
            "Student Data Explorer",
            "Model Performance",
            "Student Insights",
            "Batch Prediction",
            "Student Profile",
        ]
    )

    # =======================================================================
    # SECTION A: STUDENT PERFORMANCE PREDICTION
    # =======================================================================
    with tab_pred:
        col_form, col_result = st.columns([1.05, 1.15], gap="large")

        with col_form:
            st.markdown('<div class="section-title">Student Academic Input Form</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-desc">Enter student habits and prior score, select a trained model, and click Predict.</div>',
                unsafe_allow_html=True,
            )

            with st.form("prediction_form"):
                student_name = st.text_input("Student Name (optional)", key="student_name")
                student_id = st.text_input("Student ID / Roll No. (optional)", key="student_id")
                c1, c2 = st.columns(2)
                with c1:
                    st.number_input(
                        "Attendance (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        key="main_att",
                    )
                    st.number_input(
                        "Previous Marks (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        key="main_prev",
                    )
                with c2:
                    st.number_input(
                        "Daily Study Hours",
                        min_value=0.0,
                        max_value=16.0,
                        step=0.5,
                        key="main_study",
                    )
                    st.number_input(
                        "Assignment Completion (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        key="main_assign",
                    )

                st.selectbox(
                    "Regression Model",
                    options=MODEL_NAMES,
                    key="main_model",
                )

                st.form_submit_button(
                    "Predict Performance",
                    type="primary",
                    width="stretch",
                    on_click=sync_from_form,
                )

            st.markdown(
                """
                <div class="disclaimer-box">
                    <strong>Disclaimer:</strong> Predicted marks represent an estimated academic performance
                    category derived from historical/synthetic patterns — not a guaranteed real examination outcome.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_result:
            att = float(st.session_state["att_val"])
            study = float(st.session_state["study_val"])
            prev = float(st.session_state["prev_val"])
            assign = float(st.session_state["assign_val"])
            chosen_model = str(st.session_state["selected_model"])

            input_errors = validate_student_inputs(att, study, prev, assign)
            if input_errors:
                for err in input_errors:
                    st.error(err)
            else:
                active_pipeline = ml_bundle["pipelines"][chosen_model]
                predicted_marks = predict_student_marks(
                    active_pipeline, att, study, prev, assign
                )
                category, cat_color, cat_bg = classify_performance(predicted_marks)
                dataset_avg_marks = float(display_df[TARGET_COL].mean())
                delta_vs_avg = predicted_marks - dataset_avg_marks

                st.markdown(
                    f"""
                    <div class="saas-card">
                        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:0.75rem;">
                            <div>
                                <div class="kpi-label">Predicted Examination Marks</div>
                                <div style="font-size:2.3rem; font-weight:700; color:{PALETTE["navy"]}; line-height:1.15;">
                                    {predicted_marks:.1f}%
                                </div>
                                <div class="kpi-sub">
                                    {delta_vs_avg:+.1f} pts vs dataset average ({dataset_avg_marks:.1f}%) · {chosen_model}
                                </div>
                            </div>
                            <div style="text-align:right;">
                                <div class="kpi-label">Performance Category</div>
                                <span class="category-badge" style="color:{cat_color}; background-color:{cat_bg}; border:1px solid {cat_color}33;">
                                    {category}
                                </span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.plotly_chart(
                    build_gauge_chart(predicted_marks, cat_color),
                    width="stretch",
                    theme=None,
                    config={"displayModeBar": False},
                )

                report_df = pd.DataFrame(
                    [
                        {
                            "student_name": st.session_state.get("student_name", ""),
                            "student_id": st.session_state.get("student_id", ""),
                            "attendance": att,
                            "study_hours": study,
                            "previous_marks": prev,
                            "assignment_completion": assign,
                            "model_used": chosen_model,
                            "predicted_final_marks": round(predicted_marks, 2),
                            "performance_category": category,
                        }
                    ]
                )
                st.download_button(
                    "Download Prediction Report (CSV)",
                    data=report_df.to_csv(index=False).encode("utf-8"),
                    file_name="student_prediction_report.csv",
                    mime="text/csv",
                )

        if not validate_student_inputs(
            float(st.session_state["att_val"]),
            float(st.session_state["study_val"]),
            float(st.session_state["prev_val"]),
            float(st.session_state["assign_val"]),
        ):
            st.markdown("### Personalized Improvement Suggestions")
            suggestions = generate_personalized_suggestions(
                float(st.session_state["att_val"]),
                float(st.session_state["study_val"]),
                float(st.session_state["prev_val"]),
                float(st.session_state["assign_val"]),
                predicted_marks,
            )
            s_cols = st.columns(min(len(suggestions), 2))
            for idx, item in enumerate(suggestions):
                with s_cols[idx % len(s_cols)]:
                    st.markdown(
                        f"""
                        <div class="advice-card" style="border-left-color:{item["color"]};">
                            <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:{item["color"]}; margin-bottom:0.2rem;">
                                {item["priority"]}
                            </div>
                            <div class="advice-title">{item["title"]}</div>
                            <div class="advice-body">{item["body"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # =======================================================================
    # SECTION B: STUDENT DATA EXPLORER
    # =======================================================================
    with tab_explore:
        k1, k2, k3, k4 = st.columns(4)
        kpis = [
            ("Student Records", f"{len(display_df)}", "Validated records in dataset"),
            ("Avg Attendance", f"{display_df['attendance'].mean():.1f}%", "Mean class attendance rate"),
            ("Avg Study Hours", f"{display_df['study_hours'].mean():.2f} hrs", "Mean daily self-study duration"),
            ("Avg Exam Marks", f"{display_df['final_marks'].mean():.1f}%", "Mean final examination score"),
        ]
        for col_widget, (label, val, sub) in zip([k1, k2, k3, k4], kpis):
            with col_widget:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-value">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_att = build_scatter_with_trend(
                display_df,
                x_col="attendance",
                y_col="final_marks",
                title="Attendance vs Final Marks",
            )
            st.plotly_chart(fig_att, width="stretch", theme=None)

        with ch2:
            fig_study = build_scatter_with_trend(
                display_df,
                x_col="study_hours",
                y_col="final_marks",
                title="Study Hours vs Final Marks",
            )
            st.plotly_chart(fig_study, width="stretch", theme=None)

        dist1, dist2 = st.columns(2)
        with dist1:
            cat_counts = (
                display_df["performance_category"]
                .value_counts()
                .reindex(CATEGORY_ORDER, fill_value=0)
                .reset_index()
            )
            cat_counts.columns = ["Performance Category", "Students"]
            fig_cat = px.bar(
                cat_counts,
                x="Performance Category",
                y="Students",
                color="Performance Category",
                color_discrete_map=CATEGORY_COLORS,
                text="Students",
                title="Performance Category Distribution",
            )
            fig_cat.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
            max_cat_count = max(1, int(cat_counts["Students"].max()))
            fig_cat.update_yaxes(range=[0, max_cat_count * 1.18])
            st.plotly_chart(
                apply_clean_layout(fig_cat, height=360),
                width="stretch",
                theme=None,
            )

        with dist2:
            fig_hist = px.histogram(
                display_df,
                x="final_marks",
                nbins=16,
                color_discrete_sequence=[PALETTE["royal_blue"]],
                labels={"final_marks": "Final Marks (%)"},
                title="Final Marks Score Distribution",
            )
            fig_hist.update_traces(marker_line_color="#FFFFFF", marker_line_width=1)
            fig_hist.update_yaxes(title_text="Student Count", rangemode="tozero")
            st.plotly_chart(
                apply_clean_layout(fig_hist, height=360),
                width="stretch",
                theme=None,
            )

        st.markdown("### Dataset Preview")
        f1, f2, f3 = st.columns([1.8, 1.0, 0.9])
        with f1:
            selected_cats = st.multiselect(
                "Filter by Performance Category",
                options=CATEGORY_ORDER,
                default=CATEGORY_ORDER,
            )
        with f2:
            preview_rows = st.slider(
                "Rows to display",
                min_value=5,
                max_value=min(200, len(display_df)),
                value=min(15, len(display_df)),
            )
        with f3:
            filtered_df = display_df[display_df["performance_category"].isin(selected_cats)]
            st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
            st.download_button(
                "Export CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="student_performance_export.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(
            filtered_df.head(preview_rows).rename(
                columns={**COLUMN_LABELS, "performance_category": "Performance Category"}
            ),
            width="stretch",
            hide_index=True,
        )

    # =======================================================================
    # SECTION C: MODEL PERFORMANCE
    # =======================================================================
    with tab_models:
        best_row = metrics_df.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        model_kpis = [
            ("Top Test Model", best_model_name, "Highest test-set R² score"),
            ("Best R² Score", f"{best_row['R2']:.4f}", "Variance explained on test set"),
            ("Best Test MAE", f"{best_row['MAE']:.2f} pts", "Mean absolute prediction error"),
            ("Best Test RMSE", f"{best_row['RMSE']:.2f} pts", "Root mean squared error"),
        ]
        for col_widget, (label, val, sub) in zip([m1, m2, m3, m4], model_kpis):
            with col_widget:
                val_size = "1.02rem" if label == "Top Test Model" else "1.48rem"
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-value" style="font-size:{val_size};">{val}</div>
                        <div class="kpi-sub">{sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

        mc1, mc2 = st.columns(2)
        with mc1:
            fig_r2 = px.bar(
                metrics_df,
                x="Model",
                y="R2",
                color="Model",
                text=metrics_df["R2"].map(lambda v: f"{v:.3f}"),
                color_discrete_sequence=[PALETTE["navy"], PALETTE["royal_blue"], PALETTE["sky_blue"]],
                title="Test R² Score by Model",
            )
            fig_r2.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
            fig_r2.update_yaxes(range=[min(0.0, float(metrics_df["R2"].min()) - 0.1), 1.12])
            st.plotly_chart(apply_clean_layout(fig_r2, height=370), width="stretch", theme=None)

        with mc2:
            err_melted = metrics_df.melt(
                id_vars="Model",
                value_vars=["MAE", "RMSE"],
                var_name="Metric",
                value_name="Error (Marks)",
            )
            fig_err = px.bar(
                err_melted,
                x="Model",
                y="Error (Marks)",
                color="Metric",
                barmode="group",
                text=err_melted["Error (Marks)"].map(lambda v: f"{v:.2f}"),
                color_discrete_map={"MAE": PALETTE["royal_blue"], "RMSE": PALETTE["navy"]},
                title="MAE & RMSE Error Comparison",
            )
            fig_err.update_traces(textposition="outside", cliponaxis=False)
            max_err = max(1.0, float(err_melted["Error (Marks)"].max()))
            fig_err.update_yaxes(range=[0, max_err * 1.22])
            st.plotly_chart(
                apply_clean_layout(fig_err, height=390, show_legend_bottom=True),
                width="stretch",
                theme=None,
            )

        inspect_model = st.selectbox(
            "Inspect Actual vs Predicted on Held-Out Test Set",
            options=MODEL_NAMES,
            index=MODEL_NAMES.index(active_model_name),
        )
        y_test_arr = ml_bundle["y_test"]
        y_pred_arr = ml_bundle["test_predictions"][inspect_model]
        eval_df = pd.DataFrame(
            {"Actual Marks": y_test_arr, "Predicted Marks": y_pred_arr}
        )
        fig_avp = px.scatter(
            eval_df,
            x="Actual Marks",
            y="Predicted Marks",
            color_discrete_sequence=[PALETTE["royal_blue"]],
            title=f"Actual vs Predicted — {inspect_model}",
        )
        fig_avp.update_traces(marker=dict(size=9, opacity=0.85), name="Test Samples", showlegend=True)
        fig_avp.add_trace(
            go.Scatter(
                x=[0, 100],
                y=[0, 100],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color=PALETTE["navy"], dash="dash", width=2),
            )
        )
        fig_avp.update_xaxes(range=[15, 102])
        fig_avp.update_yaxes(range=[15, 102])
        st.plotly_chart(
            apply_clean_layout(fig_avp, height=380, show_legend_bottom=True),
            width="stretch",
            theme=None,
        )


        st.markdown("### Cross-Validation Results")
        st.caption(
            f"{int(ml_bundle['cv_metrics_df']['Folds'].max())}-fold shuffled cross-validation "
            "using the full dataset. Higher mean R² is better; standard deviation indicates variation."
        )
        cv_display = ml_bundle["cv_metrics_df"].copy()
        cv_display["CV R2 Mean"] = cv_display["CV R2 Mean"].map(lambda x: f"{x:.4f}")
        cv_display["CV R2 Std"] = cv_display["CV R2 Std"].map(lambda x: f"{x:.4f}")
        st.dataframe(cv_display, width="stretch", hide_index=True)
        st.download_button(
            "Download Cross-Validation Results (CSV)",
            data=ml_bundle["cv_metrics_df"].to_csv(index=False).encode("utf-8"),
            file_name="cross_validation_results.csv",
            mime="text/csv",
        )

        st.markdown("### Evaluation Summary Table")
        st.caption(
            f"Evaluated on {ml_bundle['X_test_count']} unseen test records "
            f"after training on {ml_bundle['X_train_count']} records with leak-free pipeline preprocessing."
        )
        formatted_metrics = metrics_df.copy()
        formatted_metrics["R2"] = formatted_metrics["R2"].map(lambda x: f"{x:.4f}")
        formatted_metrics["MAE"] = formatted_metrics["MAE"].map(lambda x: f"{x:.3f}")
        formatted_metrics["RMSE"] = formatted_metrics["RMSE"].map(lambda x: f"{x:.3f}")
        st.dataframe(formatted_metrics, width="stretch", hide_index=True)

        st.download_button(
            "Download Model Metrics (CSV)",
            data=metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="model_performance_metrics.csv",
            mime="text/csv",
        )

    # =======================================================================
    # SECTION D: STUDENT INSIGHTS
    # =======================================================================
    with tab_insights:
        st.markdown("### Key Factors Associated with Academic Performance")
        st.caption(
            "Computed directly from the active dataset using Pearson correlation and Random Forest feature importance."
        )

        corr_rows = []
        for col in FEATURE_COLS:
            corr_val = float(display_df[col].corr(display_df[TARGET_COL]))
            corr_rows.append(
                {
                    "Feature": COLUMN_LABELS[col],
                    "Column": col,
                    "Correlation with Final Marks": round(corr_val, 3),
                }
            )
        corr_df = pd.DataFrame(corr_rows).sort_values(
            "Correlation with Final Marks", ascending=True
        )
        imp_df = ml_bundle["rf_importance"].sort_values("Importance", ascending=True)

        in1, in2 = st.columns(2)
        with in1:
            fig_corr = px.bar(
                corr_df,
                x="Correlation with Final Marks",
                y="Feature",
                orientation="h",
                labels={"Correlation with Final Marks": "Pearson Correlation (r)"},
                text=corr_df["Correlation with Final Marks"].map(lambda v: f"{v:.2f}"),
                color_discrete_sequence=[PALETTE["royal_blue"]],
                title="Pearson Correlation (r)",
            )
            fig_corr.update_traces(textposition="outside", cliponaxis=False)
            fig_corr.update_xaxes(
                range=[min(0.0, float(corr_df["Correlation with Final Marks"].min()) - 0.1), 1.15]
            )
            fig_corr_layout = apply_clean_layout(fig_corr, height=340, right_margin=48)
            fig_corr_layout.update_yaxes(title_text="", automargin=True)
            st.plotly_chart(
                fig_corr_layout,
                width="stretch",
                theme=None,
            )

        with in2:
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                labels={"Importance": "Relative Importance"},
                text=imp_df["Importance"].map(lambda v: f"{v * 100:.1f}%"),
                color_discrete_sequence=[PALETTE["navy"]],
                title="RF Feature Importance",
            )
            fig_imp.update_traces(textposition="outside", cliponaxis=False)
            fig_imp.update_xaxes(range=[0, float(imp_df["Importance"].max()) * 1.28])
            fig_imp_layout = apply_clean_layout(fig_imp, height=340, right_margin=52)
            fig_imp_layout.update_yaxes(title_text="", automargin=True)
            st.plotly_chart(
                fig_imp_layout,
                width="stretch",
                theme=None,
            )

        st.markdown("### Habit-by-Bracket Performance Breakdown")
        b1, b2, b3 = st.columns(3)

        with b1:
            att_bins = pd.cut(
                display_df["attendance"],
                bins=[-0.1, 60, 75, 85, 100.1],
                labels=["< 60%", "60–74%", "75–84%", "85–100%"],
            )
            att_grp = (
                display_df.groupby(att_bins, observed=False)[TARGET_COL]
                .agg(["mean", "count"])
                .reset_index()
            )
            att_grp.columns = ["Attendance Group", "Avg Final Marks", "Students"]
            fig_b1 = px.bar(
                att_grp,
                x="Attendance Group",
                y="Avg Final Marks",
                text=att_grp["Avg Final Marks"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "—"),
                color_discrete_sequence=[PALETTE["royal_blue"]],
                title="Attendance Impact",
            )
            fig_b1.update_traces(textposition="outside", cliponaxis=False)
            fig_b1.update_yaxes(range=[0, 110])
            st.plotly_chart(apply_clean_layout(fig_b1, height=340), width="stretch", theme=None)

        with b2:
            study_bins = pd.cut(
                display_df["study_hours"],
                bins=[-0.1, 2.0, 4.0, 6.0, 24.0],
                labels=["< 2 hrs", "2–3.9 hrs", "4–5.9 hrs", "6+ hrs"],
            )
            study_grp = (
                display_df.groupby(study_bins, observed=False)[TARGET_COL]
                .agg(["mean", "count"])
                .reset_index()
            )
            study_grp.columns = ["Daily Study", "Avg Final Marks", "Students"]
            fig_b2 = px.bar(
                study_grp,
                x="Daily Study",
                y="Avg Final Marks",
                text=study_grp["Avg Final Marks"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "—"),
                color_discrete_sequence=[PALETTE["sky_blue"]],
                title="Study Habits Impact",
            )
            fig_b2.update_traces(textposition="outside", cliponaxis=False)
            fig_b2.update_yaxes(range=[0, 110])
            st.plotly_chart(apply_clean_layout(fig_b2, height=340), width="stretch", theme=None)

        with b3:
            assign_bins = pd.cut(
                display_df["assignment_completion"],
                bins=[-0.1, 60, 80, 100.1],
                labels=["< 60%", "60–79%", "80–100%"],
            )
            assign_grp = (
                display_df.groupby(assign_bins, observed=False)[TARGET_COL]
                .agg(["mean", "count"])
                .reset_index()
            )
            assign_grp.columns = ["Assignments", "Avg Final Marks", "Students"]
            fig_b3 = px.bar(
                assign_grp,
                x="Assignments",
                y="Avg Final Marks",
                text=assign_grp["Avg Final Marks"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "—"),
                color_discrete_sequence=[PALETTE["navy"]],
                title="Assignment Impact",
            )
            fig_b3.update_traces(textposition="outside", cliponaxis=False)
            fig_b3.update_yaxes(range=[0, 110])
            st.plotly_chart(apply_clean_layout(fig_b3, height=340), width="stretch", theme=None)

        top_factor = ml_bundle["rf_importance"].iloc[0]["Feature"]
        high_att_avg = display_df.loc[display_df["attendance"] >= 75, TARGET_COL].mean()
        low_att_avg = display_df.loc[display_df["attendance"] < 75, TARGET_COL].mean()
        high_assign_avg = display_df.loc[display_df["assignment_completion"] >= 80, TARGET_COL].mean()
        low_assign_avg = display_df.loc[display_df["assignment_completion"] < 80, TARGET_COL].mean()

        st.markdown("### Practical Academic Recommendations")
        p1, p2, p3 = st.columns(3)
        with p1:
            att_diff_text = (
                f"{high_att_avg - low_att_avg:+.1f} marks higher"
                if pd.notna(high_att_avg) and pd.notna(low_att_avg)
                else "stronger overall results"
            )
            st.markdown(
                f"""
                <div class="advice-card">
                    <div class="advice-title">Consistent Attendance Matters</div>
                    <div class="advice-body">
                        Students with 75%+ attendance average <strong>{att_diff_text}</strong> compared
                        to those below 75%. Maintaining regular lecture attendance builds steady conceptual clarity.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f"""
                <div class="advice-card">
                    <div class="advice-title">Primary Driver: {top_factor}</div>
                    <div class="advice-body">
                        In the Random Forest model, <strong>{top_factor}</strong> carries the highest predictive
                        weight. Early identification of struggling learners allows timely mentoring.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p3:
            assign_diff_text = (
                f"{high_assign_avg - low_assign_avg:+.1f} marks higher"
                if pd.notna(high_assign_avg) and pd.notna(low_assign_avg)
                else "consistently higher scores"
            )
            st.markdown(
                f"""
                <div class="advice-card">
                    <div class="advice-title">Assignment Discipline Pays Off</div>
                    <div class="advice-body">
                        Students completing 80%+ of assignments score <strong>{assign_diff_text}</strong>
                        than peers below 80%. Weekly lab and assignment tracking is a practical lever.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


    # =======================================================================
    # SECTION E: BATCH PREDICTION
    # =======================================================================
    with tab_batch:
        st.markdown("### Predict Performance for Multiple Students")
        st.caption(
            "Upload a CSV containing attendance, study_hours, previous_marks, "
            "and assignment_completion. final_marks is not required."
        )
        batch_file = st.file_uploader(
            "Upload batch student CSV",
            type=["csv"],
            key="batch_prediction_upload",
        )
        st.download_button(
            "Download Batch CSV Template",
            data=pd.DataFrame(columns=FEATURE_COLS).to_csv(index=False).encode("utf-8"),
            file_name="batch_prediction_template.csv",
            mime="text/csv",
        )
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                missing_features = [c for c in FEATURE_COLS if c not in batch_df.columns]
                if missing_features:
                    st.error("Missing required columns: " + ", ".join(missing_features))
                elif batch_df.empty:
                    st.error("The uploaded CSV contains no student rows.")
                else:
                    batch_inputs = batch_df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
                    invalid_counts = batch_inputs.isna().sum()
                    if invalid_counts.sum() > 0:
                        st.error(
                            "Some required feature values are missing or non-numeric: "
                            + ", ".join(f"{k} ({v})" for k, v in invalid_counts.items() if v > 0)
                        )
                    elif (
                        (batch_inputs["attendance"] < 0).any()
                        or (batch_inputs["attendance"] > 100).any()
                        or (batch_inputs["previous_marks"] < 0).any()
                        or (batch_inputs["previous_marks"] > 100).any()
                        or (batch_inputs["assignment_completion"] < 0).any()
                        or (batch_inputs["assignment_completion"] > 100).any()
                        or (batch_inputs["study_hours"] < 0).any()
                        or (batch_inputs["study_hours"] > 16).any()
                    ):
                        st.error("Check ranges: percentages must be 0–100 and study hours 0–16.")
                    else:
                        batch_model_name = st.selectbox(
                            "Model for batch predictions", options=MODEL_NAMES,
                            key="batch_model_choice"
                        )
                        if st.button("Generate Batch Predictions", type="primary"):
                            batch_predictions = ml_bundle["pipelines"][batch_model_name].predict(batch_inputs)
                            output_df = batch_df.copy()
                            output_df["predicted_final_marks"] = np.clip(batch_predictions, 0, 100).round(2)
                            output_df["performance_category"] = [
                                classify_performance(float(v))[0]
                                for v in output_df["predicted_final_marks"]
                            ]
                            st.success(f"Generated predictions for {len(output_df)} student(s).")
                            st.dataframe(output_df, width="stretch", hide_index=True)
                            st.download_button(
                                "Download Batch Prediction Report",
                                data=output_df.to_csv(index=False).encode("utf-8"),
                                file_name="batch_student_predictions.csv",
                                mime="text/csv",
                            )
            except Exception as exc:
                st.error(f"Could not process batch CSV: {exc}")

    # =======================================================================
    # SECTION F: INDIVIDUAL STUDENT PROFILE
    # =======================================================================
    with tab_profile:
        st.markdown("### Individual Student Profile & Report")
        st.caption(
            "Choose a row from the active dataset to inspect its recorded academic indicators. "
            "This profile is descriptive and does not identify a real student unless your uploaded data does."
        )
        profile_index = st.number_input(
            "Dataset row number (starting at 1)",
            min_value=1, max_value=len(display_df), value=1, step=1,
            key="profile_row_number"
        )
        profile = display_df.iloc[int(profile_index) - 1]
        profile_report = pd.DataFrame([{
            "dataset_row": int(profile_index),
            "attendance": float(profile["attendance"]),
            "study_hours": float(profile["study_hours"]),
            "previous_marks": float(profile["previous_marks"]),
            "assignment_completion": float(profile["assignment_completion"]),
            "recorded_final_marks": float(profile["final_marks"]),
            "performance_category": str(profile["performance_category"]),
        }])
        p1, p2, p3 = st.columns(3)
        p1.metric("Recorded Final Marks", f"{profile['final_marks']:.1f}%")
        p2.metric("Attendance", f"{profile['attendance']:.1f}%")
        p3.metric("Daily Study", f"{profile['study_hours']:.1f} hrs")
        st.dataframe(profile_report, width="stretch", hide_index=True)
        st.download_button(
            "Download Individual Student Profile (CSV)",
            data=profile_report.to_csv(index=False).encode("utf-8"),
            file_name=f"student_profile_row_{int(profile_index)}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
