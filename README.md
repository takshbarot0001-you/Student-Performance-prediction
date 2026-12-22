# Student Attendance & Performance Predictor

**Project type:** Machine Learning / Regression / Streamlit dashboard  
**Prepared for:** Bharat Cares – CSRBOX / IBM internship project submission
**Student:** Taksh Maheshbhai Barot
**Institute:** SOCCA
**Mentor:** Not provided  
**Application name:** EduMetrics AI

## Overview
This project estimates a student's final examination marks from four academic indicators:
- Attendance percentage
- Daily study hours
- Previous marks
- Assignment completion percentage

It compares three supervised regression algorithms: Linear Regression, Random Forest Regression and Decision Tree Regression.

## Features
- Interactive Streamlit dashboard
- Single-student performance prediction
- Individual student profile from the active dataset
- Batch prediction from a CSV upload
- Dataset upload, validation and exploration
- Model comparison using test-set R², MAE and RMSE
- K-fold cross-validation
- Charts, student insights and CSV downloads
- Personalized improvement suggestions

## Project files
```text
Student_Attendance_Performance_Predictor/
├── app.py
├── student_performance.csv
├── requirements.txt
├── README.md
├── PROJECT_REPORT.docx
├── PROJECT_REPORT.pdf
├── PROJECT_PRESENTATION.pptx
├── TESTING_REPORT.md
├── VIVA_QUESTIONS.md
├── SUBMISSION_CHECKLIST.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── tests/
    └── test_dataset.py
```

## Run locally
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the application:
   `streamlit run app.py`

The browser will open the dashboard. If it does not, use the local URL printed in the terminal.

## Dataset format
The bundled dataset uses these exact columns:
`attendance, study_hours, previous_marks, assignment_completion, final_marks`

For batch prediction, upload a CSV containing the four feature columns. The target column `final_marks` is not needed for prediction.

## Important dataset note
The included `student_performance.csv` is synthetic demonstration data, not verified institutional student records. Do not describe it as real student data. Replace it with an authorized dataset only if your internship instructions permit it and you have permission to use it.

## Model evaluation
The app creates a held-out test split and reports:
- **R²:** goodness-of-fit score; can be negative on poor predictions.
- **MAE:** average absolute error in marks.
- **RMSE:** square root of average squared error; penalizes larger errors.
- **Cross-validation R²:** mean and standard deviation across shuffled folds.

Metrics are data-dependent. Do not claim a model is accurate without running it on the dataset and reporting the measured results.

## Limitations
- Predictions are estimates, not guaranteed examination outcomes.
- Synthetic training data may not represent real student populations.
- Correlation and feature importance do not prove causation.
- Small datasets can produce unstable evaluation metrics.
- This is an educational prototype, not a high-stakes student assessment system.

## Run tests
`pytest -q`

## Deployment
The app can be deployed to Streamlit Community Cloud or another Python-compatible hosting service. For Streamlit Community Cloud, push this folder to a GitHub repository and select `app.py` as the main file. Confirm your organization's internship rules before making a repository public.
