# Project Report Summary & Slide-Ready Outline

---

## 1. Ready-to-Paste Project Summary (For Report)

> **Project Summary — Student Performance Prediction System**
>
> Early identification of academically at-risk students enables timely mentoring and targeted support before final exams. This project implements an end-to-end machine learning pipeline and interactive web application that predicts whether a student will **Pass** or **Fail** a course (threshold: final score >= 60), reports a **confidence level**, and estimates an expected numeric grade.
>
> Because no external dataset was supplied, a reproducible synthetic dataset of **1,200 student records** was generated with nine academic, lifestyle, and support features—including prior grade, weekly study hours, class attendance, assignment completion, nightly sleep, extracurricular hours, tutoring support, study environment, and internet access—along with ~4% injected missing values (451 missing cells) to exercise real-world data cleaning.
>
> A scikit-learn `ColumnTransformer` + `Pipeline` preprocesses the data by imputing missing numeric fields with the median, standardizing numeric scales (`StandardScaler`), imputing missing categorical fields with the mode, and one-hot encoding categories (`OneHotEncoder`). Using an 80/20 stratified train/test split, a **Random Forest Classifier** (220 trees, balanced class weights) was trained and evaluated on the held-out 240-student test set, achieving **86.67% accuracy**, **92.26% precision**, **87.73% recall**, **89.94% F1 score**, and **93.15% ROC-AUC** (with 5-fold cross-validation accuracy of **83.54% ± 3.57%**). A paired Random Forest Regressor estimates final numeric grades with a mean absolute error of **4.28 points** ($R^2 = 0.697$).
>
> Feature importance analysis shows that **Prior Grade (25.4%)**, **Weekly Study Hours (24.5%)**, **Attendance Rate (14.6%)**, and **Assignment Completion (10.6%)** are the strongest predictors of passing, followed by nightly sleep (9.3%) and study environment (5.5%). The trained pipeline is served through a session-gated, pastel-themed Flask web interface (with a simple demo login page) where users enter student profiles, test preset scenarios (*Strong*, *Borderline*, *At-Risk*), view confidence levels and personalized study tips, and receive tailored motivational quotes with emojis based on the predicted outcome.

---

## 2. Slide-Ready Presentation Outline

### Slide 1: Title & Problem Statement
- **Title:** Student Performance Prediction System Using Random Forest
- **Goal:** Predict student Pass/Fail outcomes early from study habits, attendance, prior grades, and lifestyle/support factors.
- **Why it matters:** Helps educators and students spot risk early and focus on actionable habits (attendance, assignments, study hours).

### Slide 2: Dataset & Feature Schema
- **Dataset:** 1,200 synthetic student records (67.9% Pass, 32.1% Fail; pass cutoff = 60/100).
- **6 Numeric Features:** Prior Grade, Weekly Study Hours, Attendance Rate, Assignment Completion, Nightly Sleep, Extracurricular Hours.
- **3 Categorical Features:** Tutoring Support (`No Tutoring`, `Peer Tutoring`, `Private Tutoring`), Study Environment (`Quiet`, `Moderate`, `Noisy`), Internet Access (`Yes`, `No`).
- **Realism:** ~4% missing values per column (451 missing cells) handled automatically by the pipeline.

### Slide 3: Data Pipeline & Algorithm Choice
- **Preprocessing (`ColumnTransformer`):**
  - Numeric: Median Imputation $\rightarrow$ `StandardScaler`
  - Categorical: Most-Frequent Imputation $\rightarrow$ `OneHotEncoder`
  - Split: 80% Train (960) / 20% Test (240), stratified by Pass/Fail.
- **Why Random Forest?**
  - Captures non-linear academic effects (optimal sleep ~7.5 hrs, diminishing returns on study hours).
  - Ensemble of 220 trees prevents overfitting compared to a single decision tree.
  - Outputs calibrated probability confidence (`predict_proba`) and interpretable feature importances.

### Slide 4: Model Evaluation Results
- **Test-Set Classification Metrics (240 students):**
  - **Accuracy:** 86.67% (5-Fold CV: 83.54% ± 3.57%)
  - **Precision:** 92.26%
  - **Recall:** 87.73%
  - **F1 Score:** 89.94%
  - **ROC-AUC:** 93.15%
- **Grade Estimation Regressor:** MAE = 4.28 points ($R^2 = 0.697$).

### Slide 5: Feature Importance & Key Insights
- *(Include `static/images/feature_importance.png`)*
- **Top Drivers:** Prior Grade (25.4%), Weekly Study Hours (24.5%), Attendance Rate (14.6%), Assignment Completion (10.6%).
- **Plain-Language Takeaway:** Consistent attendance, on-time assignments, and steady weekly study hours strongly reinforce prior academic momentum, while adequate sleep and a quiet environment help borderline students succeed.

### Slide 6: Live Demo — Pastel Web Interface & Access Control
- **Tech Stack:** Flask + HTML/CSS/JS in a soft pastel theme (lavender, mint, baby blue, blush pink, cream).
- **Demo Login Gate:** Session-authenticated login page (`student` / `pastel2026` fixed local demo account) protecting dashboard and API routes.
- **Features:** Interactive sliders/inputs, quick presets (*Strong*, *Borderline*, *At-Risk*), Pass/Fail badge, confidence meter, estimated letter grade, personalized study tips, and outcome-tailored motivational quotes with emojis.
