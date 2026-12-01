# Student Performance Prediction System

An end-to-end AI/ML web application that predicts whether a student will **Pass** or **Fail** (along with a **confidence level** and **estimated final grade**) from academic habits and support factors. Built with Python, scikit-learn, Matplotlib, and Flask in a soft pastel UI.

---

## 1. Quick Start & Setup Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.14.7)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Generate Data & Train the Model
```bash
python data/generate_dataset.py
python src/train_model.py
```
This creates `data/student_performance.csv` (1,200 records), trains the Random Forest pipelines into `models/student_model.joblib`, saves evaluation metrics in `models/metrics.json`, and generates the pastel feature importance chart at `static/images/feature_importance.png`.

### Launch the Web Application
```bash
python app.py
```
Then open **http://127.0.0.1:5000** in your browser. You will be greeted by the pastel login page:
- **Demo Username:** `student`
- **Demo Password:** `pastel2026`
*(Or click **Fill Demo** on the login page for one-click sign-in.)*

*(Note: Even if you run `python app.py` directly without running `train_model.py` first, `app.py` automatically runs the training pipeline if model artifacts are missing.)*

---

## 2. Project Structure

```text
student_app/
├── app.py                              # Flask backend & prediction API (/api/predict, /api/metrics)
├── requirements.txt                    # Python dependencies
├── README.md                           # Setup, schema, and architecture documentation
├── REPORT_SUMMARY.md                   # Ready-to-paste report summary & slide outline
├── data/
│   ├── generate_dataset.py             # Reproducible synthetic dataset generator
│   └── student_performance.csv         # 1,200 generated student records (~4% missing values)
├── src/
│   └── train_model.py                  # Preprocessing pipeline, Random Forest training & evaluation
├── models/
│   ├── student_model.joblib            # Saved classifier + regressor pipelines
│   └── metrics.json                    # Accuracy, precision, recall, F1, CV & feature importances
├── static/
│   ├── css/style.css                   # Pastel theme (lavender, mint, baby blue, blush pink, cream)
│   ├── js/app.js                       # Interactive sliders, sample presets, live prediction UI
│   └── images/feature_importance.png   # Generated pastel feature importance bar chart
└── templates/
    ├── index.html                      # Single-page prediction & analytics web interface
    └── login.html                      # Pastel demo login gate before accessing the dashboard
```

---

## 3. Documented Dataset Schema

Because no external dataset was provided, `data/generate_dataset.py` creates **1,200 synthetic student records** (`random_state=42`) with realistic academic correlations and ~4% missing values per feature column (451 total missing cells) so the preprocessing pipeline genuinely demonstrates imputation.

| Column | Type / Range | Description |
|---|---|---|
| `study_hours_per_week` | Numeric (`1.0 – 35.0`) | Weekly self-study hours outside class |
| `attendance_rate` | Numeric (`40.0 – 100.0`) | Percentage of classes attended |
| `prior_grade` | Numeric (`35.0 – 99.0`) | Previous term score on a 0–100 scale |
| `assignment_completion` | Numeric (`25.0 – 100.0`) | Percentage of assignments submitted on time |
| `sleep_hours_per_night` | Numeric (`4.0 – 9.5`) | Average nightly sleep duration in hours |
| `extracurricular_hours` | Numeric (`0.0 – 15.0`) | Weekly hours spent on clubs, sports, or activities |
| `tutoring_support` | Categorical (`No Tutoring`, `Peer Tutoring`, `Private Tutoring`) | Level of extra academic assistance |
| `study_environment` | Categorical (`Quiet`, `Moderate`, `Noisy`) | Typical home study setting |
| `internet_access` | Categorical (`Yes`, `No`) | Reliable home internet access for coursework |
| `final_grade` | Target Numeric (`15.0 – 100.0`) | Final course score (used by grade estimator) |
| `pass_fail` | Target Binary (`1` = Pass, `0` = Fail) | `1` if `final_grade >= 60.0`, else `0` (67.9% pass rate) |

---

## 4. Assumptions Made (Easy to Adjust)

1. **Passing Threshold (`60.0`):** `pass_fail` is defined as `final_grade >= 60.0`. You can change this threshold in `data/generate_dataset.py`.
2. **Primary Target & Score Estimator:** The core model is a **Random Forest Classifier** predicting Pass/Fail with probability confidence (`predict_proba`), paired with a **Random Forest Regressor** for an approximate 0–100 score.
3. **Imputation & Encoding:** Missing numeric values use the **median** (robust to outliers) + `StandardScaler`, while missing categorical values use the **most frequent** category + `OneHotEncoder(handle_unknown="ignore")`.
4. **Class Balance:** `class_weight="balanced"` is enabled on the classifier so minority-class (Fail) predictions receive fair weight.
5. **Authentication (Demo-Ready Login Gate):** Access to `/` and `/api/*` is gated using Flask session cookies (`login_required`) backed by fixed local demo credentials (`student` / `pastel2026`, `presenter` / `mlproject`) in `app.py` and a default demo `secret_key`. This keeps the project self-contained without requiring a database; for production, replace `DEMO_ACCOUNTS` with hashed database user records and set `FLASK_SECRET_KEY`.
6. **Motivational Quotes:** Predictions return a tailored motivational message (`celebratory`, `encouraging`, or `supportive`) ending with emojis based on the predicted Pass/Fail outcome and confidence/score band.

---

## 5. Model Choice & Evaluation Results

### Why Random Forest?
- **Captures non-linear relationships:** Academic habits interact non-linearly (e.g., sleep helps up to ~7.5–8 hours; study hours show diminishing returns).
- **Handles mixed data cleanly:** Works seamlessly with scaled numeric variables and one-hot encoded categorical variables inside a single scikit-learn `Pipeline`.
- **Resistant to overfitting:** Averaging 220 decision trees (`max_depth=10`, `min_samples_leaf=3`) reduces variance compared to a single tree.
- **Built-in interpretability & confidence:** Provides feature importances and `predict_proba` confidence estimates directly.

### Measured Test-Set Performance (80/20 Stratified Split, 240 Test Students)
- **Accuracy:** `86.67%` (5-fold CV on training split: `83.54% ± 3.57%`)
- **Precision:** `92.26%`
- **Recall:** `87.73%`
- **F1 Score:** `89.94%`
- **ROC-AUC:** `93.15%`
- **Estimated Final Grade (Regressor):** MAE = `4.28 points`, $R^2 = 0.697$
