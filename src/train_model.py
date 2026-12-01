"""
Student Performance Prediction — Data Pipeline & Model Training
================================================================
End-to-end machine learning pipeline that:
1. Loads the student dataset (generating synthetic data if missing).
2. Cleans and preprocesses numeric & categorical features using scikit-learn
   Pipelines (missing-value imputation, feature scaling, one-hot encoding).
3. Splits data into stratified train (80%) and test (20%) sets.
4. Trains a Random Forest Classifier (Pass/Fail + confidence) and a paired
   Random Forest Regressor (estimated final grade 0-100).
5. Evaluates Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and CV score.
6. Generates a pastel-themed feature importance chart and plain-language summary.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for servers and scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure project root is importable when running `python src/train_model.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import save_dataset


# Feature groups used consistently across training and web inference
NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "prior_grade",
    "assignment_completion",
    "sleep_hours_per_night",
    "extracurricular_hours",
]

CATEGORICAL_FEATURES = [
    "tutoring_support",
    "study_environment",
    "internet_access",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-friendly labels for charts and plain-language explanations
FEATURE_LABELS = {
    "study_hours_per_week": "Weekly Study Hours",
    "attendance_rate": "Attendance Rate (%)",
    "prior_grade": "Prior Grade",
    "assignment_completion": "Assignment Completion (%)",
    "sleep_hours_per_night": "Nightly Sleep (hrs)",
    "extracurricular_hours": "Extracurricular Hours",
    "tutoring_support": "Tutoring Support",
    "study_environment": "Study Environment",
    "internet_access": "Internet Access",
}

FEATURE_EXPLANATIONS = {
    "prior_grade": "Strongest baseline indicator: students with solid prior foundations tend to maintain momentum.",
    "attendance_rate": "Regular class attendance directly supports comprehension and keeps students aligned with coursework.",
    "assignment_completion": "Consistent homework submission reinforces concepts and prevents missed grade weight.",
    "study_hours_per_week": "Focused weekly self-study boosts mastery, especially for challenging material.",
    "sleep_hours_per_night": "Adequate sleep (~7–8 hours) improves memory retention and exam focus.",
    "extracurricular_hours": "Moderate activities support balance, though excessive hours can cut into study time.",
    "tutoring_support": "Peer or private tutoring provides targeted feedback when students fall behind.",
    "study_environment": "A quiet, low-distraction space improves study efficiency.",
    "internet_access": "Reliable internet helps students access digital resources and submit work on time.",
}


def load_or_create_data(csv_path: Path) -> pd.DataFrame:
    """Load dataset from CSV, creating the synthetic dataset if not found."""
    if not csv_path.exists():
        print(f"Dataset not found at {csv_path}. Generating synthetic dataset...")
        save_dataset(csv_path)
    df = pd.read_csv(csv_path)
    # Normalize pandas string NA values to np.nan so sklearn imputers work uniformly
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)
    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessing ColumnTransformer:
    - Numeric columns: fill missing values with median, then standardize (mean=0, std=1).
    - Categorical columns: fill missing values with most frequent category, then one-hot encode.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def aggregate_feature_importances(
    classifier_pipeline: Pipeline,
) -> list[dict[str, float | str]]:
    """
    Map encoded feature importances back to the 9 original input features
    by summing the importances of one-hot encoded dummy columns.
    """
    preprocessor: ColumnTransformer = classifier_pipeline.named_steps["preprocessor"]
    model: RandomForestClassifier = classifier_pipeline.named_steps["classifier"]

    importances = model.feature_importances_
    n_num = len(NUMERIC_FEATURES)

    # Numeric importances correspond 1-to-1 with NUMERIC_FEATURES
    grouped: dict[str, float] = {
        feat: float(importances[idx]) for idx, feat in enumerate(NUMERIC_FEATURES)
    }

    # Sum one-hot encoded column importances back to each original categorical feature
    encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_offset = n_num
    for cat_feat, categories in zip(CATEGORICAL_FEATURES, encoder.categories_):
        n_cats = len(categories)
        grouped[cat_feat] = float(np.sum(importances[cat_offset : cat_offset + n_cats]))
        cat_offset += n_cats

    # Normalize to percentages (0-100) and sort descending
    total = sum(grouped.values()) or 1.0
    ranked = [
        {
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "importance": round((val / total) * 100.0, 2),
            "explanation": FEATURE_EXPLANATIONS[feat],
        }
        for feat, val in sorted(grouped.items(), key=lambda item: item[1], reverse=True)
    ]
    return ranked


def plot_feature_importance(
    ranked_features: list[dict[str, float | str]],
    output_path: Path,
) -> None:
    """Create a pastel-themed horizontal bar chart of feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Reverse so the most important feature sits at the top of the horizontal chart
    items = list(reversed(ranked_features))
    labels = [str(item["label"]) for item in items]
    values = [float(item["importance"]) for item in items]

    # Soft pastel palette cycling lavender, baby blue, mint, and blush pink
    pastel_palette = [
        "#E5D9F2",  # soft lavender
        "#CDE8F6",  # baby blue
        "#D4EFE2",  # mint
        "#F9D8E6",  # blush pink
        "#DCD1F0",  # lavender
        "#BFE2F5",  # baby blue
        "#C3EBD8",  # mint
        "#F6C9DC",  # blush pink
        "#C8BFE7",  # soft periwinkle-lavender for top bar
    ]
    colors = pastel_palette[-len(items) :]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=160)
    fig.patch.set_facecolor("#FFFDF7")  # Warm cream background
    ax.set_facecolor("#FFFDF7")

    bars = ax.barh(
        labels,
        values,
        color=colors,
        edgecolor="#5A5F66",
        linewidth=0.8,
        height=0.64,
    )

    # Annotate bar values clearly in dark gray
    max_val = max(values) if values else 10.0
    for bar, val in zip(bars, values):
        ax.text(
            val + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#2F3337",
        )

    ax.set_xlim(0, max_val * 1.18)
    ax.set_xlabel("Relative Importance (%)", fontsize=10, fontweight="bold", color="#2F3337", labelpad=8)
    ax.set_title(
        "Which Factors Most Affect Student Pass/Fail Prediction?",
        fontsize=12.5,
        fontweight="bold",
        color="#2F3337",
        pad=14,
    )

    ax.tick_params(axis="both", colors="#3A3F45", labelsize=9.5)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color="#C9C5BE")
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#B5B0A8")

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict:
    """Run the full training, evaluation, and artifact-saving workflow."""
    data_path = PROJECT_ROOT / "data" / "student_performance.csv"
    model_path = PROJECT_ROOT / "models" / "student_model.joblib"
    metrics_path = PROJECT_ROOT / "models" / "metrics.json"
    chart_path = PROJECT_ROOT / "static" / "images" / "feature_importance.png"

    df = load_or_create_data(data_path)

    X = df[ALL_FEATURES]
    y_class = df["pass_fail"].astype(int)
    y_grade = df["final_grade"].astype(float)

    # Stratified 80/20 split preserves the pass/fail ratio in both train and test sets
    X_train, X_test, y_train_cls, y_test_cls, y_train_grd, y_test_grd = train_test_split(
        X,
        y_class,
        y_grade,
        test_size=0.20,
        random_state=42,
        stratify=y_class,
    )

    # 1. Classification Pipeline (Pass/Fail + Confidence)
    # Random Forest handles non-linear patterns, resists overfitting, and works naturally
    # with both scaled numeric features and one-hot encoded categories.
    clf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=10,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    clf_pipeline.fit(X_train, y_train_cls)

    # 2. Regression Pipeline (Estimated Numeric Final Grade 0-100)
    reg_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=220,
                    max_depth=10,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    reg_pipeline.fit(X_train, y_train_grd)

    # 3. Evaluate on held-out test set
    y_pred_cls = clf_pipeline.predict(X_test)
    y_prob_cls = clf_pipeline.predict_proba(X_test)[:, 1]
    y_pred_grd = reg_pipeline.predict(X_test)

    accuracy = float(accuracy_score(y_test_cls, y_pred_cls))
    precision = float(precision_score(y_test_cls, y_pred_cls, zero_division=0))
    recall = float(recall_score(y_test_cls, y_pred_cls, zero_division=0))
    f1 = float(f1_score(y_test_cls, y_pred_cls, zero_division=0))
    roc_auc = float(roc_auc_score(y_test_cls, y_prob_cls))
    cm = confusion_matrix(y_test_cls, y_pred_cls).tolist()

    # 5-fold stratified cross-validation on training split to confirm stability
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf_pipeline, X_train, y_train_cls, cv=cv, scoring="accuracy")

    grade_mae = float(mean_absolute_error(y_test_grd, y_pred_grd))
    grade_r2 = float(r2_score(y_test_grd, y_pred_grd))

    # 4. Feature importances & chart
    ranked_features = aggregate_feature_importances(clf_pipeline)
    plot_feature_importance(ranked_features, chart_path)

    top3 = ranked_features[:3]
    plain_summary = (
        f"Across 1,200 student records, the top three drivers of passing are "
        f"{top3[0]['label']} ({top3[0]['importance']}%), "
        f"{top3[1]['label']} ({top3[1]['importance']}%), and "
        f"{top3[2]['label']} ({top3[2]['importance']}%). "
        f"In plain terms, students who maintain consistent prior grades, attend class regularly, "
        f"and turn in assignments on time have the highest likelihood of passing, while weekly "
        f"study hours, sleep quality, and study environment refine borderline outcomes."
    )

    metrics = {
        "algorithm": "Random Forest Classifier (+ paired Random Forest Regressor for score estimate)",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "pass_rate_percent": round(float(y_class.mean() * 100.0), 1),
        "missing_cells_imputed": int(df[ALL_FEATURES].isna().sum().sum()),
        "classification_metrics": {
            "accuracy": round(accuracy * 100.0, 2),
            "precision": round(precision * 100.0, 2),
            "recall": round(recall * 100.0, 2),
            "f1_score": round(f1 * 100.0, 2),
            "roc_auc": round(roc_auc * 100.0, 2),
            "cv_accuracy_mean": round(float(cv_scores.mean() * 100.0), 2),
            "cv_accuracy_std": round(float(cv_scores.std() * 100.0), 2),
            "confusion_matrix": {
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
            },
        },
        "regression_metrics": {
            "mae_points": round(grade_mae, 2),
            "r2_score": round(grade_r2, 3),
        },
        "feature_importances": ranked_features,
        "plain_language_summary": plain_summary,
    }

    # 5. Save model bundle and metrics JSON
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": clf_pipeline,
            "regressor": reg_pipeline,
            "features": ALL_FEATURES,
        },
        model_path,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    cls_m = results["classification_metrics"]
    reg_m = results["regression_metrics"]
    print("=== Student Performance Model Trained ===")
    print(f"Dataset: {results['dataset_rows']} rows (Pass rate: {results['pass_rate_percent']}%)")
    print(f"Missing values handled by pipeline: {results['missing_cells_imputed']}")
    print(f"Accuracy:  {cls_m['accuracy']}% (5-fold CV: {cls_m['cv_accuracy_mean']}% ± {cls_m['cv_accuracy_std']}%)")
    print(f"Precision: {cls_m['precision']}%")
    print(f"Recall:    {cls_m['recall']}%")
    print(f"F1 Score:  {cls_m['f1_score']}%")
    print(f"ROC-AUC:   {cls_m['roc_auc']}%")
    print(f"Grade Estimator MAE: {reg_m['mae_points']} pts | R^2: {reg_m['r2_score']}")
    print("\nTop Feature Importances:")
    for item in results["feature_importances"]:
        print(f"  - {item['label']}: {item['importance']}%")
