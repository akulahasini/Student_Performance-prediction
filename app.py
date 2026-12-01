"""
Student Performance Prediction Web Application (Flask)
======================================================
Provides a demo-ready login gate and a clean, pastel-themed web interface for:
1. Signing in via a fixed demo account (session-based authentication).
2. Entering student academic & lifestyle details to predict Pass/Fail outcome,
   confidence level, estimated final grade, and a tailored motivational quote.
3. Viewing model evaluation metrics (Accuracy, Precision, Recall, F1 Score),
   the feature importance chart, and plain-language explanations.
"""

from __future__ import annotations

from functools import wraps
import json
import os
from pathlib import Path
import random
from typing import Any

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
import joblib
import numpy as np
import pandas as pd

from src.train_model import ALL_FEATURES, train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

app = Flask(__name__)
# Assumption: demo-friendly default secret key; override via FLASK_SECRET_KEY in production.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "pastel-student-ml-demo-secret-key")

# Assumption: fixed local demo credentials keep setup zero-dependency for a 1-hour deliverable.
DEMO_ACCOUNTS = {
    "student": "pastel2026",
    "presenter": "mlproject",
}

MOTIVATIONAL_QUOTES = {
    "celebratory": [
        "Outstanding momentum! Your consistent habits are paying off in a big way — keep shining and aiming high! 🎓🌟✨",
        "You're on track for a strong finish! Stay curious, stay balanced, and celebrate how far your effort has brought you! 🏆📚💫",
        "Brilliant work! Steady attendance and focused study time are turning into real academic success! 🎉🌈🚀",
    ],
    "encouraging": [
        "You're in the passing zone — a few extra focused study hours and timely assignments will lock in your success! 💪📖✨",
        "Steady progress wins the race! Keep building on your strengths and stay consistent through finals! 🌱📘🌟",
        "Solid foundation! A little extra review each week will turn a close pass into a confident win! 🎯📚💛",
    ],
    "supportive": [
        "Every setback is just a starting point for a comeback — small daily wins in attendance and study time can turn everything around! 🌱💡🚀",
        "One prediction never defines your potential! With steady support and a calm routine, your next chapter can shine! 💛📖🌟",
        "Progress starts with one small step today — show up, ask for help early, and watch your confidence grow! 🌈💪✨",
    ],
}


def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the trained model bundle and metrics, training first if missing."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        metrics = train_and_evaluate()
    else:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    bundle = joblib.load(MODEL_PATH)
    return bundle, metrics


MODEL_BUNDLE, MODEL_METRICS = load_artifacts()


def login_required(view_func):
    """Gate routes behind Flask session authentication."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required. Please log in."}), 401
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped


def grade_to_letter(score: float) -> str:
    """Convert a 0-100 numeric score to a standard letter grade."""
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def select_motivational_quote(
    outcome: str,
    confidence: float,
    estimated_grade: float,
) -> dict[str, str]:
    """Pick a tailored motivational quote with trailing emojis based on the prediction."""
    if outcome == "Pass" and (confidence >= 80.0 or estimated_grade >= 75.0):
        tone = "celebratory"
    elif outcome == "Pass":
        tone = "encouraging"
    else:
        tone = "supportive"

    quote = random.choice(MOTIVATIONAL_QUOTES[tone])
    return {"quote": quote, "tone": tone}


def build_student_insights(student: dict[str, Any], outcome: str) -> list[str]:
    """Generate clear, plain-language observations tailored to the entered values."""
    tips: list[str] = []

    prior = student["prior_grade"]
    attendance = student["attendance_rate"]
    assignments = student["assignment_completion"]
    study_hours = student["study_hours_per_week"]
    sleep = student["sleep_hours_per_night"]
    extra = student["extracurricular_hours"]
    env = student["study_environment"]

    if prior is not None and prior < 60:
        tips.append("Prior grade is below 60 — early review of foundational topics and tutoring support can make a big difference.")
    elif prior is not None and prior >= 80:
        tips.append("Strong prior grade gives a healthy academic cushion going into final assessments.")

    if attendance is not None and attendance < 75:
        tips.append("Attendance is below 75%; attending more classes is one of the fastest ways to raise pass likelihood.")
    elif attendance is not None and attendance >= 90:
        tips.append("Excellent class attendance strongly reinforces course understanding.")

    if assignments is not None and assignments < 70:
        tips.append("Assignment completion is under 70% — turning in remaining coursework helps both mastery and base points.")

    if study_hours is not None and study_hours < 7:
        tips.append("Increasing weekly self-study toward 10–14 hours can noticeably lift borderline scores.")

    if sleep is not None and sleep < 6.0:
        tips.append("Averaging under 6 hours of sleep may hurt focus and recall; aiming for 7–8 hours helps retention.")

    if extra is not None and extra > 11.0:
        tips.append("High extracurricular hours (>11 hrs/wk) may compete with study time during peak exam weeks.")

    if env == "Noisy":
        tips.append("A noisy study environment can reduce concentration; shifting to a library or quiet space may help.")

    if not tips:
        if outcome == "Pass":
            tips.append("Well-balanced study habits, steady attendance, and strong coursework point toward a solid pass.")
        else:
            tips.append("Small improvements across attendance, assignment completion, and weekly study hours can flip this outcome.")

    return tips[:4]


def parse_float(value: Any, min_val: float, max_val: float, name: str) -> float | None:
    """Parse an optional numeric input; empty strings become None for pipeline imputation."""
    if value is None or str(value).strip() == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number.") from exc
    if num < min_val or num > max_val:
        raise ValueError(f"{name} must be between {min_val} and {max_val}.")
    return num


@app.route("/login", methods=["GET", "POST"])
def login():
    """Render and process the pastel demo login gate."""
    if "user" in session:
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if DEMO_ACCOUNTS.get(username) == password:
            session["user"] = username
            return redirect(url_for("index"))
        error = "Invalid username or password. Use the demo credentials shown below."

    status_msg = "You have been signed out." if request.args.get("logged_out") else None
    return render_template("login.html", error=error, status_msg=status_msg)


@app.route("/logout", methods=["GET", "POST"])
def logout():
    """Clear user session and return to the login page."""
    session.pop("user", None)
    return redirect(url_for("login", logged_out=1))


@app.route("/")
@login_required
def index():
    """Render the main single-page pastel dashboard and predictor."""
    return render_template("index.html", metrics=MODEL_METRICS, username=session["user"])


@app.route("/api/metrics", methods=["GET"])
@login_required
def get_metrics():
    """Return model evaluation metrics and feature importances as JSON."""
    return jsonify(MODEL_METRICS)


@app.route("/api/predict", methods=["POST"])
@login_required
def predict():
    """Predict Pass/Fail outcome, confidence level, estimated grade, and motivational quote."""
    payload = request.get_json(silent=True) or {}

    try:
        student_row = {
            "study_hours_per_week": parse_float(payload.get("study_hours_per_week"), 0, 60, "Weekly study hours"),
            "attendance_rate": parse_float(payload.get("attendance_rate"), 0, 100, "Attendance rate"),
            "prior_grade": parse_float(payload.get("prior_grade"), 0, 100, "Prior grade"),
            "assignment_completion": parse_float(payload.get("assignment_completion"), 0, 100, "Assignment completion"),
            "sleep_hours_per_night": parse_float(payload.get("sleep_hours_per_night"), 2, 14, "Sleep hours"),
            "extracurricular_hours": parse_float(payload.get("extracurricular_hours"), 0, 40, "Extracurricular hours"),
            "tutoring_support": payload.get("tutoring_support") or np.nan,
            "study_environment": payload.get("study_environment") or np.nan,
            "internet_access": payload.get("internet_access") or np.nan,
        }
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    # Replace None with np.nan so ColumnTransformer imputers handle omitted fields cleanly
    clean_row = {k: (np.nan if v is None else v) for k, v in student_row.items()}
    input_df = pd.DataFrame([clean_row], columns=ALL_FEATURES)

    clf = MODEL_BUNDLE["classifier"]
    reg = MODEL_BUNDLE["regressor"]

    proba = clf.predict_proba(input_df)[0]
    prob_fail = float(proba[0])
    prob_pass = float(proba[1])

    predicted_class = 1 if prob_pass >= 0.5 else 0
    outcome = "Pass" if predicted_class == 1 else "Fail"
    confidence = round(max(prob_pass, prob_fail) * 100.0, 1)

    if confidence >= 80.0:
        confidence_band = "High Confidence"
    elif confidence >= 65.0:
        confidence_band = "Moderate Confidence"
    else:
        confidence_band = "Borderline Confidence"

    raw_grade = float(reg.predict(input_df)[0])
    estimated_grade = round(min(max(raw_grade, 0.0), 100.0), 1)

    insights = build_student_insights(student_row, outcome)
    quote_info = select_motivational_quote(outcome, confidence, estimated_grade)

    return jsonify(
        {
            "outcome": outcome,
            "confidence": confidence,
            "confidence_band": confidence_band,
            "pass_probability": round(prob_pass * 100.0, 1),
            "fail_probability": round(prob_fail * 100.0, 1),
            "estimated_grade": estimated_grade,
            "letter_grade": grade_to_letter(estimated_grade),
            "insights": insights,
            "motivational_quote": quote_info["quote"],
            "quote_tone": quote_info["tone"],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
