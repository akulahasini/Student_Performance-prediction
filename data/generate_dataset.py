"""
Synthetic Student Performance Dataset Generator
=============================================
Generates a realistic, reproducible dataset of student academic habits,
background support factors, and final performance outcomes.

Why synthetic data?
When no external dataset is provided, generating a domain-grounded synthetic
dataset allows the full ML pipeline (cleaning, encoding, training, evaluation,
and web inference) to run end-to-end while still reflecting realistic academic
patterns and ~4% missing values for preprocessing demonstration.
"""

from pathlib import Path
import numpy as np
import pandas as pd


# Documented schema for easy reference in reports and presentations
DATASET_SCHEMA = {
    "study_hours_per_week": "Numeric (1.0 - 35.0): Weekly self-study hours outside class.",
    "attendance_rate": "Numeric (40.0 - 100.0): Percentage of classes attended.",
    "prior_grade": "Numeric (35.0 - 100.0): Previous term GPA-equivalent score (0-100 scale).",
    "assignment_completion": "Numeric (25.0 - 100.0): Percentage of assignments submitted on time.",
    "sleep_hours_per_night": "Numeric (4.0 - 9.5): Average nightly sleep duration in hours.",
    "extracurricular_hours": "Numeric (0.0 - 15.0): Weekly hours spent on clubs, sports, or activities.",
    "tutoring_support": "Categorical ('No Tutoring', 'Peer Tutoring', 'Private Tutoring'): Level of extra academic help.",
    "study_environment": "Categorical ('Quiet', 'Moderate', 'Noisy'): Typical home study setting.",
    "internet_access": "Categorical ('Yes', 'No'): Reliable home internet access for coursework.",
    "final_grade": "Target Numeric (0.0 - 100.0): Computed final course score.",
    "pass_fail": "Target Binary (1 = Pass if final_grade >= 60, 0 = Fail otherwise).",
}


def generate_student_dataset(
    n_samples: int = 1200,
    random_state: int = 42,
    missing_rate: float = 0.04,
) -> pd.DataFrame:
    """
    Create a synthetic DataFrame of student records with realistic correlations
    and controlled missing values.
    """
    rng = np.random.default_rng(random_state)

    # 1. Generate realistic independent and mildly correlated student features
    prior_grade = np.clip(rng.normal(loc=71.0, scale=13.5, size=n_samples), 35.0, 99.0)

    # Students with higher prior grades tend to study and attend slightly more, with plenty of variance
    study_hours = np.clip(
        rng.normal(loc=11.0, scale=5.5, size=n_samples) + 0.12 * (prior_grade - 70.0),
        1.0,
        35.0,
    )
    attendance_rate = np.clip(
        rng.normal(loc=80.0, scale=12.0, size=n_samples) + 0.18 * (prior_grade - 70.0),
        40.0,
        100.0,
    )
    assignment_completion = np.clip(
        rng.normal(loc=77.0, scale=14.0, size=n_samples) + 0.25 * (attendance_rate - 80.0),
        25.0,
        100.0,
    )
    sleep_hours = np.clip(rng.normal(loc=6.9, scale=1.1, size=n_samples), 4.0, 9.5)
    extracurricular_hours = np.clip(rng.gamma(shape=2.2, scale=2.2, size=n_samples), 0.0, 15.0)

    tutoring_support = rng.choice(
        ["No Tutoring", "Peer Tutoring", "Private Tutoring"],
        size=n_samples,
        p=[0.55, 0.28, 0.17],
    )
    study_environment = rng.choice(
        ["Quiet", "Moderate", "Noisy"],
        size=n_samples,
        p=[0.42, 0.40, 0.18],
    )
    internet_access = rng.choice(
        ["Yes", "No"],
        size=n_samples,
        p=[0.86, 0.14],
    )

    # 2. Compute final grade using a realistic non-linear academic relationship
    # Sleep helps up to ~7.5-8 hrs, then levels off; moderate extracurriculars are neutral/positive,
    # while excessive extracurriculars (>10 hrs/week) slightly trade off against study time.
    sleep_effect = -1.4 * np.square(sleep_hours - 7.6) + 3.0
    extra_effect = np.where(
        extracurricular_hours <= 8.0,
        0.25 * extracurricular_hours,
        2.0 - 0.65 * (extracurricular_hours - 8.0),
    )

    tutoring_bonus = np.select(
        [tutoring_support == "Private Tutoring", tutoring_support == "Peer Tutoring"],
        [4.5, 2.2],
        default=0.0,
    )
    env_effect = np.select(
        [study_environment == "Quiet", study_environment == "Noisy"],
        [3.0, -3.5],
        default=0.0,
    )
    internet_bonus = np.where(internet_access == "Yes", 2.5, -2.0)

    # Diminishing returns on very high study hours
    study_effect = 7.5 * np.log1p(study_hours)

    noise = rng.normal(loc=0.0, scale=4.2, size=n_samples)

    raw_grade = (
        0.34 * prior_grade
        + 0.24 * attendance_rate
        + 0.20 * assignment_completion
        + study_effect
        + sleep_effect
        + extra_effect
        + tutoring_bonus
        + env_effect
        + internet_bonus
        - 16.5
        + noise
    )
    final_grade = np.round(np.clip(raw_grade, 15.0, 100.0), 1)
    pass_fail = (final_grade >= 60.0).astype(int)

    df = pd.DataFrame(
        {
            "study_hours_per_week": np.round(study_hours, 1),
            "attendance_rate": np.round(attendance_rate, 1),
            "prior_grade": np.round(prior_grade, 1),
            "assignment_completion": np.round(assignment_completion, 1),
            "sleep_hours_per_night": np.round(sleep_hours, 1),
            "extracurricular_hours": np.round(extracurricular_hours, 1),
            "tutoring_support": tutoring_support,
            "study_environment": study_environment,
            "internet_access": internet_access,
            "final_grade": final_grade,
            "pass_fail": pass_fail,
        }
    )

    # 3. Inject realistic missing values into feature columns (never into target columns)
    feature_cols = [
        "study_hours_per_week",
        "attendance_rate",
        "prior_grade",
        "assignment_completion",
        "sleep_hours_per_night",
        "extracurricular_hours",
        "tutoring_support",
        "study_environment",
        "internet_access",
    ]
    for col in feature_cols:
        mask = rng.random(n_samples) < missing_rate
        df.loc[mask, col] = np.nan

    return df


def save_dataset(output_path: Path | None = None) -> Path:
    """Generate and save the synthetic dataset to CSV."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "student_performance.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_student_dataset()
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    saved_path = save_dataset()
    df_preview = pd.read_csv(saved_path)
    pass_rate = df_preview["pass_fail"].mean() * 100
    print(f"Saved {len(df_preview)} student records to {saved_path}")
    print(f"Pass rate (>= 60): {pass_rate:.1f}%")
    print(f"Missing values per column:\n{df_preview.isna().sum().to_string()}")
