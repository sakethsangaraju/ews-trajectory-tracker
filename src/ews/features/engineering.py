"""Feature engineering: verbatim port of ``engineer_weekly_features`` from
Final_Code_EWS. Behaviour (including quirks) is intentionally unchanged:

* trend() returns 0.0 when fewer than 8 weeks are available;
* Avg_Project_Grade always uses all projects regardless of the cutoff.
"""
import numpy as np
import pandas as pd

from ..config import CAT_FEATURES, FEATURE_COLUMNS, GRADE_MAP
from ..data.loader import parse_list


def numeric_grade(letter):
    return GRADE_MAP.get(str(letter), 0)


def list_numeric_grades(letters):
    return [numeric_grade(g) for g in letters]


def extract_assignment_metrics(assign_list):
    on_time, grades = [], []
    for a in assign_list:
        if isinstance(a, dict):
            on_time.append(1 if a.get("Submission_Status") == "On Time" else 0)
            grades.append(numeric_grade(a.get("Grade", "F")))
        else:
            try:
                status, grade = a
                on_time.append(1 if status == "On Time" else 0)
                grades.append(numeric_grade(grade))
            except Exception:
                pass
    return on_time, grades


def engineer_weekly_features(df: pd.DataFrame, week_cutoff: int = 8) -> pd.DataFrame:
    att = df["Weekly_Attendance"].apply(parse_list)
    logins = df["Weekly_Logins"].apply(parse_list)
    assigns = df["Assignments"].apply(parse_list)
    quizzes = df["Quizzes"].apply(parse_list)
    projs = df["Programming_Projects"].apply(parse_list)

    quizzes_num = quizzes.apply(list_numeric_grades)
    projs_num = projs.apply(list_numeric_grades)
    on_time_list, _ = zip(*assigns.apply(extract_assignment_metrics))

    feats = pd.DataFrame({
        "Avg_Attendance": att.apply(lambda x: np.mean(x[:week_cutoff]) if len(x) > 0 else 0),
        "Avg_Logins": logins.apply(lambda x: np.mean(x[:week_cutoff]) if len(x) > 0 else 0),
        "Pct_OnTime_Assignments": pd.Series(on_time_list, index=df.index).apply(
            lambda x: np.mean(x[:week_cutoff]) if len(x) > 0 else 0),
        "Avg_Quiz_Grade": quizzes_num.apply(lambda x: np.mean(x[:week_cutoff]) if len(x) > 0 else 0),
        "Avg_Project_Grade": projs_num.apply(lambda x: np.mean(x) if len(x) > 0 else 0),
    })

    def trend(vals):
        vals = vals[:week_cutoff]
        if len(vals) < 8:
            return 0.0
        return np.mean(vals[-4:]) - np.mean(vals[:4])

    feats["Trend_Attendance"] = att.apply(trend)
    feats["Trend_Logins"] = logins.apply(trend)
    feats["Trend_Quiz"] = quizzes_num.apply(trend)
    feats["Trend_OnTime"] = pd.Series(on_time_list, index=df.index).apply(trend)
    return feats


def build_feature_frame(df: pd.DataFrame, week_cutoff: int = 8) -> pd.DataFrame:
    """Model-ready frame (numeric features + demographics), indexed by Student_ID."""
    d = df.reset_index(drop=True)
    X = engineer_weekly_features(d, week_cutoff=week_cutoff)
    for c in CAT_FEATURES:
        X[c] = d[c].astype(str) if c in d.columns else "Unknown"
    X = X[FEATURE_COLUMNS]
    X.index = d["Student_ID"].values
    X.index.name = "Student_ID"
    return X
