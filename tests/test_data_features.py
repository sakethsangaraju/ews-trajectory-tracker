import numpy as np
import pandas as pd

from ews import config as C
from ews.data.simulate import generate_dataset
from ews.features.engineering import build_feature_frame


def test_simulator_is_deterministic_and_shaped():
    a, b = generate_dataset(), generate_dataset()
    assert a.equals(b)
    assert len(a) == 200
    assert a["Label"].value_counts().to_dict() == {"Normal": 120, "Drift": 50, "Crisis": 30}
    assert all(len(x) == 16 for x in a["Weekly_Logins"])
    assert all(len(x) == 4 for x in a["Programming_Projects"])


def test_csv_roundtrip_matches(sim_df):
    assert sim_df.loc[0, "Weekly_Logins"] == generate_dataset().loc[0, "Weekly_Logins"]


def _student(**over):
    row = {
        "Student_ID": "T1", "Gender": "Male", "Ethnicity": "Asian", "Scholarship": "No",
        "Weekly_Attendance": [2, 2, 2, 2, 0, 0, 0, 0] + [0] * 8,
        "Weekly_Logins": [8, 8, 8, 8, 2, 2, 2, 2] + [2] * 8,
        "Assignments": [{"Submission_Status": "On Time", "Grade": "A"}] * 4
                       + [{"Submission_Status": "Late", "Grade": "C"}] * 12,
        "Quizzes": ["A"] * 4 + ["C"] * 12,
        "Programming_Projects": ["B", "B", "A", "A"],
        "Label": "Drift",
    }
    row.update(over)
    return pd.DataFrame([row])


def test_feature_values_week8():
    X = build_feature_frame(_student(), 8).iloc[0]
    assert X["Avg_Attendance"] == 1.0
    assert X["Avg_Logins"] == 5.0
    assert X["Pct_OnTime_Assignments"] == 0.5
    assert np.isclose(X["Avg_Quiz_Grade"], (4 * 4 + 4 * 2) / 8)
    assert np.isclose(X["Avg_Project_Grade"], 3.5)
    assert X["Trend_Attendance"] == -2.0
    assert X["Trend_Logins"] == -6.0
    assert np.isclose(X["Trend_Quiz"], 2 - 4)
    assert X["Trend_OnTime"] == -1.0


def test_trends_are_zero_before_week_8_like_the_original():
    X = build_feature_frame(_student(), 6).iloc[0]
    assert X[["Trend_Attendance", "Trend_Logins", "Trend_Quiz", "Trend_OnTime"]].eq(0).all()


def test_frame_has_model_columns_and_id_index(X8):
    assert list(X8.columns) == C.FEATURE_COLUMNS
    assert X8.index[0] == "S001" and X8.shape == (200, 12)
