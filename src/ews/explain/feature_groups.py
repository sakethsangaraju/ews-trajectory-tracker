"""Human-readable names and metadata for features."""
from ..config import CAT_FEATURES

FEATURE_LABELS = {
    "Avg_Attendance": "Average attendance",
    "Avg_Logins": "Average weekly logins",
    "Pct_OnTime_Assignments": "On-time assignments",
    "Avg_Quiz_Grade": "Average quiz grade",
    "Avg_Project_Grade": "Average project grade",
    "Trend_Attendance": "Attendance trend",
    "Trend_Logins": "Login trend",
    "Trend_Quiz": "Quiz-grade trend",
    "Trend_OnTime": "On-time submission trend",
    "Gender": "Gender",
    "Ethnicity": "Ethnicity",
    "Scholarship": "Scholarship status",
}

# Behavioural groupings used to summarise SHAP at a higher level.
FEATURE_FAMILY = {
    "Avg_Attendance": "Attendance", "Trend_Attendance": "Attendance",
    "Avg_Logins": "LMS engagement", "Trend_Logins": "LMS engagement",
    "Pct_OnTime_Assignments": "Submissions", "Trend_OnTime": "Submissions",
    "Avg_Quiz_Grade": "Performance", "Trend_Quiz": "Performance",
    "Avg_Project_Grade": "Performance",
    "Gender": "Demographics", "Ethnicity": "Demographics", "Scholarship": "Demographics",
}

DEMOGRAPHIC_FEATURES = list(CAT_FEATURES)


def is_actionable(feature: str) -> bool:
    """An advisor can only act on behaviours, never on demographics."""
    return feature not in DEMOGRAPHIC_FEATURES


def pretty(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def format_value(feature: str, value) -> str:
    if feature in CAT_FEATURES:
        return str(value)
    v = float(value)
    if feature == "Pct_OnTime_Assignments":
        return f"{v:.0%}"
    if feature in ("Avg_Quiz_Grade", "Avg_Project_Grade"):
        return f"{v:.2f} / 4"
    if feature == "Avg_Attendance":
        return f"{v:.2f} / 2"
    if feature.startswith("Trend_"):
        return f"{v:+.2f}"
    return f"{v:.2f}"
