"""Turn weekly records into ordered behavioural-state sequences.

The simulated data has no click-stream, so each *week* becomes one state,
derived from that week's logins, submission status and quiz grade. Any
``{student_id: [state, ...]}`` mapping can be fed to the rest of the TNA
package, so real Canvas event logs plug in later without code changes.
"""
import pandas as pd

from .. import config as C
from ..features.engineering import numeric_grade


def week_state(logins: int, submission: str, quiz_letter: str) -> str:
    """Priority rules (first match wins)."""
    if submission == "Never Submitted":
        return "Missed"
    if submission == "Late":
        return "Late"
    if numeric_grade(quiz_letter) <= C.TNA_STRUGGLE_QUIZ:
        return "Struggling"
    if logins >= C.TNA_LOGIN_HIGH:
        return "Engaged"
    if logins <= C.TNA_LOGIN_LOW:
        return "Quiet"
    return "Steady"


STATE_DESCRIPTIONS = {
    "Engaged": "Submitted, many logins",
    "Steady": "Submitted, moderate logins",
    "Quiet": "Submitted, very few logins",
    "Late": "Assignment submitted late",
    "Missed": "Assignment never submitted",
    "Struggling": "Submitted, but quiz grade D or below",
}


def student_sequence(row: pd.Series, upto_week: int = C.WEEKS_IN_TERM) -> list:
    n = min(upto_week, len(row["Weekly_Logins"]), len(row["Assignments"]), len(row["Quizzes"]))
    out = []
    for w in range(n):
        a = row["Assignments"][w]
        status = a.get("Submission_Status", "Submitted") if isinstance(a, dict) else a[0]
        out.append(week_state(row["Weekly_Logins"][w], status, row["Quizzes"][w]))
    return out


def build_sequences(df: pd.DataFrame, upto_week: int = C.WEEKS_IN_TERM) -> dict:
    return {r["Student_ID"]: student_sequence(r, upto_week) for _, r in df.iterrows()}
