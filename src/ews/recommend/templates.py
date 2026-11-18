"""Intervention templates: one per *actionable* feature.

``problem`` describes the observed behaviour in plain language, ``action`` is
the suggested advisor step. ``{v}`` is the student's value and ``{t}`` the
on-track reference value (median of students who finished as Normal).
"""
from ..explain.feature_groups import format_value

TEMPLATES = {
    "Pct_OnTime_Assignments": dict(
        label="Late or missing assignments",
        problem="Only {v} of assignments were on time (on-track students: {t}).",
        action="Send deadline outreach and ask what is getting in the way; "
               "offer a short planning session or flexible check-in dates.",
    ),
    "Avg_Attendance": dict(
        label="Low attendance",
        problem="Attendance averages {v} (on-track students: {t}).",
        action="Reach out personally about missed sessions and share how to catch up; "
               "check for schedule or wellbeing barriers.",
    ),
    "Avg_Logins": dict(
        label="Low LMS engagement",
        problem="Average weekly logins are {v} (on-track students: {t}).",
        action="Send a nudge pointing to this week's key materials and offer "
               "a brief walkthrough of the course page.",
    ),
    "Avg_Quiz_Grade": dict(
        label="Weak quiz performance",
        problem="Average quiz grade is {v} (on-track students: {t}).",
        action="Suggest tutoring or peer study groups and review the topics the quizzes cover.",
    ),
    "Avg_Project_Grade": dict(
        label="Weak project performance",
        problem="Average project grade is {v} (on-track students: {t}).",
        action="Invite to programming office hours and offer a code review "
               "on the next project milestone.",
    ),
    "Trend_Logins": dict(
        label="Declining LMS activity",
        problem="Weekly logins fell over the term (change {v}; on-track students: {t}).",
        action="Check in early about workload or motivation before disengagement deepens; "
               "mid-semester time-management support can help.",
    ),
    "Trend_Attendance": dict(
        label="Declining attendance",
        problem="Attendance is trending down (change {v}; on-track students: {t}).",
        action="Follow up on the recent absences and offer catch-up resources.",
    ),
    "Trend_Quiz": dict(
        label="Declining quiz grades",
        problem="Quiz grades are trending down (change {v}; on-track students: {t}).",
        action="Offer a review session for recent quiz topics and a study-skills check-in.",
    ),
    "Trend_OnTime": dict(
        label="Slipping submission habits",
        problem="On-time submissions are trending down (change {v}; on-track students: {t}).",
        action="Discuss recent late work and agree on a simple weekly submission routine.",
    ),
}


def render_problem(feature: str, value, target) -> str:
    t = TEMPLATES[feature]
    return t["problem"].format(v=format_value(feature, value), t=format_value(feature, target))
