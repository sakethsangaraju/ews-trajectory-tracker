"""Evidence facts read straight from the weekly records (not model inputs).
They make recommendations concrete ("3 consecutive late or missing
assignments") but never change the modeled effect."""
import pandas as pd


def _max_run(flags):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def student_signals(row: pd.Series, week: int) -> list[str]:
    out = []
    assigns = row["Assignments"][:week]
    problem = [a.get("Submission_Status") in ("Late", "Never Submitted") for a in assigns]
    never = sum(a.get("Submission_Status") == "Never Submitted" for a in assigns)
    run = _max_run(problem)
    if run >= 2:
        out.append(f"{run} consecutive late or missing assignments")
    if never:
        out.append(f"{never} assignment(s) never submitted")

    logins = row["Weekly_Logins"][:week]
    if len(logins) >= 4 and sum(logins[-4:]) / 4 <= 2:
        out.append("2 or fewer logins per week over the last 4 weeks")
    if len(logins) >= 8:
        first, last = sum(logins[:4]) / 4, sum(logins[-4:]) / 4
        if first > 0 and last <= 0.6 * first:
            out.append(f"Logins dropped {1 - last / first:.0%} between the first and last 4 weeks")

    att = row["Weekly_Attendance"][:week]
    zero = sum(a == 0 for a in att)
    if zero >= 2:
        out.append(f"No attendance in {zero} of {len(att)} weeks")

    quiz = row["Quizzes"][:week]
    low = sum(q in ("D", "E", "F") for q in quiz)
    if low >= 2:
        out.append(f"{low} quiz grades of D or below")
    return out
