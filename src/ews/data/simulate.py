"""Simulated CS101 dataset: faithful port of the generator in Crisis_&_Drift.

Uses a private ``random.Random(seed)`` which yields the same stream as the
original's globally seeded ``random``, so the output matches the notebook.
"""
import random
import pandas as pd

WEEKS = 16
PROJECTS = 4
GENDERS = ["Male", "Female", "Non-binary"]
ETHNICITIES = ["Asian", "Black", "Hispanic", "White", "Other"]


def _attendance(rng, label):
    if label == "Crisis":
        return [rng.choice([0, 1]) for _ in range(WEEKS)]
    if label == "Drift":
        return [rng.choice([1, 2]) for _ in range(WEEKS)]
    return [2 for _ in range(WEEKS)]


def _logins(rng, label):
    if label == "Crisis":
        return [rng.randint(0, 2) for _ in range(WEEKS)]
    if label == "Drift":
        return sorted([rng.randint(2, 6) for _ in range(WEEKS)], reverse=True)
    return [rng.randint(5, 10) for _ in range(WEEKS)]


def _assignments(rng, label):
    out = []
    for _ in range(WEEKS):
        if label == "Crisis":
            status = rng.choice(["Late", "Never Submitted"])
            grade = rng.choice(["D", "E", "F"])
        elif label == "Drift":
            status = rng.choice(["On Time", "Submitted", "Late"])
            grade = rng.choice(["A", "B", "C"])
        else:
            status = "On Time"
            grade = rng.choice(["A", "B"])
        out.append({"Submission_Status": status, "Grade": grade})
    return out


def _quizzes(rng, label):
    if label == "Crisis":
        return [rng.choice(["D", "E", "F"]) for _ in range(WEEKS)]
    if label == "Drift":
        return [rng.choice(["A", "B", "C"]) for _ in range(WEEKS)]
    return [rng.choice(["A", "B"]) for _ in range(WEEKS)]


def _projects(rng, label):
    if label == "Crisis":
        return [rng.choice(["D", "E", "F"]) for _ in range(PROJECTS)]
    return [rng.choice(["A", "B"]) for _ in range(PROJECTS)]


def generate_dataset(num_students: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    n_crisis = int(num_students * 0.15)
    n_drift = int(num_students * 0.25)
    labels = (["Crisis"] * n_crisis + ["Drift"] * n_drift
              + ["Normal"] * (num_students - n_crisis - n_drift))
    rng.shuffle(labels)

    students = []
    for i in range(num_students):
        label = labels[i]
        students.append({
            "Student_ID": f"S{i + 1:03d}",
            "Gender": rng.choice(GENDERS),
            "Ethnicity": rng.choice(ETHNICITIES),
            "Scholarship": rng.choice(["Yes", "No"]),
            "Weekly_Attendance": _attendance(rng, label),
            "Weekly_Logins": _logins(rng, label),
            "Assignments": _assignments(rng, label),
            "Quizzes": _quizzes(rng, label),
            "Programming_Projects": _projects(rng, label),
            "Label": label,
        })
    return pd.DataFrame(students)
