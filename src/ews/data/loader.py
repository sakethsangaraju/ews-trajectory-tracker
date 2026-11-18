"""Loading + schema normalisation. This is the adapter layer: swap it out
when real Canvas data arrives and nothing downstream has to change."""
import ast
from pathlib import Path
import pandas as pd

from ..config import LIST_COLUMNS, SIM_CSV
from .simulate import generate_dataset


def parse_list(x):
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    s = str(x)
    try:
        return ast.literal_eval(s)
    except Exception:
        try:
            return [ast.literal_eval(i) for i in s.split(",")]
        except Exception:
            return []


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {}
    for col in df.columns:
        c = col.strip().lower()
        if c in ("student_id", "id"):
            colmap[col] = "Student_ID"
        elif c.startswith("weekly_attendance"):
            colmap[col] = "Weekly_Attendance"
        elif c.startswith("weekly_logins") or "login" in c:
            colmap[col] = "Weekly_Logins"
        elif c.startswith("assignments"):
            colmap[col] = "Assignments"
        elif c.startswith("quizzes") or c.startswith("weekly_quiz"):
            colmap[col] = "Quizzes"
        elif c.startswith("programming_projects") or "projects" in c:
            colmap[col] = "Programming_Projects"
        elif c == "gender":
            colmap[col] = "Gender"
        elif c == "ethnicity":
            colmap[col] = "Ethnicity"
        elif c == "scholarship":
            colmap[col] = "Scholarship"
        elif c == "label":
            colmap[col] = "Label"
    return df.rename(columns=colmap)


def load_students(path) -> pd.DataFrame:
    """Read a CSV into the canonical student frame (list columns parsed)."""
    df = pd.read_csv(path)
    # keep any earlier model output around under a different name
    renames = {c: f"Prev_{c}" for c in df.columns
               if c.startswith(("Predicted_Label", "Prob_", "ML_"))}
    df = df.rename(columns=renames)
    df = standardise_columns(df)
    for col in LIST_COLUMNS:
        df[col] = df[col].apply(parse_list)
    for col in ("Gender", "Ethnicity", "Scholarship"):
        if col not in df.columns:
            df[col] = "Unknown"
    if "Label" not in df.columns:
        df["Label"] = "Unknown"
    df["Label"] = df["Label"].fillna("Unknown").astype(str)
    return df.reset_index(drop=True)


def ensure_sim_dataset(path: Path = SIM_CSV) -> Path:
    """Generate the simulated CSV if it is not there yet. An existing file
    (for example the original from the previous student) is never overwritten."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(path, index=False)
    return path
