"""The prediction model. Identical recipe to Final_Code_EWS:

week-8 features -> OneHot(Gender, Ethnicity, Scholarship) + passthrough ->
RandomForest(300, seed 42) -> CalibratedClassifierCV(cv=3, sigmoid).
80/20 stratified split for validation, then refit on all labeled data.
"""
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from .. import config as C
from ..features.engineering import build_feature_frame


@dataclass
class ModelBundle:
    model: CalibratedClassifierCV
    classes: list
    feature_columns: list
    train_week: int
    metrics: dict = field(default_factory=dict)
    # Reference data used by explainers / recommenders
    background: pd.DataFrame = None            # training feature rows
    normal_reference: dict = None              # median feature values of Normal students

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.feature_columns])

    def risk(self, X: pd.DataFrame) -> np.ndarray:
        """Risk = 1 - P(Normal), from the calibrated probabilities."""
        return 1.0 - self.predict_proba(X)[:, self.classes.index("Normal")]

    def predict_labels(self, X: pd.DataFrame):
        p = self.predict_proba(X)
        return [self.classes[i] for i in np.argmax(p, axis=1)]


def _make_model():
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), C.CAT_FEATURES)],
        remainder="passthrough",
    )
    base_rf = RandomForestClassifier(n_estimators=C.N_ESTIMATORS, random_state=C.RANDOM_STATE)
    pipe = Pipeline([("pre", pre), ("clf", base_rf)])
    return CalibratedClassifierCV(pipe, cv=C.CALIBRATION_CV, method=C.CALIBRATION_METHOD)


def train_model(train_df: pd.DataFrame, week_cutoff: int = C.TRAIN_WEEK) -> ModelBundle:
    X_full = build_feature_frame(train_df, week_cutoff=week_cutoff)
    le = LabelEncoder()
    y = le.fit_transform(train_df["Label"].astype(str))
    classes = list(le.classes_)

    # validation (as in the notebook)
    Xt, Xv, yt, yv = train_test_split(X_full, y, test_size=C.TEST_SIZE,
                                      random_state=C.RANDOM_STATE, stratify=y)
    val_model = _make_model()
    val_model.fit(Xt, yt)
    yp = val_model.predict(Xv)
    prec, rec, f1, _ = precision_recall_fscore_support(yv, yp, average="macro", zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(yv, yp)),
        "precision_macro": float(prec), "recall_macro": float(rec), "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(yv, yp).tolist(),
        "n_train": int(len(yt)), "n_val": int(len(yv)),
        "classes": classes,
    }

    # refit on all labeled data (the deployed model)
    model = _make_model()
    model.fit(X_full, y)

    normal = X_full[np.array(classes)[y] == "Normal"]
    return ModelBundle(
        model=model, classes=classes, feature_columns=list(X_full.columns),
        train_week=week_cutoff, metrics=metrics, background=X_full,
        normal_reference=normal[C.NUMERIC_FEATURES].median().to_dict(),
    )


def save_bundle(bundle: ModelBundle, path: Path = C.MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path = C.MODEL_PATH) -> ModelBundle:
    return joblib.load(path)
