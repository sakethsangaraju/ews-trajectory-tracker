"""SHAP explanations for the *deployed, calibrated* model.

The model is CalibratedClassifierCV(Pipeline(OneHot -> RandomForest)), which
TreeExplainer cannot take directly, and a tree-only explanation would explain
the uncalibrated forest rather than the probability shown on the dashboard.
We therefore use SHAP's PermutationExplainer on the model's full
``predict_proba`` over the 12 *original* inputs. Benefits:

* the waterfall adds up exactly to the displayed risk score
  (base value + sum of contributions = risk);
* one-hot columns never appear, so Gender / Ethnicity / Scholarship are each a
  single feature;
* it works for any model behind ``ModelBundle.predict_proba``.

Risk is defined as 1 - P(Normal), so risk SHAP = -SHAP(P(Normal)) exactly.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from .. import config as C
from .feature_groups import FEATURE_FAMILY, pretty


class _Codec:
    """Maps the mixed numeric/categorical frame <-> a purely numeric array."""

    def __init__(self, reference: pd.DataFrame, columns):
        self.columns = list(columns)
        self.cats = {c: sorted(reference[c].astype(str).unique()) for c in C.CAT_FEATURES}

    def encode(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[self.columns].copy()
        for c, levels in self.cats.items():
            lut = {v: i for i, v in enumerate(levels)}
            Z[c] = Z[c].astype(str).map(lut).fillna(-1)
        return Z.to_numpy(dtype=float)

    def decode(self, Z: np.ndarray) -> pd.DataFrame:
        X = pd.DataFrame(Z, columns=self.columns)
        for c, levels in self.cats.items():
            idx = X[c].round().astype(int).to_numpy()
            arr = np.array(levels + ["Unknown"], dtype=object)
            X[c] = arr[np.where((idx >= 0) & (idx < len(levels)), idx, len(levels))]
        return X


@dataclass
class ShapResult:
    index: pd.Index
    feature_names: list
    data: pd.DataFrame              # feature values explained
    risk_values: np.ndarray         # (n, f) contribution to risk
    base_risk: float                # expected risk over the background
    risk: np.ndarray                # (n,) calibrated risk (= base + sum of values)
    class_values: np.ndarray        # (n, f, n_classes) per-class contributions
    classes: list

    # ---- views ----------------------------------------------------------
    def student(self, student_id) -> pd.DataFrame:
        i = self.index.get_loc(student_id)
        out = pd.DataFrame({
            "feature": self.feature_names,
            "label": [pretty(f) for f in self.feature_names],
            "value": self.data.iloc[i].values,
            "shap": self.risk_values[i],
        })
        out["abs"] = out["shap"].abs()
        return out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)

    def global_importance(self) -> pd.DataFrame:
        imp = pd.DataFrame({
            "feature": self.feature_names,
            "label": [pretty(f) for f in self.feature_names],
            "family": [FEATURE_FAMILY[f] for f in self.feature_names],
            "mean_abs_shap": np.abs(self.risk_values).mean(axis=0),
            "mean_shap": self.risk_values.mean(axis=0),
        })
        return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    def per_class_importance(self) -> pd.DataFrame:
        m = np.abs(self.class_values).mean(axis=0)          # (f, classes)
        return pd.DataFrame(m, index=[pretty(f) for f in self.feature_names], columns=self.classes)

    def family_importance(self) -> pd.DataFrame:
        g = self.global_importance().groupby("family")["mean_abs_shap"].sum()
        return g.sort_values(ascending=False).reset_index()

    def long_frame(self) -> pd.DataFrame:
        """(student, feature, value, shap) for beeswarm-style plots."""
        n, f = self.risk_values.shape
        return pd.DataFrame({
            "Student_ID": np.repeat(self.index.values, f),
            "feature": np.tile(self.feature_names, n),
            "label": np.tile([pretty(x) for x in self.feature_names], n),
            "shap": self.risk_values.ravel(),
            "value": self.data.to_numpy(dtype=object).ravel(),
        })


class ShapExplainer:
    def __init__(self, bundle, background: pd.DataFrame = None,
                 n_background: int = C.SHAP_BACKGROUND_SIZE, seed: int = C.RANDOM_STATE):
        self.bundle = bundle
        self.columns = bundle.feature_columns
        ref = bundle.background if background is None else background
        self.codec = _Codec(ref, self.columns)
        bg = ref[self.columns]
        if len(bg) > n_background:
            bg = bg.sample(n_background, random_state=seed)
        self.bg_codes = self.codec.encode(bg)
        self.seed = seed
        self._normal_idx = bundle.classes.index("Normal")
        self._explainer = shap.PermutationExplainer(
            self._predict_codes, shap.maskers.Independent(self.bg_codes, max_samples=len(self.bg_codes)),
            seed=seed,
        )

    def _predict_codes(self, Z: np.ndarray) -> np.ndarray:
        return self.bundle.predict_proba(self.codec.decode(Z))

    def explain(self, X: pd.DataFrame, max_evals: int = C.SHAP_MAX_EVALS) -> ShapResult:
        X = X[self.columns]
        Z = self.codec.encode(X)
        exp = self._explainer(Z, max_evals=max_evals, silent=True)
        vals = np.asarray(exp.values)                       # (n, f, classes)
        base = np.asarray(exp.base_values)                  # (n, classes)
        if vals.ndim == 2:                                  # single output safety
            vals, base = vals[..., None], base[..., None]
        ni = self._normal_idx
        risk_values = -vals[:, :, ni]
        base_risk = float(1.0 - base[0, ni])
        risk = 1.0 - self.bundle.predict_proba(X)[:, ni]
        return ShapResult(
            index=X.index, feature_names=self.columns, data=X.copy(),
            risk_values=risk_values, base_risk=base_risk, risk=risk,
            class_values=vals, classes=self.bundle.classes,
        )
