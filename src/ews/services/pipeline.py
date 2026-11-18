"""EWSService: the single facade the UI (or a future FastAPI layer) calls.

It owns: dataset, trained model, per-week features and scores, SHAP results
(memory + disk cache), recommendation plans and TNA objects.
"""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import config as C
from ..data.loader import ensure_sim_dataset, load_students
from ..explain.shap_explainer import ShapExplainer, ShapResult
from ..features.engineering import build_feature_frame
from ..model.train import ModelBundle, load_bundle, save_bundle, train_model
from ..recommend.counterfactual import RecommendationEngine, StudentPlan, risk_tier
from ..recommend.legacy_rules import recommendation_from_label
from ..recommend.signals import student_signals
from ..tna import compare as tna_compare
from ..tna import network as tna_net
from ..tna.sequences import build_sequences

DATASETS = {"simulated": C.SIM_CSV, "rukmini": C.RUKMINI_CSV}
GROUP_OPTIONS = ["Predicted pattern", "Risk tier", "True label (simulated only)"]


def get_bundle(retrain: bool = False) -> ModelBundle:
    if C.MODEL_PATH.exists() and not retrain:
        return load_bundle()
    train_df = load_students(ensure_sim_dataset())
    bundle = train_model(train_df)
    save_bundle(bundle)
    return bundle


class EWSService:
    def __init__(self, bundle: ModelBundle, df: pd.DataFrame, dataset: str = "simulated"):
        self.bundle = bundle
        self.df = df.reset_index(drop=True)
        self.dataset = dataset
        self.by_id = self.df.set_index("Student_ID", drop=False)
        self.engine = RecommendationEngine(bundle)
        self._explainer = None
        self._feat, self._scored, self._shap, self._plans = {}, {}, {}, {}
        self._seq = {}

    # ---------------------------------------------------------------- build
    @classmethod
    def load(cls, dataset: str = "simulated", retrain: bool = False) -> "EWSService":
        bundle = get_bundle(retrain)
        path = DATASETS[dataset]
        if dataset == "simulated":
            ensure_sim_dataset(path)
        return cls(bundle, load_students(path), dataset)

    @property
    def student_ids(self) -> list:
        return list(self.df["Student_ID"])

    @property
    def has_labels(self) -> bool:
        return bool((self.df["Label"] != "Unknown").any())

    @property
    def explainer(self) -> ShapExplainer:
        if self._explainer is None:
            self._explainer = ShapExplainer(self.bundle)
        return self._explainer

    # ------------------------------------------------------------- features
    def features(self, week: int = C.TRAIN_WEEK) -> pd.DataFrame:
        if week not in self._feat:
            self._feat[week] = build_feature_frame(self.df, week)
        return self._feat[week]

    def trend_warning(self, week: int) -> str:
        if week < 8:
            return ("Trend features need 8 weeks of data; before week 8 they are set to 0, "
                    "so scores here rely on the other 8 inputs and are less reliable.")
        if week > 8:
            return ("The model was trained on week-8 features; later weeks are scored with the "
                    "same model, so treat them as indicative.")
        return ""

    # --------------------------------------------------------------- scores
    def scored(self, week: int = C.TRAIN_WEEK) -> pd.DataFrame:
        if week not in self._scored:
            X = self.features(week)
            P = self.bundle.predict_proba(X)
            cl = self.bundle.classes
            out = self.df[["Student_ID", "Gender", "Ethnicity", "Scholarship", "Label"]].copy()
            for i, c in enumerate(cl):
                out[f"Prob_{c}"] = P[:, i]
            out["Risk"] = 1.0 - P[:, cl.index("Normal")]
            out["Predicted_Label"] = [cl[i] for i in P.argmax(axis=1)]
            out["Risk_Tier"] = out["Risk"].map(risk_tier)
            out = out.set_index("Student_ID", drop=False)
            self._scored[week] = out
        return self._scored[week]

    def ranked(self, week: int = C.TRAIN_WEEK) -> pd.DataFrame:
        """Scores ordered for advisors: risk (rounded, so 0.966 vs 0.967 is a tie), then P(Crisis)."""
        d = self.scored(week)
        return (d.assign(_r=d["Risk"].round(2)).sort_values(["_r", "Prob_Crisis"], ascending=False)
                .drop(columns="_r"))

    def risk_history(self, weeks=range(C.MIN_WEEK, C.MAX_WEEK + 1)) -> pd.DataFrame:
        frames = [self.scored(w)[["Student_ID", "Risk"]].assign(Week=w) for w in weeks]
        return pd.concat(frames, ignore_index=True)

    # ----------------------------------------------------------------- SHAP
    def _cache_path(self, week: int, X: pd.DataFrame) -> Path:
        h = hashlib.md5(pd.util.hash_pandas_object(X, index=True).values.tobytes()
                        + str(self.bundle.metrics.get("accuracy")).encode()
                        + str((C.SHAP_BACKGROUND_SIZE, C.SHAP_MAX_EVALS)).encode()).hexdigest()[:12]
        return C.ARTIFACT_DIR / f"shap_{self.dataset}_w{week}_{h}.joblib"

    def has_cohort_shap(self, week: int) -> bool:
        return week in self._shap or self._cache_path(week, self.features(week)).exists()

    def shap(self, week: int = C.TRAIN_WEEK) -> ShapResult:
        """Cohort-wide SHAP (slow the first time, then cached on disk)."""
        if week not in self._shap:
            X = self.features(week)
            path = self._cache_path(week, X)
            if path.exists():
                self._shap[week] = joblib.load(path)
            else:
                res = self.explainer.explain(X)
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(res, path)
                self._shap[week] = res
        return self._shap[week]

    def shap_student(self, student_id: str, week: int = C.TRAIN_WEEK):
        """Fast single-student explanation. Returns (frame, base_risk, risk)."""
        if week in self._shap:
            r = self._shap[week]
            return r.student(student_id), r.base_risk, float(r.risk[r.index.get_loc(student_id)])
        X = self.features(week).loc[[student_id]]
        r = self.explainer.explain(X)
        return r.student(student_id), r.base_risk, float(r.risk[0])

    # ----------------------------------------------------------------- recs
    def plan(self, student_id: str, week: int = C.TRAIN_WEEK) -> StudentPlan:
        key = (week, student_id)
        if key not in self._plans:
            frame, _, _ = self.shap_student(student_id, week)
            x = self.features(week).loc[student_id]
            row = self.scored(week).loc[student_id]
            probs = {c: float(row[f"Prob_{c}"]) for c in self.bundle.classes}
            ev = student_signals(self.by_id.loc[student_id], week)
            self._plans[key] = self.engine.plan(student_id, x, frame, probs, ev)
        return self._plans[key]

    def legacy_recommendation(self, student_id: str, week: int = C.TRAIN_WEEK):
        row = self.scored(week).loc[student_id]
        return recommendation_from_label(row["Predicted_Label"], prob_drift=row.get("Prob_Drift"))

    def roster(self, week: int = C.TRAIN_WEEK, with_drivers: bool = True) -> pd.DataFrame:
        """Roster with the top SHAP driver per student (needs cohort SHAP)."""
        df = self.ranked(week).copy()
        if with_drivers:
            r = self.shap(week)
            top = np.abs(r.risk_values).argmax(axis=1)
            df["Top_Driver"] = [r.feature_names[i] for i in top]
            df["Top_Driver_SHAP"] = r.risk_values[np.arange(len(top)), top]
        prev = (self.scored(week - 1)["Risk"] if week > C.MIN_WEEK else None)
        df["Risk_Change_vs_Prev_Week"] = (df["Risk"] - prev) if prev is not None else 0.0
        return df

    # ------------------------------------------------------------------ TNA
    def sequences(self, week: int = C.WEEKS_IN_TERM) -> dict:
        if week not in self._seq:
            self._seq[week] = build_sequences(self.df, week)
        return self._seq[week]

    def group_series(self, group_by: str, week: int) -> pd.Series:
        s = self.scored(week)
        if group_by == "Predicted pattern":
            return s["Predicted_Label"]
        if group_by == "Risk tier":
            return s["Risk_Tier"]
        if group_by.startswith("True label"):
            return s["Label"].where(s["Label"] != "Unknown")
        raise ValueError(group_by)

    def tna_models(self, week: int, group_by: str = "Predicted pattern") -> dict:
        seq = self.sequences(week)
        models = {"All students": tna_net.fit_tna(seq, name="All students")}
        models.update(tna_net.fit_group_models(seq, self.group_series(group_by, min(week, C.MAX_WEEK))))
        return models

    def tna_compare(self, week: int, group_by: str, a: str, b: str,
                    n_perm: int = C.TNA_N_PERM) -> pd.DataFrame:
        seq = self.sequences(week)
        ids, T = tna_net.student_count_tensor(seq, C.TNA_STATES)
        g = self.group_series(group_by, min(week, C.MAX_WEEK)).reindex(ids)
        return tna_compare.compare_groups(T, (g == a).to_numpy(), (g == b).to_numpy(),
                                          C.TNA_STATES, n_perm=n_perm)

    def student_tna(self, student_id: str, week: int, group_models: dict):
        seq = {student_id: self.sequences(week)[student_id]}
        _, T = tna_net.student_count_tensor(seq, C.TNA_STATES)
        sims = tna_compare.pattern_similarity(T[0], {g: m.probs for g, m in group_models.items()
                                                      if g != "All students"})
        return seq[student_id], tna_net.fit_tna(seq, name=student_id), sims

    # ----------------------------------------------------------- evaluation
    def counterfactual_validity(self, week: int = C.TRAIN_WEEK) -> dict:
        """Of High-risk students, how many drop out of the High tier if the
        recommended drivers reach the on-track level / improve partially?"""
        s = self.scored(week)
        high = s.index[s["Risk_Tier"] == "High"]
        rows = []
        for sid in high:
            p = self.plan(sid, week)
            rows.append((sid, p.risk, p.risk_after_partial, p.risk_after_full, len(p.recommendations)))
        d = pd.DataFrame(rows, columns=["Student_ID", "risk", "after_partial", "after_full", "n_recs"])
        if d.empty:
            return {"n_high": 0}
        return {
            "n_high": len(d),
            "with_recommendations": int((d["n_recs"] > 0).sum()),
            "flip_partial": float((d["after_partial"] < C.RISK_HIGH).mean()),
            "flip_full": float((d["after_full"] < C.RISK_HIGH).mean()),
            "mean_reduction_partial": float((d["risk"] - d["after_partial"]).mean()),
            "mean_reduction_full": float((d["risk"] - d["after_full"]).mean()),
        }
