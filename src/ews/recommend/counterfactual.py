"""SHAP -> counterfactual recommendation engine.

For one student:
1. take the actionable features that SHAP says push risk *up*;
2. keep those where the student is worse than the on-track reference
   (median of students who finished as Normal);
3. for each of the top-k, re-score the real calibrated model with that feature
   moved (a) 50% and (b) 100% of the way to the reference;
4. report the modeled change in risk, plus the combined effect of the bundle.

Effects are *model-based what-ifs*, not causal claims: each feature is changed
alone while the others are held fixed, which can create profiles the data
never contains. Wording in the UI reflects that.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as C
from ..explain.feature_groups import is_actionable, pretty
from .templates import TEMPLATES, render_problem


@dataclass
class Recommendation:
    feature: str
    label: str
    shap: float
    current: float
    target: float
    problem: str
    action: str
    delta_partial: float       # risk reduction, closing REC_PARTIAL_STEP of the gap
    delta_full: float          # risk reduction, reaching the reference
    low_leverage: bool

    def sentence(self) -> str:
        if self.low_leverage:
            return (f"{self.problem} {self.action} "
                    f"(Modeled effect of this change alone is small, so pair it with the others.)")
        if self.delta_partial < C.REC_MIN_DELTA:
            effect = (f"Modeled risk barely moves with partial improvement; reaching the on-track "
                      f"level could lower it by about {self.delta_full:.2f}.")
        else:
            effect = (f"Modeled risk could drop by about {self.delta_partial:.2f} with partial "
                      f"improvement and {self.delta_full:.2f} if this reaches the on-track level.")
        return f"{self.problem} {self.action} {effect}"


@dataclass
class StudentPlan:
    student_id: str
    risk: float
    tier: str
    pattern: str
    recommendations: list = field(default_factory=list)
    combined_partial: float = 0.0
    combined_full: float = 0.0
    risk_after_partial: float = 0.0
    risk_after_full: float = 0.0
    evidence: list = field(default_factory=list)
    headline: str = ""

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self.recommendations])


def risk_tier(risk: float) -> str:
    if risk >= C.RISK_HIGH:
        return "High"
    if risk >= C.RISK_MEDIUM:
        return "Medium"
    return "Low"


class RecommendationEngine:
    def __init__(self, bundle, top_k: int = C.REC_TOP_K,
                 partial: float = C.REC_PARTIAL_STEP, min_delta: float = C.REC_MIN_DELTA):
        self.bundle = bundle
        self.top_k = top_k
        self.partial = partial
        self.min_delta = min_delta
        self.reference = bundle.normal_reference

    def _risk(self, X: pd.DataFrame) -> np.ndarray:
        return self.bundle.risk(X)

    def plan(self, student_id, x: pd.Series, shap_row: pd.DataFrame,
             probs: dict, evidence: list = None) -> StudentPlan:
        """x: the student's feature row; shap_row: ShapResult.student(...) frame;
        probs: {class: probability}."""
        X0 = x.to_frame().T.astype({c: float for c in C.NUMERIC_FEATURES})
        risk0 = float(self._risk(X0)[0])
        tier = risk_tier(risk0)
        non_normal = {k: v for k, v in probs.items() if k != "Normal"}
        pattern = max(non_normal, key=non_normal.get) if non_normal else "Normal"
        plan = StudentPlan(student_id=student_id, risk=risk0, tier=tier,
                           pattern=pattern if tier != "Low" else "Normal",
                           risk_after_partial=risk0, risk_after_full=risk0,
                           evidence=evidence or [])

        if tier == "Low":
            plan.headline = ("No intervention needed. Behaviour is in line with on-track students; "
                             "consider a short positive note or leadership opportunity.")
            return plan

        cands = shap_row[(shap_row["feature"].map(is_actionable)) & (shap_row["shap"] > 0)]
        recs, partial_vals, full_vals, variants = [], {}, {}, []
        for _, r in cands.iterrows():
            f = r["feature"]
            if f not in TEMPLATES:
                continue
            cur, tgt = float(x[f]), float(self.reference[f])
            if cur >= tgt:                      # already at or above the reference
                continue
            partial_vals[f] = cur + self.partial * (tgt - cur)
            full_vals[f] = tgt
            recs.append((f, r["shap"], cur, tgt))
            if len(recs) == self.top_k:
                break

        for f, s, cur, tgt in recs:
            Xp, Xf = X0.copy(), X0.copy()
            Xp.loc[:, f] = partial_vals[f]
            Xf.loc[:, f] = full_vals[f]
            dp = risk0 - float(self._risk(Xp)[0])
            df_ = risk0 - float(self._risk(Xf)[0])
            plan.recommendations.append(Recommendation(
                feature=f, label=TEMPLATES[f]["label"], shap=float(s), current=cur, target=tgt,
                problem=render_problem(f, cur, tgt), action=TEMPLATES[f]["action"],
                delta_partial=dp, delta_full=df_,
                low_leverage=max(dp, df_) < self.min_delta,
            ))

        if recs:                                # combined bundle effect
            Xp, Xf = X0.copy(), X0.copy()
            for f in partial_vals:
                Xp.loc[:, f] = partial_vals[f]
                Xf.loc[:, f] = full_vals[f]
            plan.risk_after_partial = float(self._risk(Xp)[0])
            plan.risk_after_full = float(self._risk(Xf)[0])
            plan.combined_partial = risk0 - plan.risk_after_partial
            plan.combined_full = risk0 - plan.risk_after_full
            plan.headline = (
                f"Modeled risk {risk0:.2f}. Acting on the top {len(recs)} drivers together could "
                f"lower it to about {plan.risk_after_partial:.2f} (partial improvement) or "
                f"{plan.risk_after_full:.2f} (on-track level).")
        else:
            plan.headline = (f"Modeled risk {risk0:.2f}, but no single behaviour stands out as "
                             f"actionable; start with a general check-in.")
        return plan
