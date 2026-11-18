import numpy as np
import pytest

from ews import config as C
from ews.explain.feature_groups import DEMOGRAPHIC_FEATURES
from ews.explain.shap_explainer import ShapExplainer
from ews.recommend.counterfactual import RecommendationEngine
from ews.recommend.signals import student_signals


@pytest.fixture(scope="module")
def explainer(bundle):
    return ShapExplainer(bundle, n_background=25)


@pytest.fixture(scope="module")
def sample(X8, sim_df):
    hi = sim_df.index[sim_df["Label"] == "Crisis"][:2].tolist()
    lo = sim_df.index[sim_df["Label"] == "Normal"][:1].tolist()
    return X8.iloc[hi + lo]


def test_shap_is_additive_to_the_displayed_risk(explainer, sample):
    r = explainer.explain(sample, max_evals=120)
    assert np.allclose(r.base_risk + r.risk_values.sum(axis=1), r.risk, atol=1e-6)
    assert r.risk_values.shape == (3, 12)


def test_shap_groups_demographics_and_ranks_behaviour(explainer, sample):
    r = explainer.explain(sample, max_evals=120)
    assert set(DEMOGRAPHIC_FEATURES) <= set(r.feature_names)           # not one-hot columns
    top = r.global_importance().head(3)["feature"].tolist()
    assert set(top) <= {"Pct_OnTime_Assignments", "Avg_Attendance", "Avg_Logins", "Avg_Quiz_Grade"}


def test_recommendations_match_rescoring(bundle, explainer, sample):
    r = explainer.explain(sample, max_evals=120)
    sid = sample.index[0]
    x = sample.loc[sid]
    row = r.student(sid)
    probs = dict(zip(bundle.classes, bundle.predict_proba(sample.loc[[sid]])[0]))
    plan = RecommendationEngine(bundle).plan(sid, x, row, probs)
    assert plan.tier == "High" and plan.recommendations
    for rec in plan.recommendations:
        assert rec.feature not in DEMOGRAPHIC_FEATURES and rec.shap > 0
        X1 = sample.loc[[sid]].copy()
        X1[rec.feature] = rec.target
        assert np.isclose(plan.risk - bundle.risk(X1)[0], rec.delta_full)
    X2 = sample.loc[[sid]].copy()
    for rec in plan.recommendations:
        X2[rec.feature] = rec.target
    assert np.isclose(plan.risk_after_full, bundle.risk(X2)[0])
    assert plan.risk_after_full <= plan.risk + 1e-9


def test_low_risk_students_get_no_interventions(bundle, explainer, sample):
    sid = sample.index[-1]
    r = explainer.explain(sample, max_evals=120)
    probs = dict(zip(bundle.classes, bundle.predict_proba(sample.loc[[sid]])[0]))
    plan = RecommendationEngine(bundle).plan(sid, sample.loc[sid], r.student(sid), probs)
    assert plan.tier == "Low" and plan.recommendations == []


def test_signals_find_consecutive_missing(sim_df):
    row = sim_df[sim_df["Label"] == "Crisis"].iloc[0]
    assert any("consecutive" in s or "never submitted" in s for s in student_signals(row, 8))
