import numpy as np

from ews import config as C


def test_model_recipe_is_unchanged(bundle):
    cal = bundle.model
    assert cal.cv == C.CALIBRATION_CV and cal.method == "sigmoid"
    rf = cal.estimator.named_steps["clf"]
    assert rf.n_estimators == 300 and rf.random_state == 42
    assert bundle.classes == ["Crisis", "Drift", "Normal"]


def test_probabilities_valid(bundle, X8):
    P = bundle.predict_proba(X8)
    assert P.shape == (200, 3) and np.allclose(P.sum(1), 1)
    r = bundle.risk(X8)
    assert ((0 <= r) & (r <= 1)).all()


def test_validation_and_fit_quality(bundle, sim_df, X8):
    assert bundle.metrics["accuracy"] >= 0.95
    pred = np.array(bundle.predict_labels(X8))
    assert (pred == sim_df["Label"].values).mean() >= 0.97
