import numpy as np
import pandas as pd

from ews import config as C
from ews.tna.compare import compare_groups
from ews.tna.network import (centralities, fit_group_models, fit_tna, network_summary,
                             student_count_tensor)
from ews.tna.sequences import build_sequences, week_state


def test_state_rules():
    assert week_state(9, "Never Submitted", "A") == "Missed"
    assert week_state(9, "Late", "A") == "Late"
    assert week_state(9, "On Time", "F") == "Struggling"
    assert week_state(9, "On Time", "A") == "Engaged"
    assert week_state(4, "On Time", "A") == "Steady"
    assert week_state(1, "On Time", "A") == "Quiet"


def test_sequences_use_known_states(sim_df):
    seqs = build_sequences(sim_df, 10)
    assert len(seqs) == 200 and all(len(s) == 10 for s in seqs.values())
    assert {x for s in seqs.values() for x in s} <= set(C.TNA_STATES)


def test_network_basics():
    seqs = {"a": ["Engaged", "Engaged", "Late", "Missed"], "b": ["Late", "Missed", "Missed", "Engaged"]}
    m = fit_tna(seqs)
    assert m.counts.sum() == 6
    sums = m.probs.sum(1)
    assert np.allclose(sums[sums > 0], 1)
    i = C.TNA_STATES.index("Missed")
    assert np.isclose(m.probs[i, i], 0.5)
    assert set(centralities(m).columns) >= {"OutStrength", "InStrength", "Betweenness", "Inertia"}
    assert 0 <= network_summary(m)["density"] <= 1


def test_group_difference_detects_real_and_not_null_effects(sim_df):
    seqs = build_sequences(sim_df, 16)
    ids, T = student_count_tensor(seqs, C.TNA_STATES)
    lab = sim_df.set_index("Student_ID").loc[ids, "Label"]
    real = compare_groups(T, (lab == "Normal").to_numpy(), (lab == "Crisis").to_numpy(),
                          C.TNA_STATES, n_perm=200)
    assert (real["p_adj"] < 0.05).sum() > 0
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(lab.values)
    null = compare_groups(T, shuffled == "Normal", shuffled == "Crisis", C.TNA_STATES, n_perm=200)
    assert (null["p_adj"] < 0.05).sum() <= 1
    assert real["p_value"].between(0, 1).all()


def test_group_models(sim_df):
    seqs = build_sequences(sim_df, 8)
    g = sim_df.set_index("Student_ID")["Label"]
    models = fit_group_models(seqs, g)
    assert set(models) == {"Crisis", "Drift", "Normal"}
    assert sum(m.n_students for m in models.values()) == 200
