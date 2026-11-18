"""Group comparison: difference network + permutation test (per edge)."""
import numpy as np
import pandas as pd

from .. import config as C
from .network import row_normalise


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        adj[i] = prev
    return adj


def compare_groups(tensor: np.ndarray, in_a: np.ndarray, in_b: np.ndarray, states: list,
                   n_perm: int = C.TNA_N_PERM, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Edge table for group A minus group B.

    ``tensor``: (n, S, S) per-student counts; ``in_a`` / ``in_b``: boolean masks.
    The null shuffles group membership among the students of A and B.
    """
    S = len(states)
    sel = np.where(in_a | in_b)[0]
    C_all = tensor[sel].reshape(len(sel), -1)
    is_a = in_a[sel]
    n_a = int(is_a.sum())

    def diff(mask):
        pa = row_normalise(C_all[mask].sum(0).reshape(S, S))
        pb = row_normalise(C_all[~mask].sum(0).reshape(S, S))
        return pa, pb

    pa, pb = diff(is_a)
    obs = pa - pb
    rng = np.random.default_rng(seed)
    exceed = np.zeros((S, S))
    for _ in range(n_perm):
        perm = np.zeros(len(sel), dtype=bool)
        perm[rng.choice(len(sel), n_a, replace=False)] = True
        qa, qb = diff(perm)
        exceed += np.abs(qa - qb) >= np.abs(obs) - 1e-12
    p = (exceed + 1) / (n_perm + 1)

    rows = [(states[i], states[j], pa[i, j], pb[i, j], obs[i, j], p[i, j])
            for i in range(S) for j in range(S)]
    out = pd.DataFrame(rows, columns=["from", "to", "prob_a", "prob_b", "diff", "p_value"])
    # only test edges that exist in at least one group
    exists = (out["prob_a"] > 0) | (out["prob_b"] > 0)
    out["p_adj"] = 1.0
    out.loc[exists, "p_adj"] = _bh(out.loc[exists, "p_value"].to_numpy())
    return out


def pattern_similarity(student_counts: np.ndarray, group_probs: dict) -> pd.Series:
    """Similarity of one student's transition profile to each group's network
    (1 - mean absolute row difference over the rows the student visited)."""
    P = row_normalise(student_counts)
    visited = student_counts.sum(axis=1) > 0
    out = {}
    for g, Q in group_probs.items():
        out[g] = float(1.0 - np.abs(P[visited] - Q[visited]).sum(axis=1).mean() / 2) if visited.any() else np.nan
    return pd.Series(out)
