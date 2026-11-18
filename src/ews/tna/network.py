"""Transition networks and their structural metrics (numpy + networkx).

Follows the TNA recipe: count transitions between consecutive states, row
normalise to probabilities, then describe the weighted directed network with
strength, betweenness, density and communities.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from .. import config as C


def student_count_tensor(sequences: dict, states: list):
    """-> (ids, array (n, S, S)) of per-student transition counts."""
    idx = {s: i for i, s in enumerate(states)}
    ids = list(sequences)
    S = len(states)
    T = np.zeros((len(ids), S, S))
    for k, sid in enumerate(ids):
        seq = [x for x in sequences[sid] if x in idx]
        for a, b in zip(seq[:-1], seq[1:]):
            T[k, idx[a], idx[b]] += 1
    return ids, T


def row_normalise(counts: np.ndarray) -> np.ndarray:
    rows = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, rows, out=np.zeros_like(counts, dtype=float), where=rows > 0)


@dataclass
class TNAModel:
    name: str
    states: list
    counts: np.ndarray            # (S, S)
    probs: np.ndarray             # (S, S) row-stochastic
    initial: np.ndarray           # (S,) distribution of the first state
    n_students: int

    def graph(self, prune: float = C.TNA_PRUNE, self_loops: bool = False) -> nx.DiGraph:
        G = nx.DiGraph()
        G.add_nodes_from(self.states)
        for i, a in enumerate(self.states):
            for j, b in enumerate(self.states):
                p = self.probs[i, j]
                if p >= prune and (self_loops or i != j):
                    G.add_edge(a, b, weight=float(p), cost=1.0 / float(p))
        return G

    def matrix_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.probs, index=self.states, columns=self.states)


def fit_tna(sequences: dict, states: list = None, name: str = "all") -> TNAModel:
    states = states or C.TNA_STATES
    ids, T = student_count_tensor(sequences, states)
    counts = T.sum(axis=0)
    first = np.zeros(len(states))
    for sid in ids:
        seq = sequences[sid]
        if seq and seq[0] in states:
            first[states.index(seq[0])] += 1
    initial = first / first.sum() if first.sum() else first
    return TNAModel(name, list(states), counts, row_normalise(counts), initial, len(ids))


def fit_group_models(sequences: dict, groups: pd.Series, states: list = None) -> dict:
    """One TNA model per group value (``groups`` indexed by student id)."""
    out = {}
    for g in sorted(groups.dropna().unique()):
        members = [s for s in sequences if groups.get(s) == g]
        if members:
            out[g] = fit_tna({s: sequences[s] for s in members}, states, name=str(g))
    return out


def centralities(model: TNAModel, prune: float = C.TNA_PRUNE) -> pd.DataFrame:
    G = model.graph(prune)
    P = model.probs
    off = P - np.diag(np.diag(P))
    bet = nx.betweenness_centrality(G, weight="cost") if G.number_of_edges() else {s: 0.0 for s in model.states}
    return pd.DataFrame({
        "OutStrength": off.sum(axis=1),
        "InStrength": off.sum(axis=0),
        "Betweenness": [bet[s] for s in model.states],
        "Inertia": np.diag(P),                      # prob. of staying in the same state
    }, index=model.states)


def network_summary(model: TNAModel, prune: float = C.TNA_PRUNE) -> dict:
    G = model.graph(prune)
    S = len(model.states)
    n_edges = G.number_of_edges()
    U = nx.Graph()
    U.add_nodes_from(model.states)
    for a, b, d in G.edges(data=True):
        w = d["weight"] + (G[b][a]["weight"] if G.has_edge(b, a) else 0.0)
        U.add_edge(a, b, weight=w)
    if U.number_of_edges():
        comms = [sorted(c) for c in nx.community.greedy_modularity_communities(U, weight="weight")]
        modularity = nx.community.modularity(U, [set(c) for c in comms], weight="weight")
    else:
        comms, modularity = [[s] for s in model.states], 0.0
    return {
        "density": n_edges / (S * (S - 1)),
        "n_edges": n_edges,
        "mean_inertia": float(np.mean(np.diag(model.probs))),
        "communities": comms,
        "modularity": float(modularity),
    }


def top_transitions(model: TNAModel, k: int = 5, include_loops: bool = True) -> pd.DataFrame:
    rows = []
    for i, a in enumerate(model.states):
        for j, b in enumerate(model.states):
            if (i == j and not include_loops) or model.counts[i, j] == 0:
                continue
            rows.append((a, b, model.probs[i, j], int(model.counts[i, j])))
    df = pd.DataFrame(rows, columns=["from", "to", "prob", "count"])
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)
