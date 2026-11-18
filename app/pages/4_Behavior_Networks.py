import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from _common import setup, sidebar  # noqa: E402
from _viz import difference_figure, heatmap, network_figure, sequence_index, state_legend_html  # noqa: E402
from ews import config as C  # noqa: E402
from ews.services.pipeline import GROUP_OPTIONS  # noqa: E402
from ews.tna.network import centralities, network_summary, top_transitions  # noqa: E402

setup("Behavior Networks", "🕸️")
svc, week = sidebar(show_week=False)

st.title("Behavior networks (TNA)")
st.markdown(state_legend_html(), unsafe_allow_html=True)
st.warning("Prototype caveat: the simulated data has weekly aggregates, not click-stream events, so each **week** "
           "is one behaviour state. Grouping by predicted or true label is partly circular on simulated data "
           "(the generator writes the differences in). Treat this page as a working method demo; the same code "
           "accepts real event sequences.", icon="⚠️")

c1, c2, c3, c4 = st.columns(4)
upto = c1.slider("Sequence through week", C.MIN_WEEK, C.MAX_WEEK, C.MAX_WEEK)
opts = [g for g in GROUP_OPTIONS if svc.has_labels or not g.startswith("True")]
group_by = c2.selectbox("Group students by", opts)
models = svc.tna_models(upto, group_by)
groups = [g for g in models if g != "All students"]
prune = c3.slider("Hide transitions below", 0.0, 0.3, C.TNA_PRUNE, 0.01)
if len(groups) < 2:
    st.error("Need at least two groups to compare. Pick a different grouping.")
    st.stop()
a = c4.selectbox("Compare", groups, index=0)
b = st.selectbox("against", [g for g in groups if g != a], index=len(groups) - 2 if len(groups) > 2 else 0)

tab_net, tab_met, tab_diff, tab_seq = st.tabs(["Group networks", "Structure metrics", "Group differences", "Sequences"])

with tab_net:
    cols = st.columns(2)
    for col, g in zip(cols, [a, b]):
        m = models[g]
        col.plotly_chart(network_figure(m, prune, f"{g} (n={m.n_students})"), width="stretch")
        col.plotly_chart(heatmap(m.matrix_frame(), f"{g}: transition probabilities"), width="stretch")
    st.caption("Node size = how often the state occurs. ↻ = probability of staying in the same state next week. "
               "Arrow width and label = transition probability.")

with tab_met:
    rows = []
    for g in [a, b, "All students"]:
        s = network_summary(models[g], prune or 0.0001)
        rows.append({"Group": g, "Students": models[g].n_students, "Edges": s["n_edges"],
                     "Density": s["density"], "Mean inertia": s["mean_inertia"], "Modularity": s["modularity"],
                     "Communities": " | ".join(", ".join(c) for c in s["communities"])})
    st.dataframe(pd.DataFrame(rows).style.format({"Density": "{:.2f}", "Mean inertia": "{:.2f}", "Modularity": "{:.2f}"}),
                 hide_index=True, width="stretch")
    m1, m2 = st.columns(2)
    for col, g in zip((m1, m2), (a, b)):
        col.markdown(f"**{g}: state centrality**")
        col.dataframe(centralities(models[g], prune or 0.0001).style.format("{:.2f}"), width="stretch")
        col.markdown(f"**{g}: most frequent transitions**")
        col.dataframe(top_transitions(models[g], 6).style.format({"prob": "{:.2f}"}), hide_index=True, width="stretch")
    st.caption("Strengths exclude self-loops. Inertia = self-loop probability (staying in a state). "
               "Betweenness uses 1/probability as edge cost.")

with tab_diff:
    n_perm = st.select_slider("Permutations", [200, 500, 1000, 2000], value=500)
    edges = svc.tna_compare(upto, group_by, a, b, n_perm=n_perm)
    st.plotly_chart(difference_figure(edges, C.TNA_STATES, a, b), width="stretch")
    sig = edges[(edges["prob_a"] > 0) | (edges["prob_b"] > 0)].sort_values("p_adj")
    st.markdown("**Edge-level permutation test** (shuffles group membership; Benjamini–Hochberg adjusted)")
    shown = sig.rename(columns={"prob_a": f"P ({a})", "prob_b": f"P ({b})"})
    st.dataframe(shown.style.format({f"P ({a})": "{:.2f}", f"P ({b})": "{:.2f}", "diff": "{:+.2f}",
                                     "p_value": "{:.3f}", "p_adj": "{:.3f}"}),
                 hide_index=True, width="stretch", height=330)
    st.download_button("Download edge table (CSV)", sig.to_csv(index=False), file_name="tna_group_comparison.csv")

with tab_seq:
    st.markdown("Each row is a student (sorted by modeled risk), each column a week, colour = behaviour state.")
    order = svc.ranked(min(upto, C.MAX_WEEK))["Student_ID"].tolist()
    st.plotly_chart(sequence_index(svc.sequences(upto), order, C.TNA_STATES), width="stretch")
