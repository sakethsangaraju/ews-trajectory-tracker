import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from _common import setup, sidebar, tier_badge  # noqa: E402
from _viz import (LABEL_COLORS, STATE_COLORS, network_figure, risk_trajectory, risk_waterfall,  # noqa: E402
                  state_legend_html, weekly_series)
from ews import config as C  # noqa: E402
from ews.explain.feature_groups import format_value, pretty  # noqa: E402

setup("Student Detail", "🔎")
svc, week = sidebar()

ids = svc.ranked(week)["Student_ID"].tolist()
default = st.session_state.get("student_id", ids[0])
sid = st.sidebar.selectbox("Student", ids, index=ids.index(default) if default in ids else 0)
st.session_state["student_id"] = sid

row = svc.scored(week).loc[sid]
raw = svc.by_id.loc[sid]
plan = svc.plan(sid, week)

h1, h2 = st.columns([3, 2])
with h1:
    st.title(sid)
    st.markdown(f"{tier_badge(plan.tier)} &nbsp; Pattern: **{row['Predicted_Label']}** &nbsp;·&nbsp; "
                f"Data through week **{week}**", unsafe_allow_html=True)
with h2:
    m1, m2 = st.columns(2)
    m1.metric("Modeled risk", f"{plan.risk:.2f}")
    m2.metric("Cohort rank", f"#{ids.index(sid) + 1} of {len(ids)}")

tab_why, tab_do, tab_traj, tab_beh = st.tabs(["Why flagged", "What to do", "Trajectory", "Behavior pattern"])

# ------------------------------------------------------------------ why
with tab_why:
    frame, base, risk = svc.shap_student(sid, week)
    st.markdown("**How each factor moves this student's risk away from the cohort average.** "
                "Red bars raise risk, green bars lower it; the bars add up exactly to the score.")
    st.plotly_chart(risk_waterfall(frame, base, risk), width="stretch")
    probs = pd.DataFrame({"Class": svc.bundle.classes, "Probability": [row[f"Prob_{c}"] for c in svc.bundle.classes]})
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.bar(probs, x="Probability", y="Class", orientation="h", color="Class",
                     color_discrete_map=LABEL_COLORS, range_x=[0, 1], text=probs["Probability"].round(2))
        fig.update_layout(height=200, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        show = frame.assign(Value=[format_value(f, v) for f, v in zip(frame["feature"], frame["value"])])
        st.dataframe(show[["label", "Value", "shap"]].rename(columns={"label": "Factor", "shap": "Effect on risk"}),
                     hide_index=True, width="stretch", height=260,
                     column_config={"Effect on risk": st.column_config.NumberColumn(format="%+.3f")})

# ------------------------------------------------------------------- do
with tab_do:
    st.markdown(f"#### {plan.headline}")
    if plan.evidence:
        st.markdown("**Supporting evidence from the weekly records**")
        for e in plan.evidence:
            st.markdown(f"- {e}")
    if plan.recommendations:
        st.markdown("**Recommended actions** (ordered by SHAP contribution)")
        for i, r in enumerate(plan.recommendations, 1):
            with st.container(border=True):
                a, b = st.columns([4, 1.4])
                a.markdown(f"**{i}. {r.label}**  \n{r.problem}  \n➡️ {r.action}")
                if r.low_leverage:
                    b.metric("Modeled effect", "small", help="Alone this change barely moves the score.")
                else:
                    b.metric("Risk reduction", f"−{r.delta_partial:.2f}", f"−{r.delta_full:.2f} if on-track",
                             delta_color="off")
        c1, c2, c3 = st.columns(3)
        c1.metric("Current risk", f"{plan.risk:.2f}")
        c2.metric("After partial improvement", f"{plan.risk_after_partial:.2f}",
                  f"{-plan.combined_partial:+.2f}", delta_color="inverse")
        c3.metric("If drivers reach on-track level", f"{plan.risk_after_full:.2f}",
                  f"{-plan.combined_full:+.2f}", delta_color="inverse")
    st.caption("These are **model-based what-ifs**, not causal predictions: each driver is changed while "
               "others stay fixed, and the model was trained on simulated data. Use as a conversation starter.")
    with st.expander("Compare with the original label-based rule"):
        rec, note = svc.legacy_recommendation(sid, week)
        st.write(f"**Legacy rule:** {rec}")
        st.write(note)

# ----------------------------------------------------------------- traj
with tab_traj:
    hist = svc.risk_history()
    st.plotly_chart(risk_trajectory(hist, sid), width="stretch")
    st.caption("Risk recomputed with data through each week, using the same model. "
               "Below week 8 the trend features are zero, so early weeks are less reliable.")
    full = svc.df
    normal_mask = (full["Label"] == "Normal") if svc.has_labels else (svc.scored(week)["Predicted_Label"].values == "Normal")
    normal = full[normal_mask]
    def med(col):
        return pd.DataFrame(normal[col].tolist()).median()
    g1, g2 = st.columns(2)
    g1.plotly_chart(weekly_series(raw, med("Weekly_Logins"), "Weekly_Logins", "Logins per week", week), width="stretch")
    g2.plotly_chart(weekly_series(raw, med("Weekly_Attendance"), "Weekly_Attendance", "Attendance (0–2)", week), width="stretch")
    st.caption("Grey area = weeks after the selected cutoff (not used by the model at this week). "
               "Dotted line = median of on-track students.")

# ------------------------------------------------------------------ beh
with tab_beh:
    st.markdown("Each week becomes a behaviour state; the network shows how this student moves between states.")
    st.markdown(state_legend_html(), unsafe_allow_html=True)
    seq_week = st.slider("Sequence through week", C.MIN_WEEK, C.MAX_WEEK, week, key="seq_w")
    gmodels = svc.tna_models(seq_week, "Predicted pattern")
    seq, smodel, sims = svc.student_tna(sid, seq_week, gmodels)
    st.markdown(" ".join(f"<span style='background:{STATE_COLORS[s]};color:#fff;padding:2px 6px;border-radius:6px;"
                         f"font-size:11px'>{s[:3]}</span>" for s in seq), unsafe_allow_html=True)
    n1, n2 = st.columns(2)
    n1.plotly_chart(network_figure(smodel, prune=0.0001, title=f"{sid}: own transitions"), width="stretch")
    with n2:
        st.markdown("**Which group's transition pattern does this student resemble?**")
        sim = sims.sort_values(ascending=False).rename("Similarity").to_frame()
        st.dataframe(sim.style.format("{:.2f}"), width="stretch")
        from ews.tna.network import top_transitions
        st.markdown("**Most frequent transitions**")
        st.dataframe(top_transitions(smodel, 5).style.format({"prob": "{:.2f}"}), hide_index=True, width="stretch")
    st.caption("With 15 transitions per student the individual network is noisy; read it as a summary, "
               "not a measurement. Group networks are on the Behavior Networks page.")
