"""Trajectory Tracker: advisor dashboard. Run with:  streamlit run app/Home.py"""
import plotly.express as px
import streamlit as st

from _common import setup, sidebar
from _viz import LABEL_COLORS, TIER_COLORS

setup("Overview")
svc, week = sidebar()

st.title("Trajectory Tracker")
st.caption("Early warning for STEM course retention: who is at risk, why, what to do, and what behaviour pattern sits behind it.")

s = svc.scored(week)
n = len(s)
high, med = (s["Risk_Tier"] == "High").sum(), (s["Risk_Tier"] == "Medium").sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Students", n)
c2.metric("High risk", int(high), f"{high / n:.0%} of cohort", delta_color="off")
c3.metric("Medium risk", int(med))
c4.metric("Mean modeled risk", f"{s['Risk'].mean():.2f}")

left, right = st.columns([1, 1])
with left:
    st.subheader("Risk tiers")
    tiers = s["Risk_Tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).reset_index()
    tiers.columns = ["Tier", "Students"]
    fig = px.bar(tiers, x="Tier", y="Students", color="Tier", color_discrete_map=TIER_COLORS, text="Students")
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Predicted behaviour pattern")
    pat = s["Predicted_Label"].value_counts().reset_index()
    pat.columns = ["Pattern", "Students"]
    fig = px.pie(pat, names="Pattern", values="Students", color="Pattern", color_discrete_map=LABEL_COLORS, hole=0.5)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.subheader("Cohort risk over the term")
hist = svc.risk_history()
agg = hist.assign(High=hist["Risk"] >= 0.5).groupby("Week").agg(mean_risk=("Risk", "mean"), high_share=("High", "mean")).reset_index()
fig = px.line(agg, x="Week", y=["mean_risk", "high_share"], markers=True,
              labels={"value": "", "variable": ""})
fig.for_each_trace(lambda t: t.update(name={"mean_risk": "Mean risk", "high_share": "Share High-risk"}[t.name]))
fig.add_vline(x=8, line_dash="dot", annotation_text="model trained here")
fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 1])
st.plotly_chart(fig, width="stretch")

st.markdown("""
**Where to go next** (left sidebar):
- **Risk Roster**: sortable list of students with risk, pattern and top driver.
- **Student Detail**: why one student is flagged (SHAP), what to do about it, and their behaviour sequence.
- **Global Insights**: which signals drive risk across the whole cohort.
- **Behavior Networks**: transition-network analysis of weekly behaviour states.
- **Model & Notes**: validation metrics, assumptions and caveats.
""")
