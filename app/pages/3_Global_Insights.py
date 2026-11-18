import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from _common import ensure_cohort_shap, setup, sidebar  # noqa: E402
from _viz import LABEL_COLORS, beeswarm, dependence, importance_bar  # noqa: E402
from ews.explain.feature_groups import FEATURE_LABELS  # noqa: E402

setup("Global Insights", "🌐")
svc, week = sidebar()

st.title("Global insights")
st.caption(f"Which signals move modeled risk across the whole cohort (data through week {week}).")

if not ensure_cohort_shap(svc, week, "Global insights"):
    st.stop()

res = svc.shap(week)
imp = res.global_importance()

t1, t2, t3 = st.tabs(["Feature importance", "Distribution of effects", "Feature dependence"])

with t1:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Mean |SHAP| per feature")
        st.plotly_chart(importance_bar(imp), width="stretch")
    with c2:
        st.subheader("By behaviour family")
        fam = res.family_importance()
        fig = px.bar(fam, x="mean_abs_shap", y="family", orientation="h", color_discrete_sequence=["#3a6ea5"])
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Summed mean |SHAP|", yaxis_title="")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    demo = imp[imp["family"] == "Demographics"]["mean_abs_shap"].sum()
    st.info(f"Sanity check: demographic features contribute {demo / imp['mean_abs_shap'].sum():.1%} of total attribution. "
            "In this simulated data labels are random with respect to demographics, so this should be near zero. "
            "With real data it is the first number to audit for fairness.", icon="✅")
    st.subheader("Which classes does each feature separate?")
    pc = res.per_class_importance().loc[[FEATURE_LABELS[f] for f in imp["feature"]]]
    fig = px.imshow(pc.round(3), text_auto=True, color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

with t2:
    st.subheader("How feature values push individual students' risk")
    order = list(imp["label"].head(10))
    st.plotly_chart(beeswarm(res.long_frame(), order), width="stretch")
    st.caption("Each dot is a student. Right of zero raises that student's risk. Hover for ID and value.")

with t3:
    num = [f for f in imp["feature"] if f in res.feature_names and f not in ("Gender", "Ethnicity", "Scholarship")]
    feat = st.selectbox("Feature", num, format_func=lambda f: FEATURE_LABELS[f])
    colors = svc.scored(week)["Predicted_Label"]
    st.plotly_chart(dependence(res, feat, colors), width="stretch")
    st.caption("Colour = predicted pattern. Sharp steps instead of smooth slopes reflect how cleanly "
               "the simulated classes are separated.")

st.download_button("Download global importance (CSV)", imp.to_csv(index=False), file_name=f"shap_global_week{week}.csv")
