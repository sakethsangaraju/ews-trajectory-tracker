import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from _common import setup, sidebar  # noqa: E402
from ews.explain.feature_groups import pretty  # noqa: E402

setup("Risk Roster", "📋")
svc, week = sidebar()

st.title("Risk roster")
st.caption(f"Data through week {week}. Sorted by modeled risk. Select a row, then open Student Detail.")

with_drivers = svc.has_cohort_shap(week)
df = svc.roster(week, with_drivers=with_drivers)

f1, f2, f3 = st.columns([2, 2, 2])
tiers = f1.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High", "Medium"])
patterns = f2.multiselect("Predicted pattern", sorted(df["Predicted_Label"].unique()),
                          default=sorted(df["Predicted_Label"].unique()))
query = f3.text_input("Find student ID", placeholder="e.g. S014")

view = df[df["Risk_Tier"].isin(tiers) & df["Predicted_Label"].isin(patterns)]
if query:
    view = view[view["Student_ID"].str.contains(query, case=False)]

if not with_drivers:
    st.info("Top-driver column appears once cohort SHAP is computed for this week "
            "(Global Insights page, or `python scripts/precompute.py`).", icon="ℹ️")

cols = ["Student_ID", "Risk_Tier", "Risk", "Risk_Change_vs_Prev_Week", "Predicted_Label",
        "Prob_Crisis", "Prob_Drift", "Prob_Normal"]
if with_drivers:
    view = view.assign(Top_Driver=view["Top_Driver"].map(pretty))
    cols.append("Top_Driver")
if svc.has_labels:
    cols.append("Label")

table = view[cols].reset_index(drop=True)
event = st.dataframe(
    table, width="stretch", height=520, hide_index=True,
    on_select="rerun", selection_mode="single-row",
    column_config={
        "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="%.2f"),
        "Risk_Change_vs_Prev_Week": st.column_config.NumberColumn("Δ vs prev week", format="%+.3f"),
        "Prob_Crisis": st.column_config.NumberColumn("P(Crisis)", format="%.2f"),
        "Prob_Drift": st.column_config.NumberColumn("P(Drift)", format="%.2f"),
        "Prob_Normal": st.column_config.NumberColumn("P(Normal)", format="%.2f"),
        "Risk_Tier": "Tier", "Predicted_Label": "Pattern", "Top_Driver": "Top driver",
        "Label": "True label (sim.)",
    })

sel = event.selection.rows
if sel:
    sid = table.loc[sel[0], "Student_ID"]
    st.session_state["student_id"] = sid
    if st.button(f"Open {sid} in Student Detail →", type="primary"):
        st.switch_page("pages/2_Student_Detail.py")

st.download_button("Download roster (CSV)", table.to_csv(index=False), file_name=f"roster_week{week}.csv")
st.caption(f"{len(table)} of {len(df)} students shown.")
