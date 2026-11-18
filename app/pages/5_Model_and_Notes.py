import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from _common import setup, sidebar  # noqa: E402
from ews import config as C  # noqa: E402

setup("Model & Notes", "🧪")
svc, week = sidebar()
m = svc.bundle.metrics

st.title("Model and notes")

st.subheader("Prediction model (unchanged from the previous student)")
st.markdown(f"""
Calibrated Random Forest (`{C.N_ESTIMATORS}` trees, seed `{C.RANDOM_STATE}`, sigmoid calibration, `cv={C.CALIBRATION_CV}`)
trained on **week-{svc.bundle.train_week}** features: 5 behaviour means, 4 trends, and one-hot gender, ethnicity and scholarship.
Classes: {", ".join(svc.bundle.classes)}. **Risk** shown throughout is `1 − P(Normal)`.
""")
c = st.columns(4)
c[0].metric("Validation accuracy", f"{m['accuracy']:.3f}")
c[1].metric("Macro precision", f"{m['precision_macro']:.3f}")
c[2].metric("Macro recall", f"{m['recall_macro']:.3f}")
c[3].metric("Macro F1", f"{m['f1_macro']:.3f}")
cm = pd.DataFrame(m["confusion_matrix"], index=[f"true {x}" for x in m["classes"]], columns=[f"pred {x}" for x in m["classes"]])
fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues")
fig.update_layout(height=280, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width="stretch")
st.caption(f"Held-out 20% split (n={m['n_val']}). Perfect scores are expected here: the simulated classes occupy "
           "non-overlapping value ranges, so this validates the pipeline, not real-world accuracy.")

st.subheader("Do recommendations work (in the model)?")
if svc.has_cohort_shap(week):
    if st.button("Evaluate counterfactuals for High-risk students", type="primary"):
        with st.spinner("Re-scoring each High-risk student…"):
            v = svc.counterfactual_validity(week)
        if v.get("n_high"):
            x = st.columns(4)
            x[0].metric("High-risk students", v["n_high"])
            x[1].metric("Leave High tier (partial)", f"{v['flip_partial']:.0%}")
            x[2].metric("Leave High tier (on-track)", f"{v['flip_full']:.0%}")
            x[3].metric("Mean risk drop (on-track)", f"{v['mean_reduction_full']:.2f}")
            st.caption("Share of High-risk students whose modeled risk falls below the High threshold if their top "
                       "SHAP drivers move 50% / 100% of the way to the on-track median. A model property, not evidence an intervention works.")
else:
    st.caption("Compute cohort SHAP for this week (Global Insights) to enable this check.")

st.subheader("Read this before using the numbers")
st.markdown("""
- **Simulated data.** Each class is drawn from its own range (for example Normal attendance is always 2), so classification is trivial and
  SHAP and counterfactuals will look sharper than they would on real data. Findings are a method demonstration.
- **Risk is nearly binary.** Calibrated risk sits near 0.03 for Normal and near 0.97 for Crisis and Drift, so the roster separates two
  groups more than it ranks within them. Crisis versus Drift is read from the class probabilities.
- **One model, many weeks.** The model is trained at week 8. Before week 8 the trend features are 0 (inherited behaviour of the original
  feature code), so early scores lean on fewer signals. After week 8 the model sees windows it was not trained on.
- **Counterfactuals are what-ifs, not causal claims.** One feature changes while the rest stay fixed, which can create profiles the data
  never contains. Effects of single features are often small because the forest relies on several signals together; the combined effect is the better guide.
- **Demographics are model inputs.** Their SHAP share should be near zero here. With real data, audit by group (and consider removing them).
- **Behavior networks use weekly states, not click events.** See that page for the circularity caveat.
- **Real Canvas data** will likely bring a different label (enrollment status) and different features. Only `ews/data/loader.py`, the feature
  module and the state definitions in `ews/tna/sequences.py` should need to change.
""")
