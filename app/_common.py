"""Shared Streamlit helpers: path bootstrap, cached service, sidebar, styling."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

from ews import config as C  # noqa: E402
from ews.services.pipeline import DATASETS, EWSService  # noqa: E402

DATASET_LABELS = {"simulated": "Simulated CS101 (200 students, labeled)",
                  "rukmini": "Rukmini test sheet (100 students, unlabeled)"}


@st.cache_resource(show_spinner="Loading data and model…")
def load_service(dataset: str) -> EWSService:
    return EWSService.load(dataset)


def setup(title: str, icon: str = "🎓"):
    st.set_page_config(page_title=f"{title} · Trajectory Tracker", page_icon=icon, layout="wide")


def sidebar(show_week: bool = True):
    """Render shared controls, return (service, week)."""
    st.sidebar.markdown("### Trajectory Tracker")
    keys = list(DATASETS)
    ds = st.sidebar.selectbox("Dataset", keys, index=keys.index(st.session_state.get("dataset", "simulated")),
                              format_func=DATASET_LABELS.get, key="dataset_widget")
    st.session_state["dataset"] = ds
    svc = load_service(ds)
    week = st.session_state.get("week", C.TRAIN_WEEK)
    if show_week:
        week = st.sidebar.slider("Data through week", C.MIN_WEEK, C.MAX_WEEK, week, key="week_widget",
                                 help="Features are computed from weeks 1..N. The model was trained at week 8.")
        st.session_state["week"] = week
        warn = svc.trend_warning(week)
        if warn:
            st.sidebar.warning(warn, icon="⚠️")
    st.sidebar.caption("Prototype on simulated data. Risk = 1 − P(Normal) from the calibrated Random Forest.")
    return svc, week


def tier_badge(tier: str) -> str:
    color = {"High": "#d1495b", "Medium": "#e0a030", "Low": "#2a9d8f"}[tier]
    return (f"<span style='background:{color};color:white;padding:3px 12px;border-radius:12px;"
            f"font-weight:600'>{tier} risk</span>")


def ensure_cohort_shap(svc: EWSService, week: int, why: str) -> bool:
    """Compute cohort SHAP on demand. Returns True when available."""
    if svc.has_cohort_shap(week):
        return True
    st.info(f"{why} needs cohort-wide SHAP values for week {week}. This takes about "
            f"{max(1, round(len(svc.df) * 1.0 / 60))} minute(s) once, then is cached on disk. "
            f"You can also run `python scripts/precompute.py {week}`.")
    if st.button(f"Compute SHAP for week {week}", type="primary", key=f"calc_{week}"):
        with st.spinner("Computing SHAP values for every student…"):
            svc.shap(week)
        st.rerun()
    return False
