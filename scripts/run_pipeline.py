"""Headless run: score, explain, recommend, and TNA, writing CSVs to outputs/.

    python scripts/run_pipeline.py [--week 8] [--dataset simulated|rukmini] [--skip-shap]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402
from ews import config as C  # noqa: E402
from ews.services.pipeline import EWSService  # noqa: E402
from ews.tna.network import centralities  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, default=C.TRAIN_WEEK)
    ap.add_argument("--dataset", default="simulated")
    ap.add_argument("--skip-shap", action="store_true", help="skip cohort SHAP + recommendations (slow)")
    a = ap.parse_args()

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    svc = EWSService.load(a.dataset)
    scored = svc.scored(a.week)
    scored.to_csv(out / f"scores_week{a.week}.csv", index=False)
    print(f"scores: {len(scored)} students -> outputs/scores_week{a.week}.csv")

    if not a.skip_shap:
        res = svc.shap(a.week)
        res.global_importance().to_csv(out / f"shap_global_week{a.week}.csv", index=False)
        pd.DataFrame(res.risk_values, index=res.index, columns=res.feature_names).to_csv(
            out / f"shap_values_week{a.week}.csv")
        rows = []
        for sid in scored.index[scored["Risk_Tier"] != "Low"]:
            p = svc.plan(sid, a.week)
            for r in p.recommendations:
                rows.append(dict(Student_ID=sid, Risk=p.risk, Tier=p.tier, Pattern=p.pattern, Driver=r.label,
                                 Recommendation=r.problem + " " + r.action,
                                 Delta_partial=r.delta_partial, Delta_full=r.delta_full))
        pd.DataFrame(rows).to_csv(out / f"recommendations_week{a.week}.csv", index=False)
        print(f"recommendations: {len(rows)} rows; counterfactual validity:", svc.counterfactual_validity(a.week))

    group = "True label (simulated only)" if svc.has_labels else "Predicted pattern"
    models = svc.tna_models(C.MAX_WEEK, group)
    for name, m in models.items():
        m.matrix_frame().to_csv(out / f"tna_matrix_{name.replace(' ', '_')}.csv")
        centralities(m).to_csv(out / f"tna_centrality_{name.replace(' ', '_')}.csv")
    print(f"TNA models ({group}): {list(models)} -> outputs/")
