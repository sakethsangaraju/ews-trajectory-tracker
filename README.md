# Trajectory Tracker: EWS extension

An advisor-facing early-warning prototype built **on top of** the previous student's calibrated Random Forest
(unchanged). It adds four layers:

| Layer | Where | What it does |
|---|---|---|
| SHAP explainability | `src/ews/explain/` | Global importance + per-student waterfalls that add up *exactly* to the displayed risk |
| Recommendation engine | `src/ews/recommend/` | Top actionable SHAP drivers -> plain-language actions with a model-based "what if" risk change |
| Streamlit dashboard | `app/` | Roster, student detail, global insights, behavior networks, model notes |
| TNA | `src/ews/tna/` | Transition networks of weekly behaviour states, centralities, group difference tests |

Everything runs on the **simulated CS101 dataset** (200 students, 16 weeks, Crisis / Drift / Normal).

## Quick start (VS Code)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                         # optional; VS Code settings already set PYTHONPATH

python scripts/train.py            # trains + saves the model (about 3 s)
python scripts/precompute.py 8     # one-time SHAP cache for week 8 (about 3-4 min)
streamlit run app/Home.py          # dashboard
pytest                             # 18 tests
```

Open the folder in VS Code and use **Run and Debug**: "Streamlit dashboard", "Train model", "Run full pipeline".
Testing is pre-configured (Testing sidebar -> pytest).

`python scripts/run_pipeline.py --week 8` writes scores, SHAP values, recommendations and TNA matrices to `outputs/`.

## Data

`data/CS101_Student_Behavior.csv` is regenerated from the original generator (seed 42) if it is missing.
**If you have the original CSV from the previous student, drop it in `data/` under that name** and delete
`data/artifacts/` so the model and SHAP caches rebuild. An existing file is never overwritten.
`data/rukmini_sheet1.csv` is the unlabeled sheet; select it in the sidebar to score it with the same model.

## Layout

```
src/ews/
  config.py            paths, thresholds, feature lists (all tunables)
  data/                simulate.py (original generator), loader.py (schema adapter)
  features/            engineering.py (verbatim port of engineer_weekly_features)
  model/               train.py (same RF + calibration recipe), save/load
  explain/             shap_explainer.py, feature_groups.py
  recommend/           counterfactual.py, templates.py, signals.py, legacy_rules.py
  tna/                 sequences.py, network.py, compare.py
  services/pipeline.py EWSService: the one facade the UI calls (a FastAPI wrapper would call this too)
app/                   Home.py + pages/ (Streamlit), _viz.py (plotly figures), _common.py
scripts/               train.py, precompute.py, run_pipeline.py
tests/                 data, features, model, SHAP additivity, recommendations, TNA
```

## How the pieces work

**Risk** = `1 - P(Normal)` from the calibrated probabilities. Tiers: High >= 0.50, Medium >= 0.25 (`config.py`).

**SHAP.** `CalibratedClassifierCV` cannot go into `TreeExplainer`, and a tree-only explanation would explain the
uncalibrated forest rather than the score on screen. So `PermutationExplainer` runs on the model's full
`predict_proba` over the 12 original inputs. Contributions are exact-additive (tested), and gender / ethnicity /
scholarship are single features instead of one-hot columns. Cost is about 1 s per student, so cohort SHAP is
cached on disk (`data/artifacts/shap_*.joblib`); single-student explanations are on demand.

**Recommendations.** For each student: take actionable (non-demographic) features that SHAP says raise risk and
that sit below the on-track reference (median of Normal students) -> top 3 -> re-score the real model with each
feature moved 50% and 100% of the way -> report the risk change, plus the combined effect. Evidence bullets
("8 consecutive late or missing assignments") come from the raw weekly records and never change the numbers.
The old label-based rule is kept in `legacy_rules.py` and shown for comparison.

**TNA.** Each week becomes one of six states (Engaged, Steady, Quiet, Late, Missed, Struggling; rules in
`tna/sequences.py`). Group networks, centralities, density, communities and an edge-wise permutation test
(Benjamini-Hochberg) are implemented in numpy / networkx. `network.py` and `compare.py` accept any
`{student_id: [states]}` mapping, so real Canvas event sequences can replace the weekly states later.

## Known limitations (also shown in the app)

- Simulated classes use non-overlapping ranges, so accuracy is 100% and SHAP / counterfactuals look sharper than real data would.
- Calibrated risk is nearly binary (about 0.03 vs 0.97). Partial improvements often change nothing; reaching the on-track level flips the model.
- One week-8 model scores every week. Before week 8, trend features are 0 (original behaviour, preserved); after week 8 the windows differ from training.
- `Avg_Project_Grade` uses all 4 projects regardless of the week (original behaviour, preserved).
- Counterfactuals are model what-ifs, not causal claims; features are changed one group at a time.
- TNA states come from weekly aggregates; grouping by label is partly circular on simulated data.

## Swapping in Canvas data later

Change `data/loader.py` (columns -> canonical frame), `features/engineering.py` (feature set), `tna/sequences.py`
(event -> state rules) and the templates in `recommend/templates.py`. SHAP, the recommendation engine, the TNA
statistics and the dashboard read feature names from `config.py` and `feature_groups.py`.
