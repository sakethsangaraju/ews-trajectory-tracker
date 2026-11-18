# Trajectory Tracker: Project Walkthrough

A guide to the `ews/` folder: what every file does, how to set it up and run it, how to test it, and what the preliminary results are.

All numbers in Section 6 were measured by running the code on the simulated CS101 dataset (seed 42). Because that dataset is synthetic, the results demonstrate that the pipeline works. They are not evidence about real students.

---

## 1. What this project is

The previous student built a calibrated Random Forest that classifies students as **Crisis**, **Drift** or **Normal** from week-8 LMS behaviour. **That model is unchanged.** This codebase adds four layers on top of it:

| Layer | Question it answers | Where it lives |
|---|---|---|
| SHAP explainability | *Why* is this student flagged? Which signals matter across the cohort? | `src/ews/explain/` |
| Recommendation engine | *What should an advisor do*, and how much would the modeled risk change? | `src/ews/recommend/` |
| Streamlit dashboard | A usable advisor-facing interface for all of the above | `app/` |
| Transition Network Analysis (TNA) | *What behavioural pattern* sits behind the risk score? | `src/ews/tna/` |

**Risk** everywhere means `1 − P(Normal)`, using the calibrated probabilities. **Tiers:** High ≥ 0.50, Medium ≥ 0.25, Low below that (editable in `config.py`).

```
CSV data ──► loader ──► feature engineering ──► calibrated Random Forest
                                                      │
                ┌─────────────────────────────────────┼───────────────────────┐
                ▼                                     ▼                       ▼
        SHAP explainer ──► recommendation      risk scores / tiers     TNA (weekly states
        (global + local)       engine                 │                 → networks → stats)
                └──────────────┬──────────────────────┴───────────────────────┘
                               ▼
                    EWSService (one facade)
                               ▼
                    Streamlit dashboard (app/)
```

---

## 2. Setup

**Requirements:** Python 3.10 or newer (built and tested on 3.13), about 1.5 GB of free disk for packages, and VS Code with the Python extension (recommended).

```bash
# 1. Open the unzipped `ews` folder in VS Code, then open its terminal (Ctrl+`)

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows (PowerShell or cmd)

# 3. Install dependencies
pip install -r requirements.txt
pip install -e .                   # lets `import ews` work from anywhere (recommended)

# 4. In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" -> pick the .venv
```

---

## 3. How to run it

### 3.1 Start the dashboard

```bash
streamlit run app/Home.py
```

Your browser opens at `http://localhost:8501`. Alternatively, in VS Code open **Run and Debug** (Ctrl+Shift+D) and pick **Streamlit dashboard**. That version allows breakpoints.

The zip ships with the trained model and the week-8 SHAP cache, so the dashboard should open immediately with no extra steps.

### 3.2 Other commands

| Command | What it does | Time |
|---|---|---|
| `python scripts/train.py` | Retrains the model, prints validation metrics, saves `data/artifacts/ews_model.joblib` | about 3 s |
| `python scripts/precompute.py 8` | Computes cohort SHAP for week 8 and caches it. Accepts several weeks: `4 6 8 12` | about 4 min per week |
| `python scripts/run_pipeline.py --week 8` | Headless run. Writes scores, SHAP values, recommendations and TNA matrices to `outputs/` | about 1 min with a warm cache |
| `python scripts/run_pipeline.py --dataset rukmini --skip-shap` | Scores the Rukmini sheet without the slow SHAP step | seconds |
| `pytest` | Runs the 18 automated tests | about 10 s |

### 3.3 Running with the original dataset

If you can get the original `CS101_Student_Behavior.csv` from the previous student:

1. Put it in `data/` with exactly that name (replacing the generated one).
2. Delete the whole `data/artifacts/` folder, because the cached model and SHAP values belong to the old data.
3. Run `python scripts/train.py`, then `python scripts/precompute.py 8`.

The loader never overwrites an existing CSV.

### 3.4 Manual test checklist

Walk through this once to confirm everything works on your machine.

1. **Home:** four KPI tiles show 200 students, 80 High risk, 0 Medium, and mean risk 0.41.
2. **Risk Roster:** 80 students listed. Tick a row, then click **Open … in Student Detail**.
3. **Student Detail → Why flagged:** the waterfall starts at 0.38 (the cohort average) and ends at the student's risk. The bars add up to the final value.
4. **Student Detail → What to do:** three recommendations with a "risk reduction" figure, plus evidence bullets.
5. **Student Detail → Behavior pattern:** a strip of coloured state tags and a small network.
6. **Global Insights:** on-time assignments, attendance and logins lead the importance chart. Demographics are near zero.
7. **Behavior Networks:** pick Crisis vs Normal. The networks look very different. Check the **Group differences** tab.
8. **Model & Notes:** validation metrics, then click **Evaluate counterfactuals**.
9. **Dataset dropdown (sidebar):** switch to the Rukmini sheet and confirm every page still loads.
10. **Week slider:** move it to 5. A warning about trend features appears, and the pages still work.

---

## 4. File-by-file guide

### 4.1 Top level

| File | What it is |
|---|---|
| `README.md` | Short quick-start (this document is the longer version) |
| `requirements.txt` | Python packages: pandas, numpy, scikit-learn, shap, streamlit (≥1.50), plotly, networkx, scipy, joblib, pytest |
| `pyproject.toml` | Package definition so `pip install -e .` works; also sets pytest's path to `src/` |
| `.gitignore` | Ignores virtual environments, caches, and the large SHAP cache files |
| `.vscode/settings.json` | Enables pytest in VS Code's Testing sidebar and puts `src/` on the Python path |
| `.vscode/launch.json` | One-click Run/Debug entries: Streamlit dashboard, Train model, Run full pipeline, Current file |

### 4.2 `data/`

| File | What it is |
|---|---|
| `CS101_Student_Behavior.csv` | Simulated dataset: 200 students × 16 weeks (30 Crisis, 50 Drift, 120 Normal). Regenerated from the original generator with seed 42 |
| `rukmini_sheet1.csv` | The 100-student sheet from Dr. Avadhanam. It has no true labels. The old model's predictions are kept as `Prev_*` columns for reference |
| `artifacts/ews_model.joblib` | The trained, saved model plus reference data used by the explainers |
| `artifacts/shap_simulated_w8_*.joblib` | Cached cohort-wide SHAP values for week 8. The filename hash changes if the data or settings change |

### 4.3 `src/ews/` (the library)

| File | What it does |
|---|---|
| `config.py` | **Every tunable setting in one place:** paths, model hyperparameters, feature lists, risk thresholds, SHAP cost settings, recommendation settings, TNA state thresholds. Start here when you want to change behaviour |
| `data/simulate.py` | Faithful port of the original data generator. Uses a private seeded random generator, so the output is deterministic |
| `data/loader.py` | The **adapter layer**: parses the stringified lists in the CSV, normalises column names, fills missing labels with "Unknown". This is the file to replace or extend when Canvas data arrives |
| `features/engineering.py` | Verbatim port of `engineer_weekly_features`: 5 means, 4 trends and the 3 demographic columns. Original quirks are preserved on purpose (see Section 7) |
| `model/train.py` | The prediction model: one-hot encoding → Random Forest (300 trees, seed 42) → sigmoid calibration (3-fold). Does the 80/20 validation split, refits on all data, saves and loads the model. Also stores the "on-track" reference values used by recommendations |
| `explain/feature_groups.py` | Plain-English feature names, behaviour families (Attendance, LMS engagement, Submissions, Performance, Demographics), the rule that demographics are never actionable, and display formatting |
| `explain/shap_explainer.py` | SHAP on the full calibrated model. Returns a `ShapResult` with per-student contributions, global importance, per-class importance and long-format data for plots |
| `recommend/templates.py` | The advisor-facing wording: one problem statement and one suggested action per actionable feature |
| `recommend/counterfactual.py` | The recommendation engine. Picks the top SHAP drivers, re-scores the real model with each moved 50% and 100% toward the on-track level, and reports the risk change per driver and combined |
| `recommend/signals.py` | Evidence facts read from raw weekly records, such as "8 consecutive late or missing assignments". Display only; they do not affect any numbers |
| `recommend/legacy_rules.py` | The original label-based recommendation rules, kept for side-by-side comparison |
| `tna/sequences.py` | Converts each week into one of six behaviour states (Engaged, Steady, Quiet, Late, Missed, Struggling) using simple rules on logins, submission status and quiz grade |
| `tna/network.py` | Builds transition-count and probability matrices, per-group models, centrality (strength, betweenness, inertia), density, communities and modularity |
| `tna/compare.py` | Group difference networks with an edge-wise permutation test (Benjamini–Hochberg corrected), plus a similarity score between one student and each group |
| `services/pipeline.py` | **`EWSService`: the single entry point** for scoring, SHAP, recommendations, TNA and evaluation, with memory and disk caching. The dashboard only talks to this. A future FastAPI layer would wrap it too |

### 4.4 `app/` (the Streamlit dashboard)

| File | What it does |
|---|---|
| `Home.py` | Overview: KPI tiles, risk tier chart, predicted-pattern chart, cohort risk over the term |
| `_common.py` | Shared helpers: path setup, cached service loading, sidebar (dataset and week controls), risk badge, on-demand SHAP button |
| `_viz.py` | All Plotly figures: SHAP waterfall, importance bars, beeswarm, dependence plot, risk trajectory, network diagrams, difference network, sequence plot, heatmap |
| `pages/1_Risk_Roster.py` | Filterable, sortable roster with risk bars, class probabilities, change since last week, top SHAP driver and CSV download |
| `pages/2_Student_Detail.py` | Four tabs: **Why flagged** (waterfall), **What to do** (recommendations and evidence), **Trajectory** (risk and weekly logins/attendance over time), **Behavior pattern** (state strip, personal network, similarity to group networks) |
| `pages/3_Global_Insights.py` | Cohort-wide SHAP: importance, behaviour families, per-class importance, distribution of effects, dependence plots, fairness sanity check |
| `pages/4_Behavior_Networks.py` | TNA: group networks and heatmaps, structure metrics, difference network with significance tests, sequence plot of all students |
| `pages/5_Model_and_Notes.py` | Validation metrics, confusion matrix, counterfactual evaluation button, and a written list of caveats |

### 4.5 `scripts/`

| File | What it does |
|---|---|
| `train.py` | Command-line training (Section 3.2) |
| `precompute.py` | Warms the SHAP cache for chosen weeks |
| `run_pipeline.py` | Headless end-to-end run that writes CSV outputs to `outputs/`, useful for tables in the paper |

### 4.6 `tests/` (18 tests)

| File | What it checks |
|---|---|
| `conftest.py` | Shared fixtures: generates data, trains one model for the whole test session |
| `test_data_features.py` | Simulator is deterministic and correctly shaped; a hand-built student gets the exact expected feature values; trends are 0 before week 8 (original behaviour) |
| `test_model.py` | Model recipe matches the original (300 trees, seed 42, sigmoid, 3-fold); probabilities sum to 1; accuracy ≥ 95% |
| `test_explain_recommend.py` | **SHAP additivity** (base + contributions = displayed risk, within 1e-6); demographics grouped as single features; recommendation effects equal a manual re-scoring; Low-risk students get no interventions; demographics are never recommended |
| `test_tna.py` | State rules; networks have valid probabilities; the permutation test finds real group differences and does **not** find them when labels are shuffled |

---

## 5. How the main methods work (brief)

**SHAP.** The model is a calibrated ensemble, which SHAP's tree explainer cannot take directly, and a tree-only explanation would describe the uncalibrated forest rather than the score on screen. The code instead runs SHAP's permutation explainer on the model's full probability output over the 12 original inputs. Two consequences: the bars in each waterfall add up *exactly* to the displayed risk, and Gender/Ethnicity/Scholarship appear as one feature each instead of one-hot fragments. The cost is speed: about 1 second per student, hence the disk cache.

**Recommendations.** For each flagged student the engine takes the actionable (non-demographic) features that SHAP says push risk up and that sit below the on-track reference (median of Normal students). For the top three, it re-scores the real model with that feature moved halfway and all the way to the reference, and reports the change. A combined effect for all three together is also reported.

**TNA.** Because the simulated data has weekly aggregates rather than click events, each week is one state. Transitions between consecutive weeks form a weighted directed network per group. The code in `network.py` and `compare.py` takes any `{student_id: [states]}` mapping, so real Canvas event sequences can be dropped in later.

---

## 6. Preliminary results

All results are for the simulated CS101 data at week 8 unless stated otherwise.

### 6.1 Model (unchanged)

| Metric | Value |
|---|---|
| Validation accuracy / macro precision / recall / F1 | 1.000 for all (40 held-out students) |
| Confusion matrix (Crisis, Drift, Normal) | Perfect: 6, 10, 24 correct, 0 errors |
| Agreement with true labels over all 200 students | 100% at weeks 6, 8, 12, 16; 98% at week 4 |
| Mean risk by true label | Crisis 0.966, Drift 0.965, Normal 0.035 |
| Risk tiers | 80 High (all Crisis and Drift), 0 Medium, 120 Low (all Normal) |

The perfect scores are expected, not a success claim: the generator draws each class from non-overlapping ranges (for example Normal attendance is always 2). The notes in the app and the project planning summary already flag this.

### 6.2 SHAP

Cohort average risk (SHAP base value): **0.384**. Mean absolute SHAP per feature:

| Rank | Feature | Mean \|SHAP\| | Family |
|---|---|---|---|
| 1 | On-time assignments | 0.153 | Submissions |
| 2 | Average attendance | 0.122 | Attendance |
| 3 | Average weekly logins | 0.114 | LMS engagement |
| 4 | Average quiz grade | 0.025 | Performance |
| 5 | Attendance trend | 0.011 | Attendance |
| 6 | Average project grade | 0.009 | Performance |
| 7–9 | Login trend, on-time trend, quiz trend | 0.004, 0.004, 0.001 | various |
| 10–12 | Gender, Ethnicity, Scholarship | ≤ 0.001 each | Demographics |

By family: Submissions 0.157, Attendance 0.133, LMS engagement 0.119, Performance 0.035, **Demographics 0.002 (about 0.4% of total attribution)**.

What this shows:
- Three behaviours (submissions, attendance, logins) carry about 95% of the attribution, which matches how the generator separates classes.
- Demographics contribute almost nothing, the expected result because labels were assigned independently of demographics. This is a useful sanity check on the explainer.
- The trend features are close to irrelevant. Notably, Drift students' quiz and assignment grades do not actually decline in the generator (only logins do), so `Trend_Quiz` carries no signal.
- Per class: on-time assignments, attendance and logins separate Drift and Normal most; project grade matters most for Crisis (0.055).
- Additivity was verified to about 1e-15 for the full cohort and by an automated test.

### 6.3 Recommendation engine (80 High-risk students)

| Result | Value |
|---|---|
| Students given recommendations | 80 of 80 (3 each) |
| Most frequent top-ranked driver | On-time assignments (63 students), logins (9), attendance (8) |
| Mean risk reduction, drivers improved **50%** of the way | 0.10 |
| Mean risk reduction, drivers at the **on-track level** | 0.88 |
| High-risk students leaving the High tier, 50% improvement | **0%** |
| High-risk students leaving the High tier, on-track level | **100%** |
| Per-driver effects judged "small" | 0% |

Example (a Crisis student, S007, risk 0.97): "Only 0% of assignments were on time (on-track students: 100%). Send deadline outreach… reaching the on-track level could lower risk by about 0.21." Supporting evidence: 8 consecutive late or missing assignments, no attendance in 5 of 8 weeks, 8 quiz grades of D or below.

How to read this: the 0% / 100% split is an artefact of the data. With almost perfectly separable classes, the model behaves like a switch, so partial improvement rarely changes the score and a full move flips it. On real data, expect smooth, smaller effects. These are model-based what-ifs, not evidence that an intervention works.

### 6.4 Behaviour networks (TNA)

Sequences use all 16 weeks, grouped by true label.

| Group | Students | Edges (non-loop, ≥0.05) | Density | Dominant pattern |
|---|---|---|---|---|
| Crisis | 30 | 2 | 0.07 | Alternating **Late ↔ Missed** (about 50% each way). Never reaches Engaged or Steady |
| Drift | 50 | 8 | 0.27 | **Steady** with frequent slips to **Late** (Steady→Late 0.30, Late→Steady 0.43) |
| Normal | 120 | 2 | 0.07 | **Engaged** (stays Engaged with probability 0.83), occasionally dipping to Steady and returning (Steady→Engaged 0.85) |

Permutation tests (500 permutations, BH-adjusted at 0.05): Crisis vs Normal 8 of 8 testable edges significant; Crisis vs Drift 15 of 15; Drift vs Normal 12 significant. On shuffled labels (a unit test) at most one edge comes out significant, so the test is not producing differences by itself.

Read this with care: the differences are significant because the generator wrote them in. This validates the method end to end but is not a behavioural finding. The group networks are also fairly sparse because each student has only one state per week.

### 6.4a Over the term and on the Rukmini sheet

- **Cohort risk by week:** mean risk goes 0.382 (week 4) → 0.402 (week 6) → 0.407 (week 8 onward, flat). The share of High-risk students goes 38% → 40% and then stays at 40%. The week-over-week trend charts are therefore almost flat on this data.
- **Week 4:** 76 students are High risk (4 true Crisis/Drift students are missed) and agreement with true labels is 98%. Trend features are 0 here.
- **Rukmini sheet (100 students, no true labels):** the model predicts 70 Drift and 30 Crisis, with **all 100 in the High tier**. This sheet has no Normal-like students. Its labels agree with the previous student's saved predictions for 90% of students (differences are explained in Section 7, item 1).

### 6.5 Engineering checks

- 18 of 18 automated tests pass (about 10 s).
- All six dashboard pages ran without errors headlessly on the simulated and Rukmini datasets, and from a clean copy with no saved model or cache.
- Page screenshots were inspected: the waterfall, importance charts, roster and networks render as intended.

---

## 7. Known limitations and things to watch

1. **The data may not match the original student's.** I regenerated the CSV from their script and seed. My model's probabilities differ from the earlier Rukmini-sheet scores by up to 0.27 (90% label agreement), so the datasets are probably not identical. If you get the original CSV, follow Section 3.3.
2. **Risk is nearly binary** (about 0.03 versus 0.97), so the roster separates two groups instead of ranking within them. Crisis versus Drift is read from the class probabilities, and the roster sorts by rounded risk and then P(Crisis).
3. **One model, many weeks.** The model is trained at week 8. Before week 8, trend features become 0 (the original code's behaviour, preserved), and after week 8 the trend window changes meaning. The app shows a warning. A cleaner option for the paper is to retrain per cutoff.
4. **Original code quirks kept on purpose:** `Avg_Project_Grade` always uses all four projects regardless of the week (a mild time leak).
5. **Counterfactuals are model-based, not causal.** Features are changed one group at a time while others stay fixed, which can create profiles that do not occur in the data.
6. **Demographics are model inputs.** Their influence is about zero here, but with real data they would need a fairness audit by group, and possibly removal.
7. **TNA states come from weekly aggregates.** Real click-stream data would give richer, denser networks. State rules and thresholds live in `config.py` and `tna/sequences.py`.
8. **First-time SHAP for a new week takes minutes.** Only week 8 is cached in the zip. Run `scripts/precompute.py` for other weeks, or click the compute button in the app.
9. **SHAP precision.** The permutation explainer uses sampling (360 evaluations per student), so contributions are exact-additive but carry small sampling noise. Raise `SHAP_MAX_EVALS` in `config.py` for tighter estimates at a higher cost.

---

## 8. Suggested next steps

- **For the paper:** report SHAP stability across seeds, the counterfactual validity table (6.3), and the TNA permutation tests, each labelled as a method demonstration on simulated data.
- **Make the simulation less trivial** (overlapping class ranges, noise, drift that also lowers grades). Results will then be more informative.
- **Per-week models** for weeks 4, 6 and 8, as in the project plan.
- **Advisor evaluation** of the dashboard (the CHI angle): the recommendation wording and the "what to do" tab are the main things to test with users.
- **Canvas data:** replace `data/loader.py`, `features/engineering.py`, the state rules in `tna/sequences.py`, and the wording in `recommend/templates.py`. The rest should need little or no change. Remember IRB and FERPA requirements.
- **Optional FastAPI layer** that wraps `EWSService`, using the endpoints in your plan (`/students/at-risk`, `/students/{id}/explain`).

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'ews'` | Run `pip install -e .` from the `ews` folder, or set `PYTHONPATH` to the `src` folder. VS Code's terminal already does this through `.vscode/settings.json` |
| `streamlit: command not found` | Activate the virtual environment, or use `python -m streamlit run app/Home.py` |
| Warning about `use_container_width` | You have an older Streamlit. Run `pip install -U "streamlit>=1.50"` |
| The page says it needs SHAP for a new week | Click the compute button (about 4 minutes once), or run `python scripts/precompute.py <week>` |
| Numbers look stale after changing data or settings | Delete `data/artifacts/` and rerun `python scripts/train.py` |
| Port already in use | `streamlit run app/Home.py --server.port 8502` |
| `pytest` collects nothing in VS Code | Check the interpreter selection, then reload the Testing sidebar |
