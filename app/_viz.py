"""Plotly figure builders used by the Streamlit pages."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ews import config as C
from ews.explain.feature_groups import FEATURE_LABELS, format_value
from ews.tna.sequences import STATE_DESCRIPTIONS

TIER_COLORS = {"High": "#d1495b", "Medium": "#e0a030", "Low": "#2a9d8f"}
LABEL_COLORS = {"Crisis": "#c44536", "Drift": "#e09f3e", "Normal": "#2a9d8f", "Unknown": "#8d99ae"}
STATE_COLORS = {"Engaged": "#2a9d8f", "Steady": "#8ab17d", "Quiet": "#b8c0cc",
                "Late": "#e9c46a", "Missed": "#c44536", "Struggling": "#9b5de5"}
UP, DOWN = "#d1495b", "#2a9d8f"


def risk_waterfall(frame: pd.DataFrame, base: float, risk: float, top_n: int = 8) -> go.Figure:
    top = frame.head(top_n)
    rest = frame.iloc[top_n:]["shap"].sum()
    names = ["Expected risk (cohort)"] + [f"{r.label} = {format_value(r.feature, r.value)}"
                                          for r in top.itertuples()]
    vals = [base] + list(top["shap"])
    measure = ["absolute"] + ["relative"] * len(top)
    if len(frame) > top_n:
        names.append(f"{len(frame) - top_n} other features")
        vals.append(rest)
        measure.append("relative")
    names.append("This student's risk")
    vals.append(risk)
    measure.append("total")
    fig = go.Figure(go.Waterfall(
        orientation="h", y=names, x=vals, measure=measure,
        text=[f"{v:+.3f}" if m == "relative" else f"{v:.2f}" for v, m in zip(vals, measure)],
        textposition="outside",
        increasing={"marker": {"color": UP}}, decreasing={"marker": {"color": DOWN}},
        totals={"marker": {"color": "#4a5568"}}, connector={"line": {"color": "#999", "width": 1}},
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Modeled risk = 1 − P(Normal)", range=[min(0, min(np.cumsum(vals[:-1]))) - 0.1, 1.15])
    fig.update_layout(height=60 + 38 * len(names), margin=dict(l=10, r=30, t=10, b=40), showlegend=False)
    return fig


def importance_bar(imp: pd.DataFrame, top_n: int = 12) -> go.Figure:
    d = imp.head(top_n).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["mean_abs_shap"], y=d["label"], orientation="h",
                           marker_color="#3a6ea5", text=d["mean_abs_shap"].round(3), textposition="outside"))
    fig.update_layout(height=60 + 30 * len(d), margin=dict(l=10, r=30, t=10, b=40),
                      xaxis_title="Mean |SHAP| (effect on risk)")
    return fig


def beeswarm(long: pd.DataFrame, order: list, seed: int = 0) -> go.Figure:
    rng = np.random.default_rng(seed)
    fig = go.Figure()
    for k, lab in enumerate(order[::-1]):
        d = long[long["label"] == lab]
        vals = pd.to_numeric(d["value"], errors="coerce")
        if vals.notna().all() and vals.nunique() > 1:
            rank = (vals.rank(pct=True)).to_numpy()
            color, scale = rank, "RdBu_r"
        else:
            color, scale = "#9aa5b1", None
        fig.add_trace(go.Scatter(
            x=d["shap"], y=k + rng.uniform(-0.28, 0.28, len(d)), mode="markers",
            marker=dict(size=6, opacity=0.75, color=color,
                        **({"colorscale": scale, "cmin": 0, "cmax": 1} if scale else {})),
            text=[f"{s}: {v}" for s, v in zip(d["Student_ID"], d["value"])],
            hovertemplate="%{text}<br>SHAP %{x:.3f}<extra></extra>", showlegend=False))
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(order))), ticktext=order[::-1])
    fig.add_vline(x=0, line_color="#888", line_width=1)
    fig.update_layout(height=60 + 34 * len(order), margin=dict(l=10, r=10, t=10, b=40),
                      xaxis_title="SHAP value (right = raises risk). Colour: low (blue) to high (red) feature value")
    return fig


def dependence(res, feature: str, color_labels: pd.Series) -> go.Figure:
    j = res.feature_names.index(feature)
    x = res.data[feature]
    fig = go.Figure()
    for lab in sorted(color_labels.dropna().unique()):
        m = (color_labels == lab).reindex(res.index).fillna(False).to_numpy()
        fig.add_trace(go.Scatter(x=x[m], y=res.risk_values[m, j], mode="markers", name=str(lab),
                                 marker=dict(color=LABEL_COLORS.get(lab, "#888"), size=7, opacity=0.8),
                                 text=res.index[m], hovertemplate="%{text}<br>value %{x}<br>SHAP %{y:.3f}<extra></extra>"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=40),
                      xaxis_title=FEATURE_LABELS[feature], yaxis_title="SHAP (effect on risk)")
    return fig


def risk_trajectory(hist: pd.DataFrame, student_id: str) -> go.Figure:
    cohort = hist.groupby("Week")["Risk"].agg(["median", lambda s: s.quantile(.1), lambda s: s.quantile(.9)])
    cohort.columns = ["median", "p10", "p90"]
    s = hist[hist["Student_ID"] == student_id].sort_values("Week")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cohort.index, y=cohort["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cohort.index, y=cohort["p10"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(120,130,150,0.18)", name="Cohort 10–90%"))
    fig.add_trace(go.Scatter(x=cohort.index, y=cohort["median"], line=dict(color="#8d99ae", dash="dot"), name="Cohort median"))
    fig.add_trace(go.Scatter(x=s["Week"], y=s["Risk"], mode="lines+markers", line=dict(color="#3a6ea5", width=3), name=student_id))
    fig.add_hline(y=C.RISK_HIGH, line_dash="dash", line_color=TIER_COLORS["High"], annotation_text="High")
    fig.add_vline(x=C.TRAIN_WEEK, line_dash="dot", line_color="#aaa", annotation_text="model trained here")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=40), xaxis_title="Week (data up to)",
                      yaxis_title="Modeled risk", yaxis_range=[0, 1.02], legend=dict(orientation="h", y=1.12))
    return fig


def weekly_series(row: pd.Series, cohort_normal: pd.DataFrame, field: str, title: str, upto: int) -> go.Figure:
    y = row[field][:C.WEEKS_IN_TERM]
    fig = go.Figure()
    if cohort_normal is not None and len(cohort_normal):
        fig.add_trace(go.Scatter(x=list(range(1, len(cohort_normal) + 1)), y=cohort_normal.values, name="On-track median",
                                 line=dict(color="#8d99ae", dash="dot")))
    fig.add_trace(go.Scatter(x=list(range(1, len(y) + 1)), y=y, mode="lines+markers", name="Student",
                             line=dict(color="#3a6ea5", width=2)))
    fig.add_vrect(x0=upto + 0.5, x1=len(y) + 0.5, fillcolor="rgba(150,150,150,.12)", line_width=0)
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=30), title=dict(text=title, font_size=14),
                      legend=dict(orientation="h", y=-0.3), xaxis_title="Week")
    return fig


# ----------------------------------------------------------------- TNA
def _layout(states):
    n = len(states)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    return {s: (np.cos(a), np.sin(a)) for s, a in zip(states, ang)}


def _arrow(fig, p0, p1, width, color, label=None, bend=0.07, shrink=0.16):
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    sx, sy = x0 + ux * shrink + px * bend, y0 + uy * shrink + py * bend
    ex, ey = x1 - ux * shrink + px * bend, y1 - uy * shrink + py * bend
    fig.add_annotation(x=ex, y=ey, ax=sx, ay=sy, xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=width, arrowcolor=color)
    if label:
        fig.add_annotation(x=(sx + ex) / 2 + px * 0.05, y=(sy + ey) / 2 + py * 0.05, text=label,
                           showarrow=False, font=dict(size=10, color="#555"), bgcolor="rgba(255,255,255,0.6)")


def network_figure(model, prune: float = C.TNA_PRUNE, title: str = "") -> go.Figure:
    pos = _layout(model.states)
    fig = go.Figure()
    P = model.probs
    for i, a in enumerate(model.states):
        for j, b in enumerate(model.states):
            if i != j and P[i, j] >= prune:
                _arrow(fig, pos[a], pos[b], 0.8 + 7 * P[i, j], "rgba(58,110,165,0.65)",
                       f"{P[i, j]:.2f}" if P[i, j] >= 0.15 else None)
    freq = model.counts.sum(axis=1)
    size = 24 + 40 * (freq / freq.max() if freq.max() else freq)
    fig.add_trace(go.Scatter(
        x=[pos[s][0] for s in model.states], y=[pos[s][1] for s in model.states], mode="markers+text",
        marker=dict(size=size, color=[STATE_COLORS[s] for s in model.states], line=dict(color="white", width=2)),
        text=[f"{s}<br>↻{P[i, i]:.2f}" for i, s in enumerate(model.states)], textposition="top center",
        hovertext=[f"{s}: {STATE_DESCRIPTIONS.get(s, '')}<br>stay probability {P[i, i]:.2f}" for i, s in enumerate(model.states)],
        hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False, range=[-1.5, 1.5])
    fig.update_yaxes(visible=False, range=[-1.45, 1.55], scaleanchor="x")
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=36, b=0), title=dict(text=title, font_size=15))
    return fig


def difference_figure(edges: pd.DataFrame, states: list, a: str, b: str, min_diff: float = 0.05,
                      alpha: float = 0.05) -> go.Figure:
    pos = _layout(states)
    fig = go.Figure()
    for _, r in edges.iterrows():
        src, dst, diff = r["from"], r["to"], r["diff"]
        if src == dst or abs(diff) < min_diff:
            continue
        sig = r["p_adj"] < alpha
        color = f"rgba(209,73,91,{0.9 if sig else 0.35})" if diff > 0 else f"rgba(58,110,165,{0.9 if sig else 0.35})"
        _arrow(fig, pos[src], pos[dst], 0.8 + 14 * abs(diff), color,
               f"{diff:+.2f}{'*' if sig else ''}" if abs(diff) >= 0.1 else None)
    fig.add_trace(go.Scatter(x=[pos[s][0] for s in states], y=[pos[s][1] for s in states], mode="markers+text",
                             marker=dict(size=34, color=[STATE_COLORS[s] for s in states], line=dict(color="white", width=2)),
                             text=states, textposition="top center", hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, range=[-1.5, 1.5])
    fig.update_yaxes(visible=False, range=[-1.45, 1.55], scaleanchor="x")
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=36, b=0),
                      title=dict(text=f"Red: more likely in {a}. Blue: more likely in {b}. Dark and * = significant (BH-adjusted)",
                                 font_size=13))
    return fig


def sequence_index(sequences: dict, order: list, states: list) -> go.Figure:
    code = {s: i for i, s in enumerate(states)}
    Z = [[code.get(x, np.nan) for x in sequences[sid]] for sid in order]
    n = len(states)
    colors = []
    for i, s in enumerate(states):
        colors += [[i / n, STATE_COLORS[s]], [(i + 1) / n, STATE_COLORS[s]]]
    fig = go.Figure(go.Heatmap(z=Z, x=list(range(1, len(Z[0]) + 1)), y=order, colorscale=colors, zmin=0, zmax=n,
                               showscale=False, hovertemplate="%{y}, week %{x}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showticklabels=len(order) <= 60)
    fig.update_layout(height=min(700, 160 + 6 * len(order)), margin=dict(l=10, r=10, t=10, b=40), xaxis_title="Week")
    return fig


def state_legend_html() -> str:
    chips = [f'<span style="background:{STATE_COLORS[s]};color:#fff;padding:2px 8px;border-radius:10px;'
             f'margin-right:6px;font-size:12px">{s}</span><span style="font-size:12px;margin-right:12px">'
             f'{STATE_DESCRIPTIONS[s]}</span>' for s in C.TNA_STATES]
    return "<div style='line-height:2.1'>" + "".join(chips) + "</div>"


def heatmap(df: pd.DataFrame, title: str = "") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=df.values, x=list(df.columns), y=list(df.index), colorscale="Blues", zmin=0, zmax=1,
                               text=np.round(df.values, 2), texttemplate="%{text}", showscale=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=36, b=10), title=dict(text=title, font_size=14),
                      xaxis_title="to", yaxis_title="from")
    return fig
