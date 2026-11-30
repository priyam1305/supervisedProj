"""
viz3d.py
--------
All Plotly figures: rotating 3-D embedding space, 3-D tissue relief,
animated DNA-style hero, probability gauges, confusion matrix, ROC, etc.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from PIL import Image

PALETTE = ["#0ea5a4", "#6366f1", "#f59e0b", "#ef4444", "#22c55e", "#ec4899", "#0284c7", "#a855f7"]
INK = "#0b2545"
TRANSPARENT = "rgba(0,0,0,0)"


def _base(fig: go.Figure, height: int, margin=(10, 10, 10, 10)) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor=TRANSPARENT, plot_bgcolor=TRANSPARENT,
                      font=dict(family="Inter, Segoe UI, sans-serif", color=INK),
                      margin=dict(l=margin[0], r=margin[1], t=margin[2], b=margin[3]))
    return fig


def rotating_html(fig: go.Figure, speed: float = 0.004, radius: float = 1.9, z: float = 0.7) -> str:
    """HTML for st.components.v1.html - the 3-D scene auto-rotates until the user grabs it."""
    js = ("var gd=document.getElementById('{plot_id}');var t=0,R=" + str(radius) + ",Z=" + str(z) +
          ",S=" + str(speed) + ",go_=true;"
          "gd.addEventListener('mousedown',function(){go_=false;});"
          "gd.addEventListener('touchstart',function(){go_=false;});"
          "function spin(){if(go_){t+=S;Plotly.relayout(gd,{'scene.camera.eye':"
          "{x:R*Math.cos(t),y:R*Math.sin(t),z:Z}});}requestAnimationFrame(spin);}spin();")
    return fig.to_html(full_html=False, include_plotlyjs="cdn", config={"displayModeBar": False},
                       post_script=js)


# ------------------------------------------------------------------ hero
def hero_helix(height: int = 380) -> go.Figure:
    t = np.linspace(0, 4 * np.pi, 160)
    fig = go.Figure()
    for k, col in enumerate(("#0ea5a4", "#6366f1")):
        ph = k * np.pi
        fig.add_trace(go.Scatter3d(x=np.cos(t + ph), y=np.sin(t + ph), z=t / 2.2, mode="lines+markers",
                                   line=dict(color=col, width=8),
                                   marker=dict(size=4, color=t, colorscale=[[0, col], [1, "#e0f2fe"]]),
                                   hoverinfo="skip", showlegend=False))
    for i in range(0, len(t), 5):
        fig.add_trace(go.Scatter3d(x=[np.cos(t[i]), np.cos(t[i] + np.pi)], y=[np.sin(t[i]), np.sin(t[i] + np.pi)],
                                   z=[t[i] / 2.2] * 2, mode="lines", line=dict(color="rgba(11,37,69,0.25)", width=3),
                                   hoverinfo="skip", showlegend=False))
    rng = np.random.default_rng(3)
    c = rng.normal(size=(70, 3)) * [1.8, 1.8, 2.6] + [0, 0, 2.8]
    fig.add_trace(go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="markers",
                               marker=dict(size=rng.uniform(2, 6, 70), color="#38bdf8", opacity=0.45),
                               hoverinfo="skip", showlegend=False))
    ax = dict(visible=False)
    fig.update_layout(scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, bgcolor=TRANSPARENT,
                                 camera=dict(eye=dict(x=1.9, y=0, z=0.7)), aspectmode="data"))
    return _base(fig, height, (0, 0, 0, 0))


# --------------------------------------------------- embedding space (3-D)
def embedding_3d(coords, labels, classes, class_names, queries=None, height=520) -> go.Figure:
    """coords: (N,3) PCA of the reference library; queries: list of dict(name, coords, color)."""
    fig = go.Figure()
    for i, cname in enumerate(classes):
        m = np.asarray(labels) == i
        fig.add_trace(go.Scatter3d(x=coords[m, 0], y=coords[m, 1], z=coords[m, 2], mode="markers", name=class_names[i],
                                   marker=dict(size=4.5, color=PALETTE[i % len(PALETTE)], opacity=0.75,
                                               line=dict(width=0.5, color="white")),
                                   hovertemplate=class_names[i] + "<extra></extra>"))
    queries = queries or []
    for q in queries:
        c = q["coords"]
        fig.add_trace(go.Scatter3d(x=[c[0]], y=[c[1]], z=[c[2]], mode="markers+text", name=q["name"],
                                   text=[q["name"]], textposition="top center",
                                   marker=dict(size=13, symbol="diamond", color=q.get("color", "#111827"),
                                               line=dict(width=3, color="white"))))
    if len(queries) == 2:
        a, b = queries[0]["coords"], queries[1]["coords"]
        fig.add_trace(go.Scatter3d(x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]], mode="lines",
                                   line=dict(color="#111827", width=5, dash="dash"), name="Match distance"))
    ax = dict(showbackground=False, gridcolor="rgba(11,37,69,0.12)", zerolinecolor="rgba(11,37,69,0.2)", showticklabels=False)
    fig.update_layout(scene=dict(xaxis=dict(title="PC1", **ax), yaxis=dict(title="PC2", **ax), zaxis=dict(title="PC3", **ax),
                                 bgcolor=TRANSPARENT, camera=dict(eye=dict(x=1.7, y=0, z=0.7))),
                      legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center"))
    return _base(fig, height, (0, 0, 0, 0))


# ------------------------------------------------------- tissue relief (3-D)
def tissue_relief(image: Image.Image, height: int = 420, res: int = 90) -> go.Figure:
    g = np.asarray(image.convert("L").resize((res, int(res * image.height / image.width) or res)), dtype=float)
    fig = go.Figure(go.Surface(z=g, colorscale="Ice", showscale=False, reversescale=True))
    ax = dict(visible=False)
    fig.update_layout(scene=dict(xaxis=ax, yaxis=dict(visible=False, autorange="reversed"), zaxis=ax, bgcolor=TRANSPARENT,
                                 aspectratio=dict(x=1, y=g.shape[0] / g.shape[1], z=0.38),
                                 camera=dict(eye=dict(x=0.1, y=-1.5, z=1.2))))
    return _base(fig, height, (0, 0, 0, 0))


# ------------------------------------------------------------------ gauges
def gauge(value: float, title: str, color: str, height: int = 210, suffix: str = "%") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number=dict(suffix=suffix, font=dict(size=34, color=INK)),
        title=dict(text=title, font=dict(size=13, color="#64748b")),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=0, tickfont=dict(size=9)), bar=dict(color=color, thickness=0.32),
                   bgcolor="#e8eef5", borderwidth=0,
                   steps=[dict(range=[0, 45], color="#f1f5f9"), dict(range=[45, 75], color="#e2e8f0"),
                          dict(range=[75, 100], color="#cbd5e1")])))
    return _base(fig, height, (20, 20, 40, 10))


def prob_bars(probs: dict, display: dict, winner: str, height: int = 190) -> go.Figure:
    names = list(probs)
    vals = [probs[n] * 100 for n in names]
    fig = go.Figure(go.Bar(x=vals, y=[display[n] for n in names], orientation="h",
                           marker=dict(color=["#0ea5a4" if n == winner else "#cbd5e1" for n in names]),
                           text=[f"{v:.1f}%" for v in vals], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, 118], visible=False)
    fig.update_yaxes(autorange="reversed")
    return _base(fig, max(height, 42 * len(names) + 30), (10, 40, 5, 5))


# ---------------------------------------------------------- model-lab plots
def cv_bars(cv_rows: list, best: str, height: int = 360) -> go.Figure:
    rows = sorted(cv_rows, key=lambda r: r["f1_mean"])
    fig = go.Figure(go.Bar(
        x=[r["f1_mean"] * 100 for r in rows], y=[r["model"] for r in rows], orientation="h",
        error_x=dict(type="data", array=[r["f1_std"] * 100 for r in rows], color="#64748b"),
        marker=dict(color=["#0ea5a4" if r["model"] == best else "#cbd5e1" for r in rows]),
        text=[f"{r['f1_mean'] * 100:.1f}%" for r in rows], textposition="inside"))
    fig.update_xaxes(title="Cross-validated macro F1 (%)", range=[0, 105], gridcolor="rgba(11,37,69,0.08)")
    return _base(fig, height, (10, 20, 10, 10))


def confusion_heatmap(cm, names, height: int = 380) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=cm, x=names, y=names, colorscale=[[0, "#f0fdfa"], [1, "#0f766e"]],
                               text=cm, texttemplate="%{text}", textfont=dict(size=18), showscale=False))
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return _base(fig, height, (10, 10, 10, 10))


def roc_plot(fpr, tpr, auc, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", fill="tozeroy", line=dict(color="#0ea5a4", width=3),
                             fillcolor="rgba(14,165,164,0.15)", name=f"AUC = {auc:.3f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#94a3b8", dash="dash"), name="Chance"))
    fig.update_xaxes(title="False positive rate", gridcolor="rgba(11,37,69,0.08)")
    fig.update_yaxes(title="True positive rate", gridcolor="rgba(11,37,69,0.08)")
    fig.update_layout(legend=dict(x=0.55, y=0.08))
    return _base(fig, height)


def learning_curve_plot(lc: dict, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lc["sizes"], y=[v * 100 for v in lc["train"]], mode="lines+markers", name="Training",
                             line=dict(color="#6366f1", width=3)))
    fig.add_trace(go.Scatter(x=lc["sizes"], y=[v * 100 for v in lc["val"]], mode="lines+markers", name="Validation",
                             line=dict(color="#0ea5a4", width=3)))
    fig.update_xaxes(title="Training samples", gridcolor="rgba(11,37,69,0.08)")
    fig.update_yaxes(title="Accuracy (%)", range=[0, 105], gridcolor="rgba(11,37,69,0.08)")
    fig.update_layout(legend=dict(orientation="h", y=1.1))
    return _base(fig, height)


def importance_plot(items: list, height: int = 320) -> go.Figure:
    items = items[::-1]
    fig = go.Figure(go.Bar(x=[i["importance"] for i in items], y=[i["component"] for i in items], orientation="h",
                           marker=dict(color="#6366f1")))
    fig.update_xaxes(title="Permutation importance (drop in accuracy)", gridcolor="rgba(11,37,69,0.08)")
    return _base(fig, height)
