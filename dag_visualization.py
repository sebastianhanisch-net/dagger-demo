"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import bewertung as B
import dag_constants as C
from labyrinth import AKTION_NAMEN, AKTION_PFEILE

# 0 frei, 1 Regal, 2 nie erreichbare freie Zelle, 3 Zustand steht im Datensatz, 4 Zustand ist in dieser Runde neu im Datensatz
_FELDER = [[0.0, C.COLOR_FREI], [0.2, C.COLOR_FREI], [0.2, C.COLOR_REGAL], [0.4, C.COLOR_REGAL], [0.4, C.COLOR_UNERREICHBAR], [0.6, C.COLOR_UNERREICHBAR],
           [0.6, C.COLOR_BESCHRIFTET], [0.8, C.COLOR_BESCHRIFTET], [0.8, C.COLOR_NEU], [1.0, C.COLOR_NEU]]


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _felder(lab, beschriftet, neu) -> np.ndarray:
    z = np.where(lab.wand, 1.0, 2.0)
    for r, c in lab.zellen:
        z[r, c] = 0.0
    for s in beschriftet:
        r, c = lab.zellen[s]
        z[r, c] = 3.0
    for s in neu:
        r, c = lab.zellen[s]
        z[r, c] = 4.0
    return z


def _schriftgroesse(lab) -> int:
    return 26 if lab.zeilen <= 6 else 22 if lab.zeilen <= 8 else 18 if lab.zeilen <= 10 else 15


def build_karte(lab, beschriftet, neu, aktion, pfeil_farben, unbekannt, spur):
    """Karte des Labyrinths nach einer Runde. Hintergrund: hellblau = Zustand steht im Datensatz, orange = neu in dieser Runde; Pfeile: Regel des Lerners
    (grün wie der Experte, rot anders, grau „?“: nie beschriftet); orange Linie: ein Lauf des Lerners allein, dessen Zustände der Experte als Nächstes beschriftet."""
    S = lab.n_zustaende
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    texte, hover = [], []
    for s in range(S):
        if s == lab.ziel:
            texte.append("Z")
            hover.append("Ziel (Packstation)")
        elif unbekannt[s]:
            texte.append("?")
            hover.append(f"Zelle ({ys[s] + 1}, {xs[s] + 1}): nie beschriftet, wählt zufällig")
        else:
            texte.append(AKTION_PFEILE[int(aktion[s])])
            hover.append(f"Zelle ({ys[s] + 1}, {xs[s] + 1}): {AKTION_NAMEN[int(aktion[s])]}")
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=_felder(lab, beschriftet, neu), x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-0.5, zmax=4.5, colorscale=_FELDER,
                             showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    if len(spur) > 1:
        fig.add_trace(go.Scatter(x=[xs[s] for s in spur], y=[ys[s] for s in spur], mode="lines", line=dict(color=C.COLOR_SPUR, width=4),
                                 opacity=0.55, name="Lauf des Lerners", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[spur[-1]]], y=[ys[spur[-1]]], mode="markers", marker=dict(symbol="x", size=14, color=C.COLOR_SPUR, line=dict(width=3)),
                                 name="Ende des Laufs", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=_schriftgroesse(lab), color=pfeil_farben), hovertext=hover,
                             hoverinfo="text", showlegend=False))
    for s, farbe, name in ((lab.start, "#2c5aa0", "Start"), (lab.ziel, "#2F6B65", "Ziel")):
        fig.add_trace(go.Scatter(x=[xs[s]], y=[ys[s]], mode="markers", marker=dict(symbol="square-open", size=40 if lab.zeilen <= 6 else 34 if lab.zeilen <= 10 else 28,
                                 color=farbe, line=dict(width=3)), name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[-0.5, lab.spalten - 0.5], y=[-0.5, lab.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


def build_verlauf(zeilen, titel_y="Regret", markiere=None, schwelle=False):
    """Regret von DAgger und von Verhaltensklonen mit gleich vielen Läufen des Experten über die Runden. `zeilen`: {k, dagger, bc}; `markiere`: gezeigte Runde."""
    ks = [z["k"] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=[z["dagger"] for z in zeilen], mode="lines+markers", name="DAgger", line=dict(color=C.COLOR_DAGGER, width=3),
                             hovertemplate="Runde %{x}: Regret %{y:.2f}<extra>DAgger</extra>"))
    fig.add_trace(go.Scatter(x=ks, y=[z["bc"] for z in zeilen], mode="lines+markers", name="Verhaltensklonen (gleich viele Läufe des Experten)",
                             line=dict(color=C.COLOR_BC, width=3, dash="dash"), hovertemplate="Runde %{x}: Regret %{y:.2f}<extra>Verhaltensklonen</extra>"))
    if schwelle:
        fig.add_hline(y=B.AUSFALL_SCHWELLE, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    if markiere is not None:
        fig.add_vline(x=markiere, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    fig.update_xaxes(title_text="Runde (0: nur der Lauf des Experten)", dtick=1)
    fig.update_yaxes(title_text=titel_y, rangemode="tozero")
    return _base(fig, 340)


def build_ausfaelle(zeilen):
    """Ausfälle (Regret über der Schwelle) je Runde, DAgger gegen Verhaltensklonen, von n Labyrinthen."""
    ks = [str(z["k"]) for z in zeilen]
    n = zeilen[0]["n"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ks, y=[z["dagger_ausfall"] for z in zeilen], name="DAgger", marker_color=C.COLOR_DAGGER, hovertemplate="Runde %{x}: %{y} Ausfälle<extra>DAgger</extra>"))
    fig.add_trace(go.Bar(x=ks, y=[z["bc_ausfall"] for z in zeilen], name="Verhaltensklonen", marker_color=C.COLOR_BC, hovertemplate="Runde %{x}: %{y} Ausfälle<extra>Verhaltensklonen</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Runde", type="category")
    fig.update_yaxes(title_text=f"Ausfälle (von {n} Labyrinthen)", range=[0, n])
    return _base(fig, 340)
