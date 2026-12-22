"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import plotly.graph_objects as go

import gtd_constants as C
import gtd_verfahren as V
import gtd_welt as W

BALKEN_REIHE = ("start", "beste", "etd", "rg", "tdc", "td")


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360, legende=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), showlegend=legende,
                      plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _name(an, k):
    return {"start": "nicht lernen", "beste": "beste Darstellung", "etd": "Emphatic-TD", "rg": "Residual-Gradient", "tdc": "TDC",
            "td": "TD (unerreicht)" if an.td_davon else "TD"}[k]


def build_punkte(an):
    """Balken: Wertfehler an den Lösungspunkten, neben „nicht lernen“ und „beste Darstellung“."""
    fehler = {**an.punkte, "start": an.start}
    xs = [_name(an, k) for k in BALKEN_REIHE]
    ys = [fehler[k] for k in BALKEN_REIHE]
    oben = max(ys) if max(ys) > 0 else 1.0
    fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=[C.FARBEN[k] for k in BALKEN_REIHE],
                           marker_pattern_shape=["/" if (k == "td" and an.td_davon) else "" for k in BALKEN_REIHE],
                           text=[f"{y:.2f}".replace(".", ",") for y in ys], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
    fig.update_yaxes(title_text="Wertfehler", range=[0, oben * 1.18])
    return _base(fig, 340, legende=False)


def build_werte(an, verfahren):
    """Werte je Zustand am Lösungspunkt des Verfahrens gegen die wahren Werte."""
    xs = list(an.zustaende)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=xs, y=an.werte[verfahren], name=V.NAMEN[verfahren], marker_color=C.FARBEN[verfahren],
                         hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=an.wahr, mode="markers", name="wahrer Wert", marker=dict(color=C.FARBE_WAHR, size=12, symbol="line-ew-open", line=dict(width=3)),
                             hovertemplate="wahr %{y:.3f}<extra></extra>"))
    alle = list(an.werte[verfahren]) + list(an.wahr) + [0.0]
    rand = max(max(alle) - min(alle), 1.0) * 0.1
    fig.update_yaxes(title_text="Wert", range=[min(alle) - rand, max(alle) + rand])
    return _base(fig, 320)


def build_zwei(p, ps_grid, kurven):
    """Gewicht w der Verfahren über den Anteil p; TD an der Polstelle p = 0,8 getrennt (nicht verbunden)."""
    fig = go.Figure()
    stile = {"td": dict(color=C.FARBEN["td"], width=2.5), "rg": dict(color=C.FARBEN["rg"], width=2.5), "etd": dict(color=C.FARBEN["etd"], width=2.5),
             "beste": dict(color=C.FARBEN["beste"], width=2, dash="dash")}
    namen = {"td": "Semi-Gradient-TD (Fixpunkt)", "rg": "Residual-Gradient", "etd": "Emphatic-TD", "beste": "beste Darstellung"}
    for k in ("td", "rg", "etd", "beste"):
        ys = [None if (y is None or not -3.0 <= y <= 4.0) else y for y in kurven[k]]
        fig.add_trace(go.Scatter(x=ps_grid, y=ys, mode="lines", name=namen[k], line=stile[k], connectgaps=False,
                                 hovertemplate="p = %{x:.2f}: w = %{y:.3f}<extra>" + namen[k] + "</extra>"))
    fig.add_vline(x=0.8, line_dash="dot", line_color="rgba(214,39,40,0.6)")
    fig.add_vline(x=p, line_color="rgba(100,100,100,0.7)")
    fig.update_xaxes(title_text="Anteil p der Aktualisierungen in Zustand 1", range=[0, 1])
    fig.update_yaxes(title_text="Gewicht w (Werte w und 2w)", range=[-3, 4])
    return _base(fig, 340)


def _gekappt(x):
    return min(max(x, C.FEHLER_UNTEN), C.FEHLER_OBEN) if math.isfinite(x) else C.FEHLER_OBEN


def _log_achse(fig, titel):
    fig.update_yaxes(title_text=titel, type="log", range=[math.log10(C.FEHLER_UNTEN), math.log10(C.FEHLER_OBEN)], exponentformat="power")


def build_verlauf(ts, kurven, punkte):
    """Wertfehler gegen Zahl der erwarteten Aktualisierungen (beide Achsen logarithmisch); gestrichelt: der eigene Lösungspunkt (bei TD nicht erreicht)."""
    fig = go.Figure()
    xs = [t for t in ts if t >= 1]
    for v in C.VERFAHREN_WAHL:
        ys = [_gekappt(e) for t, e in zip(ts, kurven[v]) if t >= 1]
        roh = [e for t, e in zip(ts, kurven[v]) if t >= 1]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=V.NAMEN[v], line=dict(color=C.FARBEN[v], width=2.5), customdata=roh,
                                 hovertemplate="%{x}: %{customdata:.3g}<extra>" + V.NAMEN[v] + "</extra>"))
    fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[_gekappt(punkte["beste"])] * 2, mode="lines", name="beste Darstellung",
                             line=dict(color=C.FARBEN["beste"], width=1.5, dash="dash"), hoverinfo="skip"))
    fig.update_xaxes(title_text="erwartete Aktualisierungen", type="log", range=[0, 6], exponentformat="power")
    _log_achse(fig, "Wertfehler")
    return _base(fig, 400)


def build_band(punkte_t, q10, median, q90, einzel, punktfehler, startfehler, verfahren):
    """100 Läufe: Median und Band (10 bis 90 %), dazu der eigene Lauf (Zufalls-Seed) und die Bezugslinien."""
    nicht_endlich = lambda ys: [_gekappt(float("inf") if y is None else y) for y in ys]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=punkte_t + punkte_t[::-1], y=nicht_endlich(q90) + nicht_endlich(q10)[::-1], fill="toself", fillcolor="rgba(76,120,168,0.18)",
                             line=dict(width=0), hoverinfo="skip", name="100 Läufe, 10 bis 90 %"))
    fig.add_trace(go.Scatter(x=punkte_t, y=nicht_endlich(median), mode="lines", name="Median", line=dict(color=C.FARBEN[verfahren], width=3),
                             hovertemplate="t = %{x}: %{y:.3g}<extra>Median</extra>"))
    fig.add_trace(go.Scatter(x=punkte_t, y=[_gekappt(einzel.get(t, float("inf"))) for t in punkte_t], mode="lines", name="Ihr Lauf (Zufalls-Seed)",
                             line=dict(color="rgba(60,60,60,0.8)", width=1.2), hovertemplate="t = %{x}: %{y:.3g}<extra>Ihr Lauf</extra>"))
    for wert, name, farbe, stil in ((startfehler, "Start (nicht lernen)", C.FARBEN["start"], "dot"), (punktfehler, "Lösungspunkt (Erwartung)", C.FARBE_WAHR, "dash")):
        fig.add_trace(go.Scatter(x=[punkte_t[0], punkte_t[-1]], y=[_gekappt(wert)] * 2, mode="lines", name=name, line=dict(color=farbe, width=1.5, dash=stil),
                                 hoverinfo="skip"))
    fig.update_xaxes(title_text="Übergänge (Stichproben)", type="log", range=[0, math.log10(punkte_t[-1])], exponentformat="power")
    _log_achse(fig, "Wertfehler")
    return _base(fig, 400)


def build_werte_presplit(punkte):
    """A-presplit: gelernte Werte von A, B, C je Verfahren; die wahren Werte: A1 = 1, A2 = 0 (im Mittel q), B = 1, C = 0."""
    xs = ["A (A1 und A2)", "B", "C"]
    fig = go.Figure()
    for name, label, farbe in (("beste", "beste Darstellung", C.FARBEN["beste"]), ("td", "Semi-Gradient-TD", C.FARBEN["td"]), ("rg", "Residual-Gradient", C.FARBEN["rg"])):
        fig.add_trace(go.Bar(x=xs, y=punkte[name]["w"], name=label, marker_color=farbe, hovertemplate="%{x}: %{y:.3f}<extra>" + label + "</extra>"))
    fig.update_yaxes(title_text="gelernter Wert", range=[0, 1.15])
    fig.update_layout(barmode="group")
    return _base(fig, 320)


def build_rutsch(punkte):
    xs = ["beste Darstellung", "RG, zwei Stichproben", "RG, eine Stichprobe", "TD-Fixpunkt"]
    ys = [punkte["beste"], punkte["rg"], punkte["rg1"], punkte["td"]]
    oben = max(ys) if max(ys) > 1e-9 else 1.0
    fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=[C.FARBEN["beste"], C.FARBEN["rg"], "#9ecae9", C.FARBEN["td"]],
                           text=[f"{y:.2f}".replace(".", ",") for y in ys], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
    fig.update_yaxes(title_text="Wertfehler", range=[0, oben * 1.18])
    return _base(fig, 320, legende=False)


def build_lager(beispiel):
    """Bild des Beispiels. Lager: Gänge und Plätze (Schnelldreher markiert, Station), wahrer Wert je Platz. Baird: sieben Zustände, alle Zielpfeile nach Zustand 7."""
    if beispiel.startswith("lager"):
        art = beispiel[5:]
        l = W.lager(5, 2, 2) if art == "5x2" else W.lager(3, 2, 0)
        plaetze = W.SCHNELLDREHER_PLAETZE if art == "5x2" else W.LAGER3X2_PLAETZE
        d = W.lager_verteilung(l, plaetze, 0.9)
        fig = go.Figure()
        for i, z in enumerate(l.zellen):
            heiss = z in plaetze
            fig.add_shape(type="rect", x0=z[0] - 0.42, x1=z[0] + 0.42, y0=z[1] - 0.42, y1=z[1] + 0.42,
                          fillcolor="rgba(232,133,61,0.35)" if heiss else "rgba(150,150,150,0.14)", line=dict(width=1, color="rgba(100,100,100,0.6)"))
            fig.add_annotation(x=z[0], y=z[1], showarrow=False, align="center",
                               text=f"wahr {l.v[i]:.0f}".replace("-", "−") + f"<br>{100 * d[i]:.1f} %".replace(".", ",") + " der<br>Aktualisierungen")
        station = (l.station, 0)
        fig.add_shape(type="rect", x0=station[0] - 0.42, x1=station[0] + 0.42, y0=-0.42, y1=0.42, fillcolor="rgba(47,107,101,0.45)", line=dict(width=2, color="#2F6B65"))
        fig.add_annotation(x=station[0], y=0, showarrow=False, text="Packstation<br>(Ziel)")
        fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=1, opacity=0), hoverinfo="skip"))
        fig.update_xaxes(tickmode="array", tickvals=list(range(l.gaenge)), ticktext=[f"Gang {g + 1}" for g in range(l.gaenge)], range=[-0.6, l.gaenge - 0.4], showgrid=False,
                         zeroline=False)
        fig.update_yaxes(tickmode="array", tickvals=[0, 1], ticktext=["vorn", "hinten"], range=[-0.6, l.tiefe - 0.4], showgrid=False, zeroline=False)
        return _base(fig, 260, legende=False)
    fig = go.Figure()
    xs = [0, 1, 2, 3, 4, 5]
    for i in xs:
        fig.add_annotation(x=2.5, y=0, ax=i, ay=1, axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=1.2, arrowcolor="rgba(100,100,100,0.7)", text="")
    fig.add_trace(go.Scatter(x=xs + [2.5], y=[1] * 6 + [0], mode="markers+text", marker=dict(size=36, color="rgba(232,133,61,0.45)"),
                             text=[str(i + 1) for i in xs] + ["7"], textfont=dict(size=14), hoverinfo="skip"))
    fig.update_xaxes(visible=False, range=[-0.6, 5.6])
    fig.update_yaxes(visible=False, range=[-0.35, 1.35])
    return _base(fig, 230, legende=False)
