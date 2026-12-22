"""Richtige Gradienten – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Bewerten mit linearer Näherung: Wohin führen Residual-Gradient, TDC und Emphatic-TD dort, wo das gewöhnliche Semi-Gradient-TD davonläuft? Live laufen die erwarteten
Aktualisierungen und ein Stichprobenlauf; die 100-Läufe-Bänder und das beste Schrittmaß sind vorgerechnet (`gtd_tabelle.json`, Neuberechnung: tools/rechne_tabelle.py).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import gtd_constants as C
import gtd_evaluation as ev
import gtd_stich as S
import gtd_tabelle as T
import gtd_verfahren as V
import gtd_visualization as G
import gtd_welt as W
from gtd_evaluation import alpha_text, anzahl, fz, komma
from gtd_layout import dunkles_design, kopf_css
from gtd_pdf_export import baue_pdf
from gtd_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Richtige Gradienten – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analyse(beispiel):
    return ev.analyse(beispiel)


@st.cache_data(show_spinner=False)
def _tempo(beispiel, alpha, beta_rel):
    return ev.tempo_zeilen(beispiel, alpha, beta_rel)


@st.cache_data(show_spinner=False)
def _kurven(beispiel, alpha, beta_rel):
    return ev.kurven(beispiel, alpha, beta_rel)


@st.cache_data(show_spinner=False)
def _einzellauf(beispiel, verfahren, alpha, seed):
    punkte = set(T.laden()["punkte"])
    return S.einzellauf(W.aufgabe(beispiel), verfahren, alpha, T.laden()["T"], seed, punkte)


@st.cache_data(show_spinner=False)
def _zwei_kurven():
    ps = [i / 200 for i in range(201)]
    punkte = [ev.zwei_punkte(p) for p in ps]
    return ps, {k: [q[k] for q in punkte] for k in ("td", "rg", "etd", "beste")}


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in gtd_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Richtige Gradienten")
st.markdown(
    """
Werden statt eines Fachs je Zustand nur wenige **Gewichte** über **Merkmalen** gelernt, kann das gewöhnliche **TD-Lernen** davonlaufen. Drei Verfahren sind dagegen gebaut:
**Residual-Gradient**, **TDC** und **Emphatic-TD**. Mit passendem Schrittmaß laufen sie in den Beispielen dieser Seite **in Erwartung** nicht davon, aber **wo landen sie**?
Nicht unbedingt bei brauchbaren Werten. Und mit einzelnen Stichproben kann Emphatic-TD trotzdem scheitern.

Weiter unten: **Das Beispiel wächst**, **Stabil, aber wohin?**, **Wie schnell?**, **Mit Stichproben**, **Warum nicht einfach der Bellman-Fehler?**, **🚧 Wo die Annahmen enden**
und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Richtige Gradienten", expanded=True):
    st.markdown(
        """
**Merkmale und Gewichte.** Statt eines eigenen Werts je Zustand bekommt jeder Zustand ein paar Zahlen, die ihn beschreiben (**Merkmale**, etwa Gangnummer und Platztiefe). Der
Schätzwert ist die Summe aus Merkmal mal **Gewicht**; gelernt werden nur die Gewichte. Teilen sich Zustände Gewichte, verschiebt eine Änderung an einem Zustand auch andere.

1. **Semi-Gradient-TD** vergleicht den Schätzwert mit „Belohnung plus Schätzwert des Folgezustands“ und schiebt die Gewichte in diese Richtung. Das Ziel hängt selbst von den
   Gewichten ab. Kommen die Aktualisierungen anders verteilt als die Besuche der bewerteten Politik (**off-policy**), kann das davonlaufen.
2. **Residual-Gradient** macht daraus einen echten Gradientenabstieg: Er verkleinert den mittleren quadratischen **Bellman-Fehler** (Abstand zwischen Schätzwert und Belohnung
   plus erwartetem Folgewert).
3. **TDC** verkleinert den **projizierten** Bellman-Fehler (den Teil, den die Merkmale überhaupt darstellen können) und führt dazu einen zweiten Gewichtsvektor mit. Sein Punkt
   ist derselbe wie der TD-Fixpunkt, also der Punkt, den TD hier nie erreicht.
4. **Emphatic-TD** lässt die TD-Aktualisierung stehen, gewichtet aber jeden Zustand mit einer **Betonung**: Er zählt zusätzlich die Betonung seiner Vorgänger unter der
   bewerteten Politik mit.

**Erwartet oder gezogen:** Die meisten Bilder rechnen die über alle Zustände gemittelte (**erwartete**) Aktualisierung; nur „Mit Stichproben“ zieht einzelne Übergänge.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Beispiel**")
    beispiel = st.selectbox("Beispiel", options=C.BEISPIELE, key="beispiel_wahl", format_func=C.BEISPIEL_NAMEN.get,
                            help="Für „Das Beispiel wächst“, „Stabil, aber wohin?“, „Wie schnell?“ und „Mit Stichproben“.")
    st.markdown("**Wie schnell? (erwartete Aktualisierungen)**")
    alpha = st.select_slider("Schrittmaß α", options=C.ALPHAS, key="alpha_wahl", format_func=alpha_text,
                             help="Wie weit jede Aktualisierung die Gewichte verschiebt. Für das Experiment „Wie schnell?“ und den PDF-Kurzbericht.")
    beta = st.select_slider("β/α (nur TDC)", options=C.BETAS, key="beta_wahl", format_func=lambda b: komma(b, 2 if b < 1 else 0),
                            help="Schrittmaß des zweiten Gewichtsvektors im Verhältnis zu α.")
    st.markdown("**Mit Stichproben**")
    seed = st.number_input("Zufalls-Seed Ihres Laufs", *bounds("seed_input"), key="seed_input", step=1,
                           help="Nur die einzelne Linie „Ihr Lauf“; die 100 Läufe sind vorgerechnet und bleiben gleich.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

an = _analyse(beispiel)

# --- Ergebnis / das Beispiel wächst --------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: Wertfehler am Lösungspunkt")
m1, m2, m3 = st.columns(3)
for spalte, name, k in ((m1, "Emphatic-TD", "etd"), (m2, "Residual-Gradient", "rg"), (m3, "TDC (= TD-Fixpunkt)", "tdc")):
    diff = an.punkte[k] - an.punkte["beste"]
    gleich = abs(diff) <= ev.GLEICH * (1.0 + an.start)
    spalte.metric(name, fz(an.punkte[k]), delta="wie beste Darstellung" if gleich else f"{'+' if diff > 0 else ''}{fz(diff)} gegen beste Darstellung",
                  delta_color="off" if gleich else "inverse")
st.caption(
    f"{C.BEISPIEL_NAMEN[beispiel]}: Wertfehler = Wurzel des mittleren quadratischen Abstands zu den wahren Werten, "
    f"{'gewichtet mit den Besuchen der bewerteten Politik' if beispiel.startswith('lager') else 'alle sieben Zustände gleich gewichtet'}. "
    f"Gar nicht lernen: {fz(an.start)}; beste Darstellung mit diesen Merkmalen: {fz(an.punkte['beste'])}."
)

st.markdown("### Das Beispiel wächst, Schritt 1: zwei Zustände, ein Gewicht")
st.markdown(
    "Zustand 1 (Merkmal 1) führt zu Zustand 2 (Merkmal 2), dann ist Schluss; Belohnung 0, dann 1; beide Werte sind in Wahrheit 1. Das eine Gewicht w macht daraus die "
    "Schätzwerte w und 2w. Nur der Anteil p der Aktualisierungen in Zustand 1 ändert sich."
)
p2 = st.slider("Anteil p der Aktualisierungen in Zustand 1", *bounds("p2_slider"), step=0.01, key="p2_slider")
zp = ev.zwei_punkte(float(p2))
kind, text = ev.verdict_zwei(float(p2), zp)
getattr(st, kind)(text)
ps, kz = _zwei_kurven()
st.plotly_chart(G.build_zwei(float(p2), ps, kz), width="stretch", key="zwei_chart")
st.caption("Gepunktet: p = 0,8. Dort liegt die Polstelle des TD-Fixpunkts 2(1 − p)/(4 − 5p). Werte unter −3 oder über 4 sind nicht gezeichnet.")

st.markdown(f"### Schritt 2: {C.BEISPIEL_NAMEN[beispiel]}")
_TEXTE = {
    "lager5x2": "Ein Lager mit **5 Gängen zu je 2 Plätzen**, Packstation vorn in Gang 3; bewertet wird der Weg dorthin (−1 je Schritt). Merkmale: eine Konstante, Gang und "
                "Platztiefe, also **3 Gewichte für 9 Plätze**. 90 % der Aktualisierungen gehen gezielt an drei Plätze, der Rest gleich auf alle 9: tatsächlich rund 93 % an "
                "den dreien. Dieses Lager ist **ausgesucht**, es gehört zu den Fällen, in denen Semi-Gradient-TD davonläuft.",
    "lager3x2": "Ein kleineres Lager: **3 Gänge zu je 2 Plätzen**, Packstation vorn in Gang 1; je Gang und je Platztiefe ein Gewicht (**5 Gewichte**, mit ihnen sind die "
                "wahren Werte exakt darstellbar). 90 % der Aktualisierungen gehen gezielt an drei Plätze, der Rest gleich auf alle 5: tatsächlich 96 % an den dreien.",
    "baird0": "**Bairds Gegenbeispiel** (Fassung von Sutton und Barto): 7 Zustände, 8 Gewichte, γ = 0,99. Die bewertete Politik geht immer nach Zustand 7, die Daten kommen "
              "gleichmäßig aus allen 7 Zuständen, jede Belohnung ist 0, also ist jeder wahre Wert 0. Start: alle Gewichte 1, das siebte 10.",
    "baird1": "**Bairds Gegenbeispiel** mit Belohnung −1 je Schritt: Jeder wahre Wert ist −100 (γ = 0,99), und auch das ist mit den 8 Merkmalen exakt darstellbar.",
}
st.markdown(_TEXTE[beispiel])
st.plotly_chart(G.build_lager(beispiel), width="stretch", key="beispiel_chart")

st.markdown("---")

# --- Kernfrage: E1 -------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Stabil, aber wohin?")
kind, text = ev.verdict_ziel(an)
getattr(st, kind)(text)
st.plotly_chart(G.build_punkte(an), width="stretch", key="punkte_chart")
st.caption("Schraffiert: der TD-Fixpunkt, den Semi-Gradient-TD hier nie erreicht, weil es davonläuft. „Nicht lernen“ ist der Wertfehler der Startgewichte.")
e1 = st.radio("Verfahren genauer ansehen", options=C.VERFAHREN_WAHL, key="e1_verfahren", format_func=V.NAMEN.get, horizontal=True)
kind, text = ev.verdict_punkt(an, e1)
getattr(st, kind)(text)
st.plotly_chart(G.build_werte(an, e1), width="stretch", key="werte_chart")

fa = T.faelle()["summe"]
fl = {"kippt": sum(t["kippt"] for k, t in T.faelle()["teile"].items() if k.startswith("linear"))}
st.caption(
    f"Wie oft ist „stabil“ auch schlecht? Vorgerechnet über {anzahl(fa['gesamt'])} Lagerfälle (Lager 2 × 2 bis 6 × 6, höchstens 24 Plätze, Packstation in der "
    f"linken Hälfte der Gänge samt Mittelgang, zwei Merkmalsarten, 90 % oder 99 % gezielt an drei Plätzen): In **{anzahl(fa['kippt'])}** davon läuft Semi-Gradient-TD davon. Nur für diese: Schlechter als gar nicht lernen ist der "
    f"TD-/TDC-Punkt in {fa['schlechter']['td']}, der Residual-Gradient-Punkt in {fa['schlechter']['rg']}, der Emphatic-Punkt in {fa['schlechter']['etd']} Fällen "
    f"(die beste Darstellung in keinem). Alle diese Fälle haben die Merkmale Konstante, Gang und Tiefe ({anzahl(fl['kippt'])} kippende Fälle); mit je einem Gewicht für "
    "jeden Gang und jede Tiefe sind die Werte exakt darstellbar, und kein Punkt ist dort schlechter."
)

st.markdown("---")

# --- E2: Wie schnell -----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Wie schnell?")
st.caption(
    "Fehler nach t **erwarteten** Aktualisierungen (über alle Zustände gemittelt), bis eine Million. Schrittmaß α und β/α stehen in der Seitenleiste; "
    "alle vier Verfahren bekommen dasselbe α. Werte über 10⁴ sind am oberen, unter 0,001 am unteren Rand gezeichnet."
)
ts, kurven = _kurven(beispiel, alpha, beta)
st.plotly_chart(G.build_verlauf(ts, kurven, an.punkte), width="stretch", key="verlauf_chart")
zeilen = _tempo(beispiel, alpha, beta)
tal = ev.fruehes_tal(ts, kurven["tdc"], an.start)
kind, text = ev.verdict_tempo(zeilen, alpha, beta, tdc_tal=tal, tdc_ende=kurven["tdc"][-1], tdc_punkt=an.punkte["tdc"], start=an.start)
getattr(st, kind)(text)
if beispiel.startswith("baird") and zeilen["tdc"][0] == zeilen["rg"][0] == "ok":
    st.caption("Baird: TDC und Residual-Gradient brauchen hier mindestens Hunderttausende, bei kleinem α Millionen Aktualisierungen, weil ein Teil des Fehlers nur "
               "sehr langsam schrumpft. Das ist kein Davonlaufen.")

with st.expander("Bestes Schrittmaß je Verfahren (vorgerechnet)"):
    rows = []
    for v, z in T.bestes(beispiel).items():
        if z is None:
            rows.append({"Verfahren": V.NAMEN[v], "Aktualisierungen bis 1 %": "nie erreicht", "bestes α": "-", "β/α": "-", "α erreicht 1 % von/bis": "-"})
        else:
            rows.append({"Verfahren": V.NAMEN[v], "Aktualisierungen bis 1 %": anzahl(z["t"]), "bestes α": alpha_text(z["alpha"]) + (" (Rand)" if z["rand"] else ""),
                         "β/α": komma(z["beta_rel"], 2 if z["beta_rel"] < 1 else 0) if v in ("tdc", "gtd2") else "-",
                         "α erreicht 1 % von/bis": f"{alpha_text(z['alpha_min'])} bis {alpha_text(z['alpha_max'])}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Gesucht über α von 2⁻¹³ bis 2, bei TDC und GTD2 zusätzlich β/α von 0,25 bis 64. Zählt erwartete Aktualisierungen, keine Übergänge. "
               f"„α erreicht 1 % von/bis“ zählt nur α, die das innerhalb von {anzahl(V.T_MAX)} Aktualisierungen schaffen: Kleinere α können trotzdem "
               "konvergieren, nur zu langsam.")

st.markdown("---")

# --- E3: Stichproben -----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Mit Stichproben")
st.caption(
    "Jetzt je Schritt nur **ein Übergang**. 100 Läufe sind vorgerechnet, dazu Ihr eigener Lauf mit dem Zufalls-Seed aus der Seitenleiste. Lager: Platz aus der "
    "Datenverteilung ziehen, ein Schritt (Emphatic-TD: ganze Fahrten ab dem gezogenen Platz, damit dieselbe Betonung entsteht, aber andere Daten). Baird: eine Bahn "
    "der Verhaltenspolitik mit Wichtung. TDC: β = α."
)
col1, col2 = st.columns(2)
with col1:
    e3 = st.radio("Verfahren", options=C.VERFAHREN_WAHL, key="e3_verfahren", format_func=V.NAMEN.get, horizontal=True)
with col2:
    e3_alpha = st.select_slider("Schrittmaß der Stichproben", options=C.ALPHAS_STICH, key="e3_alpha", format_func=alpha_text)
punkte_t, q10, med, q90, _, punktfehler, startfehler = T.band(beispiel, e3, e3_alpha)
einzel = _einzellauf(beispiel, e3, e3_alpha, int(seed))
ende = punkte_t[-1]
kind, text = ev.verdict_stich(e3, e3_alpha, med[-1], q10[-1], q90[-1], startfehler, punktfehler, ende)
getattr(st, kind)(text)
st.plotly_chart(G.build_band(punkte_t, q10, med, q90, einzel, punktfehler, startfehler, e3), width="stretch", key="band_chart")
st.caption(f"Ihr Lauf (Zufalls-Seed {int(seed)}) endet nach {anzahl(ende)} Übergängen bei einem Wertfehler von {fz(einzel[ende])}.")
if beispiel.startswith("baird"):
    k = T.laden()["etd_klein"]
    reihen = [z["median"] for z in T.etd_seeds().values()]
    st.caption(
        f"Emphatic-TD auf Baird (Belohnung 0), Start 5,32: Bei α = 2⁻¹⁰ liegt der Median nach 20 000 Übergängen über fünf Zufalls-Seeds zu je 100 Läufen zwischen "
        f"{fz(min(reihen), 0)} und {fz(max(reihen), 0)}. Auch α = 2⁻²⁰ hilft nicht: Median {fz(k['median'])}, noch über dem Start."
    )

st.markdown("---")

# --- E4: Bellman-Fehler --------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Warum nicht einfach den Bellman-Fehler verkleinern?")
st.markdown(
    "**A-presplit** (nach Sutton und Barto, Abschnitt 11.5): Eine Fahrt beginnt in **A1** oder **A2**. Von A1 geht es nach B und dann mit Belohnung 1 zu Ende, von A2 "
    "nach C mit Belohnung 0. Der Lerner sieht A1 und A2 als denselben Zustand A, B und C unterscheidet er. Für B und C gibt es also eigene, richtige Gewichte (1 und 0)."
)
q = st.slider("Anteil q der Fahrten, die in A1 beginnen", *bounds("e4_q"), step=0.05, key="e4_q")
pp = ev.presplit_punkte(float(q))
kind, text = ev.verdict_presplit(float(q), pp)
getattr(st, kind)(text)
st.plotly_chart(G.build_werte_presplit(pp), width="stretch", key="presplit_chart")
st.caption(
    "Solange B und C verschiedene Werte haben, kann der Bellman-Fehler an A1 und A2 nicht zugleich null sein. Um ihn zu verkleinern, rückt der Residual-Gradient B und C "
    "auf A zu. TD tut das nicht, weil es B und C nur aus dem Ende der Fahrt lernt."
)
st.markdown(
    "**Zweiter Haken: die Stichprobe.** Der Residual-Gradient braucht für den Bellman-Fehler zwei unabhängige Folgezustände aus demselben Zustand. Mit nur einem "
    "Folgezustand je Übergang verkleinert er den mittleren quadratischen **TD-Fehler**. Ohne Zufall ist das dasselbe; mit Rutschen (der Roboter bleibt mit "
    "Wahrscheinlichkeit p stehen) nicht."
)
c1, c2 = st.columns(2)
with c1:
    e4_lager = st.radio("Lager", options=tuple(C.RUTSCH_LAGER), key="e4_lager", format_func=C.RUTSCH_LAGER.get, horizontal=True)
with c2:
    e4_p = st.slider("Rutschen: Wahrscheinlichkeit p, stehen zu bleiben", *bounds("e4_p"), step=0.05, key="e4_p")
rp = ev.rutsch_punkte(e4_lager, float(e4_p))
kind, text = ev.verdict_rutschen(e4_lager, float(e4_p), rp)
getattr(st, kind)(text)
st.plotly_chart(G.build_rutsch(rp), width="stretch", key="rutsch_chart")

sync_query_params({
    "beispiel_wahl": beispiel, "alpha_wahl": alpha, "beta_wahl": beta, "seed_input": int(seed), "p2_slider": float(p2), "e1_verfahren": e1,
    "e3_verfahren": e3, "e3_alpha": e3_alpha, "e4_q": float(q), "e4_lager": e4_lager, "e4_p": float(e4_p),
})

st.markdown("---")
if st.button("📄 PDF-Kurzbericht erstellen"):
    st.session_state["pdf"] = ((beispiel, alpha, beta), baue_pdf(an, alpha, beta, _tempo(beispiel, alpha, beta)))
_pdf = st.session_state.get("pdf")
if _pdf is not None and _pdf[0] == (beispiel, alpha, beta):
    st.download_button("PDF herunterladen", data=_pdf[1], file_name="richtige-gradienten.pdf", mime="application/pdf")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| Schrittmaß passend | Auch die drei Verfahren können bei zu großem α in Erwartung davonlaufen (Experiment „Wie schnell?“ mit α = 1 und β/α = 1: auf Baird alle drei, im Lager 5 × 2 nur TDC). TDC läuft im Lager 5 × 2 auch bei zu kleinem β/α davon (mit 0,25 bei jedem α). |
| Aktualisierung in Erwartung | Mit Stichproben scheitert Emphatic-TD auf Baird (bei allen drei angebotenen Schrittmaßen); der Residual-Gradient verkleinert mit nur einem Folgezustand den TD-Fehler statt des Bellman-Fehlers. |
| Modell bekannt, ganze Fahrten | Emphatic-TD braucht die Betonung: aus Fahrten oder aus dem Modell. Einzelne, lose Übergänge genügen dafür nicht. |
| Stabil heißt richtig | Falsch: Im Lager 5 × 2 liegen die Punkte zwischen 0,86 und 2,62, die beste Darstellung bei 0,57. |
| TDRC statt TDC (mit β = 1) | TDRC (Ghiassian u. a. 2020; nicht im Original gelesen) ist auf Baird schneller, läuft im Lager 5 × 2 aber auch in Erwartung davon. |
| Lineare Näherung, feste Zielpolitik | Netze und Steuern (Maximum über Aktionen) sind nicht Gegenstand; die Theorie dazu ist hier nicht geprüft. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die Merkmale $\Phi$ (eine Zeile je Zustand), die Übergänge $P$ der bewerteten Politik, die Belohnungen $r$ und die **Datenverteilung** $d$
(woher die Aktualisierungen kommen). Gesucht sind Gewichte $w$, sodass $\hat v = \Phi w$ den wahren Werten $v = (I-\gamma P)^{-1} r$ nahe ist. Kein Verfahren kennt $v$.

| Symbol | Bedeutung |
|---|---|
| $\Phi, w$ | Merkmale, gelernte Gewichte |
| $P, r, \gamma$ | Übergänge, Belohnungen, Diskontfaktor |
| $d, D$ | Datenverteilung; $D = \mathrm{diag}(d)$ |
| $X$ | $\Phi - \gamma P\Phi$ (Merkmal minus erwartetes Folgemerkmal) |
| $\alpha, \beta$ | Schrittmaße der Gewichte $w$ und des zweiten Vektors $v_2$ |
| $m$ | Betonung des Emphatic-TD |

**Aktualisierungen in Erwartung.**

$$\text{TD:}\quad w \mathrel{+}= \alpha\,(b - A w), \qquad A = \Phi^\top D X,\ \ b = \Phi^\top D r$$

$$\text{Residual-Gradient:}\quad w \mathrel{+}= \alpha\, X^\top D\,(r - X w)$$

$$\text{TDC:}\quad w \mathrel{+}= \alpha\,(b - A w - \gamma (P\Phi)^\top D \Phi\, v_2), \qquad v_2 \mathrel{+}= \beta\,(b - A w - \Phi^\top D \Phi\, v_2)$$

$$\text{Emphatic-TD:}\quad w \mathrel{+}= \alpha\, \Phi^\top \mathrm{diag}(m)\,(r - X w), \qquad m = (I - \gamma P^\top)^{-1} d$$

**Lösungspunkte.** TD und TDC: $A w = b$ (bei TD läuft die Iteration davon, wenn ein Eigenwert von $A$ negativen Realteil hat). Residual-Gradient: die kleinsten quadratischen
Residuen $\min_w \sum_s d(s)\,(r - Xw)_s^2$. Emphatic-TD: $\Phi^\top \mathrm{diag}(m) X w = \Phi^\top (m \odot r)$. Mit nur einem Folgezustand je Übergang minimiert der
Residual-Gradient dagegen $\sum_{s,s'} d(s)P(s,s')\,(r + \gamma \hat v(s') - \hat v(s))^2$.

**Literatur.** Baird (1995), *Residual Algorithms* (nur Kurzfassung gelesen). Sutton und Barto, *Reinforcement Learning*, 2. Auflage, Abschnitte 11.2, 11.5, 11.7, 11.8 (Textfassung in Teilen gelesen).
Sutton u. a. (2009), TDC und GTD2 (nicht im Original gelesen). Sutton, Mahmood, White (2016), Emphatic TD (Zusammenfassung gelesen). Ghiassian u. a. (2020), TDRC (Zusammenfassung gelesen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
