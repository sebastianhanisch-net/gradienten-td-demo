"""Kennzahlen und Verdikte. Die `verdict_*`-Funktionen sind rein (Zahlen hinein, (Art, Text) heraus): die App ruft st.<Art>(Text), der Test prüft sie."""

import math
from dataclasses import dataclass

import numpy as np

import gtd_constants as C
import gtd_verfahren as V
import gtd_welt as W

GLEICH = 1e-6          # Lösungspunkte mit so wenig Abstand im Wertfehler (relativ zum Startfehler + 1) gelten als gleich
NAH_STICH = 0.1        # Stichproben: „am Lösungspunkt“, wenn der Median höchstens um diesen Anteil von max(Start, Punkt) abweicht
HOCH = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def komma(x, stellen=2):
    s = f"{x:.{stellen}f}"
    if float(s) == 0:
        s = s.lstrip("-")                 # nie „−0,00“
    return s.replace(".", ",").replace("-", "−")


def aufzaehlung(namen):
    return namen[0] if len(namen) == 1 else f"{', '.join(namen[:-1])} und {namen[-1]}"


def fz(x, stellen=2):
    """Zahl für Texte: Dezimalkomma; sehr große als Zehnerpotenz, nicht endliche als „über 10¹⁵⁰“, winzige positive als „unter 0,001“."""
    if x is None or not math.isfinite(x):
        return "unendlich"
    if x != 0 and abs(x) >= 1e5:
        e = int(math.floor(math.log10(abs(x))))
        return f"{komma(x / 10 ** e, 1)}·10{str(e).translate(HOCH)}"
    if 0 < abs(x) < 0.001:
        return "unter 0,001"
    if stellen == 2 and 0 < abs(x) < 0.1:
        stellen = 3
    return komma(x, stellen)


def anzahl(t):
    """Ganze Zahl mit Tausenderpunkt (ab 10 000)."""
    return f"{t:,}".replace(",", ".") if t >= 10000 else str(t)


def alpha_text(a):
    if a < 1 and math.log2(a).is_integer():
        return f"2{str(int(math.log2(a))).translate(HOCH)} = {komma(a, max(2, -int(math.log2(a))) if a >= 0.125 else 4)}"
    return komma(a, 0 if a == int(a) else 2)


@dataclass(frozen=True)
class Analyse:
    beispiel: str
    start: float
    punkte: dict          # Verfahren -> Wertfehler am Lösungspunkt (auch "beste")
    werte: dict           # Verfahren -> Werte je Zustand (Liste) am Lösungspunkt
    td_davon: bool        # erwartetes Semi-Gradient-TD läuft davon (auch bei winzigem Schrittmaß)
    wahr: list
    zustaende: tuple


def td_kippt(a):
    """Läuft das erwartete Semi-Gradient-TD bei kleinem Schrittmaß davon? (Eigenwert von A mit negativem Realteil, Null-Richtungen ausgenommen.)"""
    X, A, _, _, _ = V.bausteine(a)
    _, s, vt = np.linalg.svd(a.phi * np.sqrt(a.d)[:, None], full_matrices=False)
    basis = vt[s > 1e-9 * s[0]].T
    return bool(np.linalg.eigvals(basis.T @ A @ basis).real.min() < -1e-10)


def analyse(beispiel) -> Analyse:
    a = W.aufgabe(beispiel)
    punkte, werte = {}, {}
    for name in ("td", "rg", "tdc", "etd", "beste"):
        w = V.loesungspunkt(a, name)
        punkte[name] = float(V.wertfehler(a, w))
        werte[name] = [float(x) for x in a.phi @ w]
    return Analyse(beispiel, float(V.wertfehler(a, a.w0)), punkte, werte, td_kippt(a), [float(x) for x in a.v], a.zustaende)


def alle_gleich(an: Analyse):
    spanne = [an.punkte[k] for k in ("td", "rg", "tdc", "etd", "beste")]
    return max(spanne) - min(spanne) <= GLEICH * (1.0 + an.start)


def verdict_ziel(an: Analyse) -> tuple[str, str]:
    """E1: Wohin laufen die Verfahren? Unterscheidet „alle gleich“ und „jedes hat seinen eigenen Punkt“, nennt Punkte, die schlechter sind als gar nicht lernen."""
    p = an.punkte
    if alle_gleich(an):
        wahr = "exakt bei den wahren Werten" if p["beste"] <= GLEICH * (1.0 + an.start) else f"bei einem Wertfehler von {fz(p['beste'])}, so gut wie die beste Darstellung"
        stabil = " Semi-Gradient-TD erreicht diesen Punkt nie: Es läuft davon." if an.td_davon else ""
        return "info", (f"**Alle gleich:** Residual-Gradient, TDC, Emphatic-TD und der TD-Fixpunkt liegen {wahr} (Start ohne Lernen: {fz(an.start)}).{stabil} "
                        "Hier entscheidet nicht das Ziel, sondern das Tempo (nächstes Experiment).")
    schlechter = [n for n, k in (("Emphatic-TD", "etd"), ("Residual-Gradient", "rg"), ("TDC", "tdc")) if p[k] > an.start + 1e-9]
    teile = (f"beste Darstellung {fz(p['beste'])}, Emphatic-TD {fz(p['etd'])}, Residual-Gradient {fz(p['rg'])}, TDC {fz(p['tdc'])} "
             f"(derselbe Punkt wie der {'nie erreichte ' if an.td_davon else ''}TD-Fixpunkt)")
    ende = (f" Schlechter als gar nicht lernen ({fz(an.start)}): **{' und '.join(schlechter)}**." if schlechter
            else f" Alle liegen unter dem Startfehler ({fz(an.start)}).")
    return ("warning" if schlechter else "info"), f"**Jedes hat seinen eigenen Punkt.** Wertfehler: {teile}.{ende}"


def verdict_punkt(an: Analyse, verfahren: str) -> tuple[str, str]:
    """E1: Einordnung des gewählten Verfahrens (Startfehler, beste Darstellung)."""
    p, e = an.punkte, an.punkte[verfahren]
    vorsatz = f"{V.NAMEN[verfahren]} ({'Fixpunkt, unerreicht' if verfahren == 'td' and an.td_davon else 'Lösungspunkt'}): Wertfehler **{fz(e)}**"
    tol = GLEICH * (1.0 + an.start)
    if e <= p["beste"] + tol:
        return "success", f"{vorsatz}, so gut wie die beste Darstellung."
    if e > an.start + 1e-9:
        return "warning", f"{vorsatz}: schlechter als gar nicht lernen ({fz(an.start)}); die beste Darstellung liegt bei {fz(p['beste'])}."
    return "info", f"{vorsatz}: besser als der Start ({fz(an.start)}), aber schlechter als die beste Darstellung ({fz(p['beste'])})."


# ---------------------------------------------------------------- E2 Tempo
def tempo_zeilen(beispiel, alpha, beta_rel):
    a = W.aufgabe(beispiel)
    out = {}
    for v in C.VERFAHREN_WAHL:
        status, t = V.tempo(a, v, alpha, beta_rel, t_max=V.T_MAX)
        out[v] = (status, t)
    return out


def kurven(beispiel, alpha, beta_rel):
    a = W.aufgabe(beispiel)
    ts = V.zeitpunkte(C.T_MAX_KURVE)
    return ts, {v: V.verlauf(a, v, alpha, beta_rel, ts) for v in C.VERFAHREN_WAHL}


def _tempo_satz(name, status_t):
    status, t = status_t
    if status == "ok":
        return f"{name} nach {anzahl(t)}"
    if status == "davon":
        return f"{name} läuft davon"
    return f"{name} nicht innerhalb von {anzahl(V.T_MAX)}"


def fruehes_tal(ts, kurve, start):
    """(Fehler, Zeitpunkt) der besten Zwischenstufe, falls die Kurve unterwegs deutlich besser ist als am Ende (mehr als 10 % des Startfehlers), sonst None."""
    endlich = [e for e in kurve if math.isfinite(e)]
    if not endlich or not math.isfinite(kurve[-1]):
        return None
    i = min(range(len(kurve)), key=lambda j: kurve[j])
    return (kurve[i], ts[i]) if kurve[-1] - kurve[i] > 0.1 * start and i > 0 else None


def tal_zusatz(status: str, tal, ende: float, punkt: float, start: float) -> str:
    """Satz zur Zwischenstufe von TDC. „Läuft zum schlechteren Punkt“ nur, wenn TDC konvergiert, die Kurve am Ende am Lösungspunkt liegt und dieser Punkt
    deutlich schlechter ist als die Zwischenstufe; läuft TDC davon, kein Zusatz; sonst wird nur der Wert am Ende der Kurve genannt."""
    if tal is None or status == "davon":
        return ""
    vorne = f" TDC liegt unterwegs (nach {anzahl(tal[1])} Aktualisierungen) schon bei einem Wertfehler von {fz(tal[0])}"
    if status == "ok" and abs(ende - punkt) <= 0.01 * start and punkt - tal[0] > 0.1 * start:
        return f"{vorne} und läuft dann zum schlechteren Punkt ({fz(punkt)})."
    return f"{vorne} und steht nach {anzahl(C.T_MAX_KURVE)} Aktualisierungen bei {fz(ende)}."


def verdict_tempo(zeilen: dict, alpha: float, beta_rel: float, tdc_tal=None, tdc_ende=None, tdc_punkt=None, start=None) -> tuple[str, str]:
    """E2: Wer läuft davon, wie viele Aktualisierungen bis 1 % Abstand. TD gehört zum Vergleich, seine Divergenz ist kein Fehler des Schrittmaßes."""
    namen = {"rg": "Residual-Gradient", "tdc": "TDC", "etd": "Emphatic-TD"}
    davon = [namen[v] for v in namen if zeilen[v][0] == "davon"]
    kopf = f"α = {alpha_text(alpha)}, β/α = {komma(beta_rel, 2 if beta_rel < 1 else 0)}: "
    zahlen = ", ".join(_tempo_satz(namen[v], zeilen[v]) for v in namen)
    td = "Semi-Gradient-TD läuft davon." if zeilen["td"][0] == "davon" else _tempo_satz("Semi-Gradient-TD", zeilen["td"]) + "."
    zusatz = tal_zusatz(zeilen["tdc"][0], tdc_tal, tdc_ende, tdc_punkt, start)
    if davon:
        rest = [_tempo_satz(namen[v], zeilen[v]) for v in namen if zeilen[v][0] != "davon"]
        rest = f"Bis 1 % des Anfangsabstands (erwartete Aktualisierungen): {', '.join(rest)}. " if rest else ""
        if zeilen["tdc"][0] == "davon":         # bei TDC kann auch ein zu kleines β/α die Ursache sein; ein kleineres α hilft dann nicht
            grund = "α oder β/α passen dafür nicht: „läuft nicht davon“ gilt nur für passende Schrittmaße (bei TDC auch für das Verhältnis β/α)."
        else:
            grund = "Das Schrittmaß ist dafür zu groß: „läuft nicht davon“ gilt nur für ein passendes Schrittmaß."
        return "warning", f"{kopf}**{aufzaehlung(davon)} {'läuft' if len(davon) == 1 else 'laufen'} davon.** {grund} {rest}{td}{zusatz}"
    return "success", (f"{kopf}Residual-Gradient, TDC und Emphatic-TD laufen nicht davon. Bis noch 1 % des Anfangsabstands zum eigenen Lösungspunkt fehlen "
                       f"(erwartete Aktualisierungen): {zahlen}. {td}{zusatz}")


# ---------------------------------------------------------------- E3 Stichproben
def stich_klasse(median, q90, start, punkt):
    """„scheitert“ (Median über Start und Punkt), „am Punkt“, „streut“ (Median am Punkt, 90-%-Wert weit darüber) oder „unterwegs“. median/q90 None = nicht endlich."""
    if median is None or not math.isfinite(median) or median > 1.1 * max(start, punkt):
        return "scheitert"
    tol = NAH_STICH * max(start, punkt)
    if abs(median - punkt) <= tol:
        return "streut" if (q90 is None or q90 - punkt > tol) else "am Punkt"
    return "unterwegs"


def verdict_stich(verfahren, alpha, median, q10, q90, start, punkt, T) -> tuple[str, str]:
    """E3: Was die 100 Läufe nach T Übergängen tun, gemessen am Lösungspunkt des Verfahrens und am Startfehler."""
    klasse = stich_klasse(median, q90, start, punkt)
    name = V.NAMEN[verfahren]
    zahlen = f"Median {fz(median)}, 10 bis 90 %: {fz(q10)} bis {fz(q90)} (Start {fz(start)}, Lösungspunkt {fz(punkt)})"
    kopf = f"{name}, α = {alpha_text(alpha)}, nach {anzahl(T)} Übergängen: {zahlen}."
    if klasse == "scheitert":
        if verfahren == "td":
            return "warning", f"**Läuft davon.** {kopf} Semi-Gradient-TD tut das auch in Erwartung."
        return "warning", f"**Scheitert.** {kopf} In Erwartung läuft es bei diesem Schrittmaß nicht davon, der Median der Läufe liegt trotzdem über dem Start."
    if klasse == "am Punkt":
        return "success", f"**Am Lösungspunkt.** {kopf}"
    if klasse == "streut":
        return "info", f"**Streut.** {kopf} Der Median ist am Punkt, ein Teil der Läufe liegt weit darüber."
    return "info", f"**Noch unterwegs.** {kopf} Der Median ist noch nicht am Lösungspunkt."


# ---------------------------------------------------------------- Zwei Zustände und E4
def zwei_punkte(p):
    """Gewicht w je Verfahren für zwei Zustände (Werte w und 2w); TD ist None, wenn A = 4 − 5p = 0."""
    a = W.zwei_aufgabe(p)
    td = None if abs(4 - 5 * p) < 1e-12 else 2 * (1 - p) / (4 - 5 * p)
    return {"td": td, "rg": float(V.loesungspunkt(a, "rg")[0]), "etd": float(V.loesungspunkt(a, "etd")[0]), "beste": float(V.loesungspunkt(a, "beste")[0])}


def verdict_zwei(p: float, punkte: dict) -> tuple[str, str]:
    """Zwei Zustände: unter p = 0,8 läuft TD auf seinen Punkt zu, darüber davon; Residual-Gradient und Emphatic-TD bleiben in jedem Fall beschränkt."""
    rg, etd = fz(punkte["rg"]), fz(punkte["etd"])
    wahr = f"(beste Darstellung w = {fz(punkte['beste'])}, wahre Werte 1 und 1)"
    if punkte["td"] is None:
        return "warning", f"p = 0,8: **Semi-Gradient-TD hat hier gar keinen Fixpunkt**, es läuft gleichmäßig davon. Residual-Gradient {rg}, Emphatic-TD {etd} {wahr}."
    if p < 0.8:
        return "info", (f"p = {komma(p)}: Semi-Gradient-TD läuft auf w = {fz(punkte['td'])} zu. Residual-Gradient {rg}, Emphatic-TD {etd} {wahr}. "
                        "Unter p = 0,8 läuft TD nicht davon, liegt aber nicht unbedingt nahe an der Wahrheit.")
    return "warning", (f"p = {komma(p)}: **Semi-Gradient-TD läuft davon.** Sein Fixpunkt {fz(punkte['td'])} stößt ab, er wird nie erreicht. "
                       f"Residual-Gradient ({rg}) und Emphatic-TD ({etd}) haben beschränkte Lösungspunkte {wahr}.")


def presplit_punkte(q):
    a = W.presplit_aufgabe(q)
    out = {}
    for name in ("td", "rg", "beste"):
        w = V.loesungspunkt(a, name)
        out[name] = {"w": [float(x) for x in w], "fehler": float(V.wertfehler(a, w))}
    return out


def verdict_presplit(q: float, punkte: dict) -> tuple[str, str]:
    """A-presplit: Der Residual-Gradient gibt B und C falsche Werte, obwohl sie mit den Gewichten darstellbar wären."""
    a_rg, b_rg, c_rg = punkte["rg"]["w"]
    a_td, b_td, c_td = punkte["td"]["w"]
    return "warning", (f"Anteil q = {komma(q)} der Fahrten beginnt in A1: **Der Residual-Gradient lernt B = {komma(b_rg)} statt 1 und C = {komma(c_rg)} statt 0** "
                       f"(A = {komma(a_rg)}), Wertfehler {fz(punkte['rg']['fehler'])}. Semi-Gradient-TD lernt A = {komma(a_td)}, B = {komma(b_td)}, C = {komma(c_td)}, "
                       f"Wertfehler {fz(punkte['td']['fehler'])}, so gut wie die beste Darstellung ({fz(punkte['beste']['fehler'])}).")


def rutsch_punkte(lagerart, p):
    a = W.lager_aufgabe(lagerart, rutschen=p)
    return {"rg": float(V.wertfehler(a, V.loesungspunkt(a, "rg"))),
            "rg1": float(V.wertfehler(a, V.einzelstichprobe_punkt(a))),
            "td": float(V.wertfehler(a, V.loesungspunkt(a, "td"))),
            "beste": float(V.wertfehler(a, V.loesungspunkt(a, "beste")))}


def verdict_rutschen(lagerart: str, p: float, punkte: dict) -> tuple[str, str]:
    """Residual-Gradient mit einer Stichprobe statt zwei: ohne Zufall dasselbe, mit Rutschen ein anderes Ziel, je nach Lager schlechter oder besser."""
    kopf = f"{C.RUTSCH_LAGER[lagerart]}, Rutschen p = {komma(p)}: eine Stichprobe {fz(punkte['rg1'])}, zwei Stichproben (Bellman-Fehler) {fz(punkte['rg'])}."
    diff = punkte["rg1"] - punkte["rg"]
    if abs(diff) <= 1e-6:
        return "info", f"{kopf} Ohne Zufall im Folgeplatz sind beide dasselbe."
    if diff > 0:
        return "warning", f"{kopf} **Mit nur einer Stichprobe minimiert der Residual-Gradient etwas anderes** (den TD-Fehler), und das liegt hier weiter von der Wahrheit."
    return "info", f"{kopf} Mit einer Stichprobe minimiert er etwas anderes (den TD-Fehler). Hier liegt das näher an der Wahrheit: ein Gegenfall, keine Regel."
