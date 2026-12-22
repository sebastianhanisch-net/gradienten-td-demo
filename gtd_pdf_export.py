"""PDF-Kurzbericht (fpdf2) zum gewählten Beispiel: Lösungspunkte und Tempo. Nur auf Klick erzeugt."""

from fpdf import FPDF
from fpdf.enums import XPos, YPos

import gtd_constants as C
import gtd_evaluation as ev
import gtd_verfahren as V

ERSATZ = {"−": "-", "–": "-", "⁻": "^-", "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
          "·": "*", "α": "alpha", "β": "beta", "γ": "gamma", "„": '"', "“": '"', "×": "x", "≤": "<="}


def latin1(text: str) -> str:
    for k, v in ERSATZ.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _zeile(pdf, text, stil="", groesse=10):
    pdf.set_font("helvetica", stil, groesse)
    pdf.multi_cell(0, 6, latin1(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def baue_pdf(an: ev.Analyse, alpha: float, beta_rel: float, tempo: dict) -> bytes:
    pdf = FPDF()
    pdf.set_compression(False)
    pdf.add_page()
    _zeile(pdf, "Richtige Gradienten", "B", 16)
    _zeile(pdf, f"Beispiel: {C.BEISPIEL_NAMEN[an.beispiel]}")
    pdf.ln(3)
    _zeile(pdf, "Wertfehler an den Lösungspunkten", "B", 12)
    for k, name in (("start", "gar nicht lernen"), ("beste", "beste Darstellung"), ("etd", "Emphatic-TD"), ("rg", "Residual-Gradient"), ("tdc", "TDC"),
                    ("td", "TD-Fixpunkt (nie erreicht)" if an.td_davon else "TD")):
        _zeile(pdf, f"{name}: {ev.fz(an.start if k == 'start' else an.punkte[k], 4)}")
    pdf.ln(3)
    _zeile(pdf, f"Erwartete Aktualisierungen bis 1 % des Anfangsabstands, alpha = {ev.alpha_text(alpha)}, beta/alpha = {ev.komma(beta_rel, 2)}", "B", 12)
    for v in C.VERFAHREN_WAHL:
        status, t = tempo[v]
        _zeile(pdf, f"{V.NAMEN[v]}: " + (ev.anzahl(t) if status == "ok" else "läuft davon" if status == "davon" else "nicht erreicht"))
    pdf.ln(3)
    _zeile(pdf, "Alle Zahlen sind über die Datenverteilung gemittelte (erwartete) Aktualisierungen mit linearer Näherung in diesem Beispiel.", "I", 9)
    return bytes(pdf.output())
