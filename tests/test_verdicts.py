"""Verdikte als reine Funktionen: jede Klasse an von Hand gesetzten Zahlen, jede Zahl im Text geprüft."""

import pytest

import gtd_evaluation as ev


def _an(punkte, start=2.0, davon=True):
    return ev.Analyse("lager5x2", start, punkte, {k: [0.0] for k in punkte}, davon, [0.0], ("Z",))


def test_zahlformate():
    assert ev.komma(-0.0001, 2) == "0,00"
    assert ev.komma(-1.25, 2) == "−1,25"
    assert ev.fz(float("inf")) == "unendlich" and ev.fz(None) == "unendlich"
    assert ev.fz(1.321e49) == "1,3·10⁴⁹"
    assert ev.fz(0.0) == "0,00" and ev.fz(1e-7) == "unter 0,001"
    assert ev.fz(0.05) == "0,050" and ev.fz(104.333) == "104,33"
    assert ev.anzahl(9999) == "9999" and ev.anzahl(302693) == "302.693"
    assert ev.alpha_text(0.25) == "2⁻² = 0,25"
    assert ev.alpha_text(1.0) == "1" and ev.alpha_text(2.0) == "2"
    assert ev.alpha_text(2.0 ** -6) == "2⁻⁶ = 0,0156"
    assert ev.aufzaehlung(["A"]) == "A" and ev.aufzaehlung(["A", "B", "C"]) == "A, B und C"


def test_alle_gleich_nennt_exakt_und_davonlaufen():
    punkte = {"td": 0.0, "rg": 0.0, "tdc": 0.0, "etd": 0.0, "beste": 0.0}
    art, text = ev.verdict_ziel(_an(punkte, start=1.7))
    assert art == "info" and "**Alle gleich:**" in text and "exakt bei den wahren Werten" in text and "1,70" in text
    assert "Es läuft davon" in text
    art, text = ev.verdict_ziel(_an(punkte, davon=False))
    assert "Es läuft davon" not in text


def test_alle_gleich_aber_nicht_exakt():
    punkte = {k: 0.5 for k in ("td", "rg", "tdc", "etd", "beste")}
    text = ev.verdict_ziel(_an(punkte))[1]
    assert "bei einem Wertfehler von 0,50, so gut wie die beste Darstellung" in text


def test_jedes_hat_seinen_eigenen_punkt_mit_und_ohne_schlechter_als_nichts():
    punkte = {"beste": 0.5, "etd": 0.8, "rg": 1.8, "tdc": 2.6, "td": 2.6}
    art, text = ev.verdict_ziel(_an(punkte, start=1.7))
    assert art == "warning" and "**Residual-Gradient und TDC**" in text and "1,70" in text and "2,60" in text
    art, text = ev.verdict_ziel(_an(punkte, start=3.0))
    assert art == "info" and "Alle liegen unter dem Startfehler (3,00)" in text


def test_verdikt_je_punkt():
    an = _an({"beste": 0.5, "etd": 0.5, "rg": 1.8, "tdc": 2.6, "td": 2.6}, start=2.0)
    assert ev.verdict_punkt(an, "etd") == ("success", "Emphatic-TD (Lösungspunkt): Wertfehler **0,50**, so gut wie die beste Darstellung.")
    art, text = ev.verdict_punkt(an, "rg")
    assert art == "info" and "besser als der Start (2,00)" in text
    art, text = ev.verdict_punkt(an, "td")
    assert art == "warning" and "Fixpunkt, unerreicht" in text and "schlechter als gar nicht lernen (2,00)" in text


def test_tempo_verdikt_laeuft_und_laeuft_davon():
    z = {"rg": ("ok", 1065), "tdc": ("ok", 302693), "etd": ("ok", 77), "td": ("davon", None)}
    art, text = ev.verdict_tempo(z, 0.25, 1.0)
    assert art == "success" and "nach 1065" in text and "302.693" in text and "nach 77" in text and "Semi-Gradient-TD läuft davon" in text
    z["tdc"] = ("davon", None)
    art, text = ev.verdict_tempo(z, 1.0, 1.0)
    assert art == "warning" and "**TDC läuft davon.**" in text and "nach 1065" in text and "TDC läuft davon (erwartete" not in text
    z["rg"] = z["etd"] = ("davon", None)
    text = ev.verdict_tempo(z, 1.0, 1.0)[1]
    assert "**Residual-Gradient, TDC und Emphatic-TD laufen davon.**" in text and "Bis 1 %" not in text
    z = {"rg": ("nicht_erreicht", None), "tdc": ("ok", 1), "etd": ("ok", 1), "td": ("ok", 3)}
    text = ev.verdict_tempo(z, 0.25, 64.0)[1]
    assert "nicht innerhalb von 16.777.216" in text and "β/α = 64" in text


def test_tempo_verdikt_nennt_die_zwischenstufe():
    z = {v: ("ok", 5) for v in ("td", "rg", "tdc", "etd")}
    text = ev.verdict_tempo(z, 0.25, 1.0, tdc_tal=(0.62, 42), tdc_ende=2.62, tdc_punkt=2.62, start=1.73)[1]
    assert "nach 42 Aktualisierungen" in text and "0,62" in text and "läuft dann zum schlechteren Punkt (2,62)" in text


def test_tempo_verdikt_zwischenstufe_ohne_schlechteren_punkt():
    """Der Satz „läuft zum schlechteren Punkt“ braucht: TDC konvergiert, Kurve am Ende am Lösungspunkt, Punkt schlechter als die Zwischenstufe."""
    z = {v: ("ok", 5) for v in ("td", "rg", "tdc", "etd")}
    z["tdc"] = ("davon", None)          # läuft davon: kein Zusatz
    text = ev.verdict_tempo(z, 2.0 ** -6, 0.25, tdc_tal=(0.61, 284), tdc_ende=1.6e79, tdc_punkt=2.62, start=1.73)[1]
    assert "unterwegs" not in text and "schlechteren Punkt" not in text
    for status in (("nicht_erreicht", None), ("ok", 9_652_988)):      # noch nicht am Punkt: nur der Wert am Ende der Kurve
        z["tdc"] = status
        text = ev.verdict_tempo(z, 2.0 ** -10, 1.0, tdc_tal=(0.98, 2514), tdc_ende=1.89, tdc_punkt=0.0, start=5.32)[1]
        assert "schlechteren Punkt" not in text and "steht nach 1.000.000 Aktualisierungen bei 1,89" in text
    z["tdc"] = ("ok", 100)              # am Punkt, aber der Punkt ist nicht schlechter als die Zwischenstufe
    text = ev.verdict_tempo(z, 0.25, 1.0, tdc_tal=(0.9, 42), tdc_ende=0.0, tdc_punkt=0.0, start=5.32)[1]
    assert "schlechteren Punkt" not in text


def test_tempo_verdikt_grund_des_davonlaufens():
    z = {"rg": ("davon", None), "tdc": ("ok", 5), "etd": ("ok", 5), "td": ("davon", None)}
    text = ev.verdict_tempo(z, 1.0, 1.0)[1]
    assert "Das Schrittmaß ist dafür zu groß" in text and "β/α passen" not in text
    z["tdc"] = ("davon", None)
    text = ev.verdict_tempo(z, 0.25, 0.25)[1]
    assert "α oder β/α passen dafür nicht" in text and "zu groß" not in text


def test_fruehes_tal():
    assert ev.fruehes_tal([0, 1, 2, 3], [2.0, 1.0, 0.5, 2.6], start=1.7) == (0.5, 2)
    assert ev.fruehes_tal([0, 1, 2], [2.0, 1.0, 0.9], start=1.7) is None                # Kurve endet (fast) am Tief
    assert ev.fruehes_tal([0, 1, 2], [2.0, 1.0, float("inf")], start=1.7) is None


@pytest.mark.parametrize("median,q90,start,punkt,klasse", [
    (None, None, 5.0, 0.0, "scheitert"),
    (float("inf"), float("inf"), 5.0, 0.0, "scheitert"),
    (70.0, 374.0, 5.32, 0.0, "scheitert"),
    (2.5, 3.4, 1.73, 2.62, "streut"),
    (2.38, 2.72, 1.73, 2.62, "am Punkt"),
    (0.63, 0.63, 1.73, 2.62, "unterwegs"),
    (1.92, 1.92, 5.32, 0.0, "unterwegs"),
    (1e-15, 2e-15, 1.7, 0.0, "am Punkt"),
    (0.84, None, 1.73, 0.86, "streut"),
])
def test_stichproben_klassen(median, q90, start, punkt, klasse):
    assert ev.stich_klasse(median, q90, start, punkt) == klasse


def test_stichproben_verdikt_texte():
    art, text = ev.verdict_stich("etd", 2.0 ** -10, 70.0, 10.4, 374.0, 5.32, 0.0, 20000)
    assert art == "warning" and "**Scheitert.**" in text and "70,00" in text and "374,00" in text and "20.000" in text
    art, text = ev.verdict_stich("td", 2.0 ** -6, 1.3e33, 1e31, 1e34, 5.32, 0.0, 20000)
    assert art == "warning" and "**Läuft davon.**" in text and "in Erwartung" in text
    assert ev.verdict_stich("tdc", 2.0 ** -6, 2.38, 2.12, 2.72, 1.73, 2.618, 20000)[0] == "success"
    assert "**Streut.**" in ev.verdict_stich("tdc", 2.0 ** -3, 2.5, 1.55, 3.47, 1.73, 2.618, 20000)[1]
    assert "**Noch unterwegs.**" in ev.verdict_stich("rg", 2.0 ** -6, 1.92, 1.92, 1.92, 5.32, 0.0, 20000)[1]


def test_zwei_zustaende_verdikt():
    art, text = ev.verdict_zwei(0.7, {"td": 1.2, "rg": 0.32, "etd": 0.61, "beste": 0.6})
    assert art == "info" and "w = 1,20" in text and "nicht davon" in text
    art, text = ev.verdict_zwei(0.9, {"td": -0.4, "rg": 0.15, "etd": 0.65, "beste": 0.6})
    assert art == "warning" and "**Semi-Gradient-TD läuft davon.**" in text and "−0,40" in text
    art, text = ev.verdict_zwei(0.8, {"td": None, "rg": 0.25, "etd": 0.62, "beste": 0.6})
    assert art == "warning" and "gar keinen Fixpunkt" in text


def test_rutsch_verdikt_drei_faelle():
    art, text = ev.verdict_rutschen("3x2", 0.0, {"rg": 0.0, "rg1": 0.0, "td": 0.0, "beste": 0.0})
    assert art == "info" and "Ohne Zufall" in text
    art, text = ev.verdict_rutschen("3x2", 0.2, {"rg": 0.0, "rg1": 0.42, "td": 0.0, "beste": 0.0})
    assert art == "warning" and "etwas anderes" in text and "0,42" in text
    art, text = ev.verdict_rutschen("5x2", 0.2, {"rg": 2.26, "rg1": 2.13, "td": 3.27, "beste": 0.71})
    assert art == "info" and "Gegenfall" in text


def test_presplit_verdikt():
    pp = {"td": {"w": [0.5, 1.0, 1e-17], "fehler": 0.35}, "rg": {"w": [0.5, 0.75, 0.25], "fehler": 0.4}, "beste": {"w": [0.5, 1.0, 0.0], "fehler": 0.35}}
    art, text = ev.verdict_presplit(0.5, pp)
    assert art == "warning" and "B = 0,75 statt 1" in text and "C = 0,25 statt 0" in text and "C = 0,00" in text
