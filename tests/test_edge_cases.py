"""Ränder: Schwelle p = 0,8, p = 0 und 1, q an den Rändern, Rutschen 0 und 0,5, extreme Schrittmaße, PDF und Bilder."""

import math

import numpy as np
import pytest

import gtd_constants as C
import gtd_evaluation as ev
import gtd_pdf_export as pdf
import gtd_stich as S
import gtd_verfahren as V
import gtd_visualization as G
import gtd_welt as W


@pytest.mark.parametrize("p", [0.0, 0.5, 0.79, 0.8, 0.81, 1.0])
def test_zwei_zustaende_an_den_raendern(p):
    punkte = ev.zwei_punkte(p)
    assert (punkte["td"] is None) == (p == 0.8)
    assert 0 <= punkte["rg"] <= 0.51 and 0.4 < punkte["etd"] < 0.7
    art, text = ev.verdict_zwei(p, punkte)
    assert art in ("info", "warning") and "nan" not in text and "inf" not in text


def test_p_gleich_null_und_eins_von_hand():
    """p = 0: alle Aktualisierungen in Zustand 2, also 2w = 1. p = 1: nur Zustand 1, TD: A = −1, b = 0, Fixpunkt 0; RG: (w − 2w)² minimal bei w = 0."""
    assert ev.zwei_punkte(0.0)["td"] == pytest.approx(0.5) and ev.zwei_punkte(0.0)["rg"] == pytest.approx(0.5)
    assert ev.zwei_punkte(1.0)["td"] == pytest.approx(0.0) and ev.zwei_punkte(1.0)["rg"] == pytest.approx(0.0)


@pytest.mark.parametrize("q", [C.Q_MIN, 0.5, C.Q_MAX])
def test_presplit_von_hand(q):
    """Residual-Gradient: A = q, B = (1 + q)/2, C = q/2. TD und beste Darstellung: A = q, B = 1, C = 0."""
    pp = ev.presplit_punkte(q)
    assert pp["rg"]["w"] == pytest.approx([q, (1 + q) / 2, q / 2])
    assert pp["td"]["w"] == pytest.approx([q, 1.0, 0.0], abs=1e-9)
    assert pp["beste"]["w"] == pytest.approx([q, 1.0, 0.0], abs=1e-9)
    assert pp["rg"]["fehler"] > pp["td"]["fehler"]


@pytest.mark.parametrize("lager", ["3x2", "5x2"])
def test_rutschen_an_den_raendern(lager):
    null = ev.rutsch_punkte(lager, 0.0)
    assert null["rg1"] == pytest.approx(null["rg"], abs=1e-9)
    halb = ev.rutsch_punkte(lager, C.RUTSCH_MAX)
    assert all(math.isfinite(x) for x in halb.values())
    assert halb["beste"] <= min(halb["rg"], halb["td"], halb["rg1"]) + 1e-9


@pytest.mark.parametrize("name", W.BEISPIELE)
def test_extreme_schrittmasse_liefern_keine_nan(name):
    a = W.aufgabe(name)
    for alpha in (min(C.ALPHAS), max(C.ALPHAS)):
        for v in C.VERFAHREN_WAHL:
            kurve = V.verlauf(a, v, alpha, 1.0, [0, 1, 10, 10 ** 6])
            assert not any(math.isnan(e) for e in kurve)
            assert V.tempo(a, v, alpha)[0] in ("ok", "davon", "nicht_erreicht")


def test_stichprobe_bei_davonlaufen_meldet_unendlich_und_nicht_nan():
    a = W.aufgabe("baird0")
    out, _ = S.lauf(a, "rg", 2.0, 5000, np.arange(2), 1, {5000})
    assert all(e == float("inf") for e in out[5000])
    assert S.einzellauf(a, "rg", 2.0, 5000, 1, {100, 5000})[5000] == float("inf")


def test_stichprobe_haengt_nicht_an_der_stapelgroesse(monkeypatch):
    """Der Zufall hängt nur von (Seed, Strom, Lauf, Schritt) ab: andere Blockgröße, gleiche Ergebnisse."""
    a = W.aufgabe("lager3x2")
    vorher, _ = S.lauf(a, "tdc", 2.0 ** -6, 500, np.arange(3), 4, {500})
    monkeypatch.setattr(S, "BLOCK", 37)
    nachher, _ = S.lauf(a, "tdc", 2.0 ** -6, 500, np.arange(3), 4, {500})
    assert np.array_equal(vorher[500], nachher[500])


@pytest.mark.parametrize("name", W.BEISPIELE)
def test_bilder_und_pdf_fuer_jedes_beispiel(name):
    an = ev.analyse(name)
    G.build_lager(name)
    G.build_punkte(an)
    for v in C.VERFAHREN_WAHL:
        G.build_werte(an, v)
    daten = pdf.baue_pdf(an, 1.0, 0.25, ev.tempo_zeilen(name, 1.0, 0.25))
    assert daten.startswith(b"%PDF") and len(daten) > 800
