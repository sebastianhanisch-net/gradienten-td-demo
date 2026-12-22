"""Jede Zahl aus README und App-Text, neu gerechnet oder aus der vorgerechneten Tabelle (die `test_tabelle.py` gegen den Code hält).
Gerundet verglichen wie im Text; bei Zahlen, die an Rundung hängen (Stichproben, Zählschritte), mit Band."""

import itertools
from pathlib import Path

import numpy as np
import pytest

import gtd_evaluation as ev
import gtd_messung as M
import gtd_tabelle as T
import gtd_verfahren as V
import gtd_welt as W

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def _f(a, verfahren):
    return float(V.wertfehler(a, V.loesungspunkt(a, verfahren)))


def test_loesungspunkte(aufgaben):
    a = aufgaben["lager5x2"]
    assert [round(_f(a, v), 2) for v in ("beste", "etd", "rg", "tdc", "td")] == [0.57, 0.86, 1.81, 2.62, 2.62]
    assert round(float(V.wertfehler(a, a.w0)), 2) == 1.73
    for name, start in (("lager3x2", 1.70), ("baird0", 5.32), ("baird1", 104.33)):
        b = aufgaben[name]
        assert round(float(V.wertfehler(b, b.w0)), 2) == start, name
        for v in ("td", "rg", "tdc", "etd", "beste"):
            assert _f(b, v) == pytest.approx(0.0, abs=1e-6), (name, v)


def test_lager_anteile(aufgaben):
    """„zusammen 93 %“ und „96 %“ an den drei Plätzen."""
    for name, anteil in (("lager5x2", 93), ("lager3x2", 96)):
        a = aufgaben[name]
        heiss = sorted(a.d)[-3:]
        assert round(100 * sum(heiss)) == anteil
    assert aufgaben["lager3x2"].k == 5 and np.linalg.matrix_rank(aufgaben["lager3x2"].phi) == 4


def test_lager_ist_ausgesucht():
    l = W.lager(5, 2, 2)
    phi = W.lager_merkmale(l)
    mengen = list(itertools.combinations(range(l.n), 3))
    kippt = sum(M.kleinster_realteil(phi, phi - l.P @ phi, W.lager_verteilung(l, [l.zellen[i] for i in c], 0.9)) < M.INSTABIL_AB for c in mengen)
    assert (kippt, len(mengen)) == (9, 84)


def test_lagerfaelle():
    fa = T.faelle()
    s = fa["summe"]
    assert (s["gesamt"], s["kippt"]) == (111224, 1062)
    assert (s["schlechter"]["td"], s["schlechter"]["rg"], s["schlechter"]["etd"], s["schlechter"]["beste"]) == (265, 130, 5, 0)
    linear = [t for k, t in fa["teile"].items() if k.startswith("linear")]
    gang = [t for k, t in fa["teile"].items() if k.startswith("gang+tiefe")]
    assert sum(t["kippt"] for t in linear) == 437 and sum(t["kippt"] for t in gang) == 625
    assert all(n == 0 for t in gang for n in t["schlechter"].values())


@pytest.mark.parametrize("beispiel,erwartet", [
    ("lager5x2", (1065, 2692, 77)), ("lager3x2", (1159, 1455, 61)), ("baird0", (605526, 604973, 2)), ("baird1", (772336, 771584, 15))])
def test_tempo_bei_gleichem_schrittmass(beispiel, erwartet):
    zeilen = ev.tempo_zeilen(beispiel, 0.25, 1.0)
    for v, t in zip(("rg", "tdc", "etd"), erwartet):
        assert zeilen[v][0] == "ok" and zeilen[v][1] == pytest.approx(t, rel=0.005), (beispiel, v)


def test_bestes_schrittmass():
    l = T.bestes("lager5x2")
    assert (l["rg"]["t"], l["rg"]["alpha"], l["rg"]["rand"]) == (132, 2.0, True)
    assert (l["tdc"]["t"], l["gtd2"]["t"], l["etd"]["t"]) == (pytest.approx(1356, rel=0.01), pytest.approx(322, rel=0.01), 19)
    b = T.bestes("baird0")
    assert b["rg"]["t"] == pytest.approx(302762, rel=0.005) and b["tdc"]["t"] == pytest.approx(302693, rel=0.005)
    assert b["tdc"]["beta_rel"] == 4.0 and b["etd"]["t"] == 2
    assert min(V.ALPHA_GITTER) == 2.0 ** -13 and max(V.ALPHA_GITTER) == 2.0 and (min(V.BETA_GITTER), max(V.BETA_GITTER)) == (0.25, 64)


def test_tdc_auf_baird_haengt_am_schrittmass(aufgaben):
    a = aufgaben["baird0"]
    assert round(float(V.verlauf(a, "tdc", 0.005, 10.0, [10 ** 6])[0]), 2) == 1.72          # α = 0,005, β = 0,05
    assert V.tempo(a, "tdc", 0.5, 4.0)[1] == pytest.approx(302693, rel=0.005)
    assert V.tempo(a, "tdc", 0.5, 1.0) == ("davon", None)


@pytest.mark.parametrize("beispiel,alpha,beta_rel", [
    ("lager5x2", 2.0 ** -6, 0.25), ("lager5x2", 2.0 ** -10, 0.25), ("baird0", 2.0 ** -10, 1.0), ("baird0", 2.0 ** -6, 0.25)])
def test_kein_schlechterer_punkt_ohne_konvergenz_am_punkt(beispiel, alpha, beta_rel):
    """Fälle, in denen früher „läuft zum schlechteren Punkt“ mit dem Wert nach 1 Mio. Aktualisierungen stand (TDC läuft davon oder ist noch nicht am Punkt)."""
    an = ev.analyse(beispiel)
    ts, kurven = ev.kurven(beispiel, alpha, beta_rel)
    tal = ev.fruehes_tal(ts, kurven["tdc"], an.start)
    assert tal is not None
    text = ev.verdict_tempo(ev.tempo_zeilen(beispiel, alpha, beta_rel), alpha, beta_rel, tdc_tal=tal, tdc_ende=kurven["tdc"][-1],
                            tdc_punkt=an.punkte["tdc"], start=an.start)[1]
    assert "schlechteren Punkt" not in text


def test_caption_baird_hunderttausende_bis_millionen(aufgaben):
    """„Mindestens Hunderttausende, bei kleinem α Millionen“: das schnellste Schrittmaß der Regler (α = 0,5, β/α = 4) und ein kleines."""
    a = aufgaben["baird0"]
    for v in ("rg", "tdc"):
        assert 100_000 < V.tempo(a, v, 0.5, 4.0)[1] < 1_000_000
        assert V.tempo(a, v, 2.0 ** -6, 1.0)[1] > 1_000_000


def test_alpha_erreicht_ist_nicht_konvergiert(aufgaben):
    """Die Spalte „α erreicht 1 % von/bis“: Kleinere α laufen auf Baird nicht davon, sie sind nur zu langsam."""
    for v in ("rg", "tdc", "gtd2"):
        assert T.bestes("baird0")[v]["alpha_min"] > 2.0 ** -13
        for al in (2.0 ** -7, 2.0 ** -10, 2.0 ** -13):
            assert not V.laeuft_davon(aufgaben["baird0"], v, al)


def test_tdc_braucht_passendes_beta_verhaeltnis(aufgaben):
    """Lager 5 × 2 mit β/α = 0,25: TDC läuft bei jedem α von 2⁻¹⁶ bis 2 davon. Baird mit α = 0,5: nur β/α nahe 4 (vom Regler nur 4)."""
    assert all(V.laeuft_davon(aufgaben["lager5x2"], "tdc", 2.0 ** i, 0.25) for i in range(-16, 2))
    assert [V.laeuft_davon(aufgaben["baird0"], "tdc", 0.5, br) for br in (0.25, 1.0, 3.0, 4.0, 6.0, 16.0, 64.0)] == [True, True, True, False, True, True, True]


def test_alpha_eins_und_beta_eins_je_beispiel(aufgaben):
    """Tabelle „Wo die Annahmen enden“: mit α = 1 und β/α = 1 laufen auf Baird alle drei davon, im Lager 5 × 2 nur TDC."""
    for v, davon in (("rg", False), ("tdc", True), ("etd", False)):
        assert V.laeuft_davon(aufgaben["lager5x2"], v, 1.0, 1.0) == davon
        assert V.laeuft_davon(aufgaben["baird0"], v, 1.0, 1.0)


def test_tdc_kommt_an_der_guten_gegend_vorbei(aufgaben):
    a = aufgaben["lager5x2"]
    kurve = V.verlauf(a, "tdc", 0.5, 1.0, [10, 10 ** 6])
    assert [round(float(x), 2) for x in kurve] == [0.68, 2.62]


def test_alpha_eins_laeuft_davon(aufgaben):
    """„Mit α = 1 läuft TDC im Lager 5 × 2 davon, auf Baird auch Residual-Gradient und Emphatic-TD.“"""
    assert V.laeuft_davon(aufgaben["lager5x2"], "tdc", 1.0)
    for v in ("rg", "tdc", "etd"):
        assert V.laeuft_davon(aufgaben["baird0"], v, 1.0)


def test_emphatic_auf_baird():
    d = T.laden()
    median = T.band("baird0", "etd", 2.0 ** -10)[2][-1]
    assert median == pytest.approx(70.0, rel=0.02)
    for al in M.ALPHAS_STICH:                                                  # „bei allen drei geprüften Schrittmaßen“: Median nach 20 000 über dem Start
        m = T.band("baird0", "etd", al)[2][-1]
        assert m is None or m > 5.32, al
    reihen = [z["median"] for z in T.etd_seeds().values()]
    assert len(reihen) == 5 and round(min(reihen)) == 70 and round(max(reihen)) == 100
    assert round(d["etd_klein"]["median"], 2) == 5.51 and d["etd_klein"]["alpha"] == 2.0 ** -20
    assert d["etd_klein"]["median"] > 5.32


def test_stichproben_baird():
    for v in ("rg", "tdc"):
        for al in (2.0 ** -10, 2.0 ** -6):
            _, _, median, _, _, _, start = T.band("baird0", v, al)
            assert median[-1] < start
        assert T.band("baird0", v, 2.0 ** -3)[2][-1] is None                         # läuft bei 2^-3 davon (nicht endlich)


def test_stichproben_lager():
    med = lambda v: T.band("lager5x2", v, 2.0 ** -6)[2][-1]
    assert round(med("rg"), 2) == 1.81 and round(med("etd"), 2) == 0.85
    punkte, q10, median, q90, *_ = T.band("lager5x2", "tdc", 2.0 ** -6)
    assert (round(median[-1], 2), round(q10[-1], 2), round(q90[-1], 2)) == (2.38, 2.12, 2.72)
    assert med("td") / 1e6 == pytest.approx(5.1, abs=0.05)


def test_presplit():
    pp = ev.presplit_punkte(0.5)
    assert pp["rg"]["w"] == pytest.approx([0.5, 0.75, 0.25]) and round(pp["rg"]["fehler"], 2) == 0.40
    assert pp["td"]["w"] == pytest.approx([0.5, 1.0, 0.0], abs=1e-9) and round(pp["td"]["fehler"], 2) == round(pp["beste"]["fehler"], 2) == 0.35


def test_rutschen():
    k = ev.rutsch_punkte("3x2", 0.2)
    assert round(k["rg1"], 2) == 0.42 and round(k["rg"], 2) == 0.0
    g = ev.rutsch_punkte("5x2", 0.2)
    assert round(g["rg1"], 2) == 2.13 and round(g["rg"], 2) == 2.26


def test_tdrc(monkeypatch):
    b = T.bestes("baird0")
    assert b["tdrc"]["t"] == pytest.approx(11013, rel=0.005) and b["tdc"]["t"] == pytest.approx(302693, rel=0.005)
    assert T.bestes("lager5x2")["tdrc"] is None
    a = W.aufgabe("lager5x2")
    assert V.TDRC_REG == 1.0 and all(V.laeuft_davon(a, "tdrc", al) for al in V.ALPHA_GITTER)
    for reg, davon in ((0.0, False), (0.01, False), (0.03, False), (0.1, True), (0.3, True), (1.0, True), (3.0, True)):
        monkeypatch.setattr(V, "TDRC_REG", reg)
        assert V.laeuft_davon(a, "tdrc", 0.5) == davon, reg


def test_rutschen_ueber_alle_p():
    """Der Gegenfall gilt für dieses Lager bei jedem p > 0 des Reglers, das Lager 3 × 2 liegt überall andersherum."""
    for i in range(1, 11):
        p = i / 20
        g, k = ev.rutsch_punkte("5x2", p), ev.rutsch_punkte("3x2", p)
        assert g["rg1"] < g["rg"] and k["rg1"] > k["rg"], p


def test_zwei_zustaende():
    z = ev.zwei_punkte(0.9)
    assert [round(z[k], 2) for k in ("td", "rg", "etd", "beste")] == [-0.4, 0.15, 0.65, 0.6]
    y = ev.zwei_punkte(0.3)                      # hier liegt TD näher an der besten Darstellung als Emphatic-TD
    assert [round(y[k], 2) for k in ("td", "etd", "beste")] == [0.56, 0.54, 0.6]


@pytest.mark.parametrize("zahl", ["0,57", "0,86", "1,81", "2,62", "1,73", "111.224", "1062", "265-mal", "130-mal", "5-mal", "605.526", "302.693", "11.013",
                                  "1,72", "0,68", "70 bis 100", "5,51", "0,75 statt 1", "0,42", "2,13 gegen 2,26", "9 von 84"])
def test_die_zahlen_stehen_wirklich_im_readme(zahl):
    assert zahl in README
