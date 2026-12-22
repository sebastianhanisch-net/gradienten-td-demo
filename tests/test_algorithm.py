"""Kern an von Hand nachgerechneten Fällen: Welt, Aktualisierungen, Lösungspunkte, Tempo."""

from fractions import Fraction as F

import numpy as np
import pytest

import gtd_verfahren as V
import gtd_welt as W


def test_lager5x2_entspricht_dem_von_hand_geschriebenen(hand):
    a = W.aufgabe("lager5x2")
    assert np.allclose(a.phi, [[float(x) for x in z] for z in hand.phi])
    assert np.allclose(a.r, [float(x) for x in hand.r])
    assert np.allclose(a.v, [float(x) for x in hand.v])
    assert np.allclose(a.d, [float(x) for x in hand.d])
    assert np.allclose(a.mu, [float(x) for x in hand.mu])
    for i in range(a.n):
        folge = np.flatnonzero(a.P[i])
        assert (hand.nach[i] is None and folge.size == 0) or list(folge) == [hand.nach[i]]


def test_wahre_werte_und_merkmale_der_beispiele(aufgaben):
    b0, b1, l32 = aufgaben["baird0"], aufgaben["baird1"], aufgaben["lager3x2"]
    assert np.allclose(b0.v, 0) and np.allclose(b1.v, -100)           # −1/(1 − 0,99)
    assert l32.k == 5 and np.linalg.matrix_rank(l32.phi) == 4         # 3 Gänge + 2 Tiefen, eine Summe doppelt
    assert np.allclose(l32.v, [-1.0, -1.0, -2.0, -2.0, -3.0])
    assert np.linalg.matrix_rank(b0.phi) == 7


def test_startfehler_von_hand(aufgaben):
    """Baird: Startwerte 2·1 + 1 = 3 (sechsmal) und 10 + 2·1 = 12; Lager: w = 0, Fehler = Wurzel aus dem mu-Mittel von v²."""
    assert V.wertfehler(aufgaben["baird0"], aufgaben["baird0"].w0) == pytest.approx(((6 * 9 + 144) / 7) ** 0.5)
    a = aufgaben["lager5x2"]
    assert V.wertfehler(a, a.w0) == pytest.approx(3.0 ** 0.5)


@pytest.mark.parametrize("p", [F(7, 10), F(79, 100), F(9, 10)])
def test_zwei_zustaende_handwerte(p):
    """Handbeispiel: A = 4 − 5p, b = 2(1 − p); Residual-Punkt 2(1 − p)/(4 − 3p); beste Darstellung 3/5 (gleiche Besuche)."""
    a = W.zwei_aufgabe(float(p))
    X, A, b, _, _ = V.bausteine(a)
    assert A[0, 0] == pytest.approx(float(4 - 5 * p))
    assert b[0] == pytest.approx(float(2 * (1 - p)))
    assert np.allclose(X[:, 0], [-1.0, 2.0])
    assert V.loesungspunkt(a, "rg")[0] == pytest.approx(float(2 * (1 - p) / (4 - 3 * p)))
    assert 0 < V.loesungspunkt(a, "rg")[0] < 1
    assert V.loesungspunkt(a, "td")[0] == pytest.approx(float(2 * (1 - p) / (4 - 5 * p)))
    assert V.loesungspunkt(a, "etd")[0] == pytest.approx(float(F(2) / (4 - p)))   # Betonung m = (p, 1): A_e = 4 − p, b_e = 2
    assert V.loesungspunkt(a, "beste")[0] == pytest.approx(float(F(3, 5)))


@pytest.mark.parametrize("p", [F(7, 10), F(79, 100), F(9, 10)])
def test_handbeispiel_ableitungen_in_bruechen(p):
    """Residual-Gradient minimiert p·w² + (1 − p)(1 − 2w)²: die Ableitung verschwindet genau beim Punkt 2(1 − p)/(p + 4(1 − p)) und der Code rechnet denselben Wert."""
    w = 2 * (1 - p) / (p + 4 * (1 - p))
    assert 2 * p * w - 4 * (1 - p) * (1 - 2 * w) == 0 and 0 < w < 1
    assert V.loesungspunkt(W.zwei_aufgabe(float(p)), "rg")[0] == pytest.approx(float(w))
    a, b = 4 - 5 * p, 2 * (1 - p)
    assert a * (b / a) - b == 0                       # der TD-/TDC-Punkt ist die Nullstelle des projizierten Fehlers
    assert V.loesungspunkt(W.zwei_aufgabe(float(p)), "tdc")[0] == pytest.approx(float(b / a))


def test_zwei_zustaende_stabilitaet_an_der_schwelle():
    for p, davon in ((0.7, False), (0.79, False), (0.81, True), (0.9, True)):
        a = W.zwei_aufgabe(p)
        assert V.laeuft_davon(a, "td", 0.1) == davon
        for v in ("rg", "tdc", "etd"):
            assert not V.laeuft_davon(a, v, 0.1), (p, v)


def test_emphatic_betonung_von_hand():
    """Zwei Zustände: m1 = d1 = p, m2 = d2 + m1 = 1."""
    a = W.zwei_aufgabe(0.3)
    assert np.allclose(V.betonung(a), [0.3, 1.0])


def test_ein_schritt_jeder_aktualisierung_von_hand():
    """Zwei Zustände, p = 0,9, α = 0,5, β = α: ein erwarteter Schritt aus w = 0.
    A = 4 − 4,5 = −0,5, b = 0,2; TD: w = 0,1. RG: X'DX = 0,9 + 0,4 = 1,3, X'Dr = 0,2: w = 0,1. ETD: m = (0,9, 1): A_e = 3,1, b_e = 2: w = 1.
    TDC: w = αb = 0,1, v = αb = 0,1."""
    a = W.zwei_aufgabe(0.9)
    for v, w in (("td", 0.1), ("rg", 0.1), ("etd", 1.0), ("tdc", 0.1)):
        M, c, x0 = V.system(a, v, 0.5)
        x = M @ x0 + c
        assert x[0] == pytest.approx(w), v
    M, c, x0 = V.system(a, "tdc", 0.5)
    assert (M @ x0 + c)[1] == pytest.approx(0.1)


def test_tdc_zweiter_schritt_von_hand():
    """Nach dem ersten Schritt w = v = 0,1. C = Φ'DΦ = 0,9 + 0,4 = 1,3, B = (PΦ)'DΦ = 2·0,9·1 = 1,8.
    w += 0,5 (b − A w − B v) = 0,5 (0,2 + 0,05 − 0,18) = 0,035 → 0,135; v += 0,5 (b − A w − C v) = 0,5 (0,2 + 0,05 − 0,13) = 0,06 → 0,16."""
    a = W.zwei_aufgabe(0.9)
    M, c, x0 = V.system(a, "tdc", 0.5)
    x = M @ (M @ x0 + c) + c
    assert x[0] == pytest.approx(0.135) and x[1] == pytest.approx(0.16)


def test_verlauf_potenz_gleich_schrittweiser_iteration(aufgaben):
    a = aufgaben["lager3x2"]
    for v in ("td", "rg", "tdc", "gtd2", "tdrc", "etd"):
        M, c, x = V.system(a, v, 0.2)
        for _ in range(137):
            x = M @ x + c
        assert V.verlauf(a, v, 0.2, 1.0, [137])[0] == pytest.approx(float(V.wertfehler(a, x[: a.k])), rel=1e-8, abs=1e-12), v


def test_zeitpunkte_sind_aufsteigend_und_enden_beim_maximum():
    ts = V.zeitpunkte(10 ** 6)
    assert ts[0] == 0 and ts[-1] == 10 ** 6 and all(b > a for a, b in zip(ts, ts[1:]))


@pytest.mark.parametrize("beispiel", W.BEISPIELE)
def test_semi_gradient_td_kippt_in_allen_beispielen(aufgaben, beispiel):
    a = aufgaben[beispiel]
    status, t = V.tempo(a, "td", 2.0 ** -10)
    assert status == "davon" and t is None


def test_tempo_null_wenn_schon_am_punkt():
    a = W.presplit_aufgabe(0.5)
    a.w0[:] = V.loesungspunkt(a, "td")
    assert V.tempo(a, "td", 0.5) == ("ok", 0)


def test_einzelstichprobe_ist_ohne_zufall_der_bellman_punkt(aufgaben):
    a = aufgaben["lager3x2"]
    assert float(V.wertfehler(a, V.einzelstichprobe_punkt(a))) == pytest.approx(float(V.wertfehler(a, V.loesungspunkt(a, "rg"))), abs=1e-9)
