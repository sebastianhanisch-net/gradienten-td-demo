"""Orakel: dieselben Größen auf einem anderen Rechenweg als der Kern (exakte Brüche, Summen über Übergänge in Schleifen, Reihen statt Inverse,
kleinste Quadrate auf Residuen, schrittweises Zählen, eigene SplitMix64-Rechnung in Python-Ganzzahlen)."""

from fractions import Fraction as F

import numpy as np
import pytest

import gtd_stich as S
import gtd_verfahren as V
import gtd_welt as W
from conftest import loese


def _exakte_punkte(h):
    """Lösungspunkte des Lagers 5 × 2 in Brüchen."""
    n, k = h.n, 3
    X = [h.x(i) for i in range(n)]
    A = [[sum(h.d[i] * h.phi[i][a] * X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    b = [sum(h.d[i] * h.phi[i][a] * h.r[i] for i in range(n)) for a in range(k)]
    Ar = [[sum(h.d[i] * X[i][a] * X[i][c] for i in range(n)) for c in range(k)] for a in range(k)]
    br = [sum(h.d[i] * X[i][a] * h.r[i] for i in range(n)) for a in range(k)]
    # Betonung über die Reihe: m = d + P'm, hier endlich viele Schritte (Wege haben höchstens 3 Schritte)
    m = list(h.d)
    for _ in range(10):
        neu = list(h.d)
        for i in range(n):
            if h.nach[i] is not None:
                neu[h.nach[i]] += m[i]
        m = neu
    Ae = [[sum(m[i] * h.phi[i][a] * X[i][c] for i in range(n)) for c in range(k)] for a in range(k)]
    be = [sum(m[i] * h.phi[i][a] * h.r[i] for i in range(n)) for a in range(k)]
    best_A = [[sum(h.mu[i] * h.phi[i][a] * h.phi[i][c] for i in range(n)) for c in range(k)] for a in range(k)]
    best_b = [sum(h.mu[i] * h.phi[i][a] * h.v[i] for i in range(n)) for a in range(k)]
    return {"td": loese(A, b), "rg": loese(Ar, br), "etd": loese(Ae, be), "beste": loese(best_A, best_b)}


@pytest.fixture(scope="module")
def exakt(hand):
    return _exakte_punkte(hand)


@pytest.mark.parametrize("verfahren", ["td", "rg", "etd", "beste"])
def test_loesungspunkte_gegen_exakte_brueche(hand, exakt, aufgaben, verfahren):
    a = aufgaben["lager5x2"]
    assert np.allclose(V.loesungspunkt(a, verfahren), [float(x) for x in exakt[verfahren]], rtol=1e-9)
    assert float(V.wertfehler(a, V.loesungspunkt(a, verfahren))) == pytest.approx(float(hand.fehler_quadrat(exakt[verfahren])) ** 0.5, rel=1e-9)


def test_reihenfolge_der_lagerpunkte_in_bruechen(hand, exakt):
    """Exakt: beste < Emphatic < gar nicht lernen < Residual-Gradient < TD/TDC (quadratische Fehler; Start: 3)."""
    f = {k: hand.fehler_quadrat(w) for k, w in exakt.items()}
    start = hand.fehler_quadrat([F(0)] * 3)
    assert start == 3
    assert f["beste"] < f["etd"] < start < f["rg"] < f["td"]


@pytest.mark.parametrize("name", W.BEISPIELE)
def test_residual_punkt_gleich_kleinste_quadrate_auf_den_residuen(aufgaben, name):
    """Anderer Weg: statt der Normalgleichung die gewichteten Residuen sqrt(d)(r − Xw) direkt minimieren, Differenz zu w0 im Zeilenraum."""
    a = aufgaben[name]
    X = np.array([a.phi[i] - a.gamma * sum((a.P[i, j] * a.phi[j] for j in range(a.n)), np.zeros(a.k)) for i in range(a.n)])
    wurzel = np.sqrt(a.d)[:, None]
    delta = np.linalg.lstsq(wurzel * X, wurzel[:, 0] * (a.r - X @ a.w0), rcond=1e-12)[0]
    assert np.allclose(a.phi @ (a.w0 + delta), a.phi @ V.loesungspunkt(a, "rg"), atol=1e-7)


def _uebergaenge(a):
    """(s, s' oder None, Wahrscheinlichkeit) aller Übergänge mit Gewicht."""
    for s in range(a.n):
        rest = 1.0
        for s2 in range(a.n):
            if a.P[s, s2]:
                rest -= a.P[s, s2]
                yield s, s2, a.d[s] * a.P[s, s2]
        if rest > 1e-12:
            yield s, None, a.d[s] * rest


@pytest.mark.parametrize("name", W.BEISPIELE)
def test_erwartete_aktualisierung_gleich_summe_ueber_uebergaenge(aufgaben, name):
    """TD und TDC: ein Schritt Zustand für Zustand in Schleifen, mit zufälligem Gewichtspunkt."""
    a = aufgaben[name]
    w = np.cos(np.arange(a.k) + 1.0)
    v2 = np.sin(np.arange(a.k) + 2.0)
    alpha, beta = 0.3, 0.6
    dw_td, dw_tdc, dv = np.zeros(a.k), np.zeros(a.k), np.zeros(a.k)
    for s, s2, q in _uebergaenge(a):
        phi2 = np.zeros(a.k) if s2 is None else a.phi[s2]
        delta = a.r[s] + a.gamma * phi2 @ w - a.phi[s] @ w
        dw_td += q * delta * a.phi[s]
        dw_tdc += q * (delta * a.phi[s] - a.gamma * (a.phi[s] @ v2) * phi2)
        dv += q * (delta - a.phi[s] @ v2) * a.phi[s]
    M, c, _ = V.system(a, "td", alpha)
    assert np.allclose(M @ w + c, w + alpha * dw_td)
    M, c, _ = V.system(a, "tdc", alpha, beta / alpha)
    x = M @ np.concatenate([w, v2]) + c
    assert np.allclose(x, np.concatenate([w + alpha * dw_tdc, v2 + beta * dv]))


def test_tdc_grenzwert_ist_der_td_fixpunkt_in_bruechen(hand, exakt):
    """Zustandsweise TDC-Schleife (Gleitkomma), 6 000 Schritte: Grenzwert = exakt gelöste TD-Gleichung."""
    n = hand.n
    phi = [[float(x) for x in z] for z in hand.phi]
    nach, d = hand.nach, [float(x) for x in hand.d]
    w, v = [0.0] * 3, [0.0] * 3
    for _ in range(6000):
        dw, dv = [0.0] * 3, [0.0] * 3
        for s in range(n):
            f = phi[s]
            f2 = [0.0] * 3 if nach[s] is None else phi[nach[s]]
            delta = -1.0 + sum(a * b for a, b in zip(f2, w)) - sum(a * b for a, b in zip(f, w))
            fv = sum(a * b for a, b in zip(f, v))
            for i in range(3):
                dw[i] += d[s] * (delta * f[i] - fv * f2[i])
                dv[i] += d[s] * (delta - fv) * f[i]
        w = [w[i] + 0.5 * dw[i] for i in range(3)]
        v = [v[i] + 0.5 * dv[i] for i in range(3)]
    assert np.allclose(w, [float(x) for x in exakt["td"]], atol=1e-6)


def _zaehle(hand, verfahren, alpha, punkt, grenze=0.01):
    """Schrittweise Zählung in Python-Schleifen: erste Aktualisierung, nach der der mu-gewichtete Abstand zum Punkt für immer höchstens 1 % des Anfangs bleibt."""
    n = hand.n
    phi = [[float(x) for x in z] for z in hand.phi]
    nach, mu = hand.nach, [float(x) for x in hand.mu]
    d = [float(x) for x in hand.d]
    if verfahren == "etd":
        m = list(d)
        for _ in range(10):
            neu = list(d)
            for i in range(n):
                if nach[i] is not None:
                    neu[nach[i]] += m[i]
            m = neu
        d = m
    ziel = [float(x) for x in punkt]

    def abstand(w):
        return sum(mu[s] * (sum(a * (b - c) for a, b, c in zip(phi[s], w, ziel))) ** 2 for s in range(n)) ** 0.5

    w, v = [0.0] * 3, [0.0] * 3
    anfang = abstand(w)
    letzter_aussen, ruhig, t = 0, 0, 0
    while ruhig < 4000:
        t += 1
        dw, dv = [0.0] * 3, [0.0] * 3
        for s in range(n):
            f = phi[s]
            f2 = [0.0] * 3 if nach[s] is None else phi[nach[s]]
            x = [a - b for a, b in zip(f, f2)]
            delta = -1.0 - sum(a * b for a, b in zip(x, w))
            if verfahren in ("rg",):
                for i in range(3):
                    dw[i] += d[s] * delta * x[i]
            elif verfahren == "etd":
                for i in range(3):
                    dw[i] += d[s] * delta * f[i]
            else:
                fv = sum(a * b for a, b in zip(f, v))
                if verfahren == "gtd2":
                    for i in range(3):
                        dw[i] += d[s] * x[i] * fv
                        dv[i] += d[s] * (delta - fv) * f[i]
                else:
                    for i in range(3):
                        dw[i] += d[s] * (delta * f[i] - fv * f2[i])
                        dv[i] += d[s] * (delta - fv) * f[i]
        w = [w[i] + alpha * dw[i] for i in range(3)]
        v = [v[i] + alpha * dv[i] for i in range(3)]
        if abstand(w) > grenze * anfang:
            letzter_aussen, ruhig = t, 0
        else:
            ruhig += 1
    return letzter_aussen + 1


@pytest.mark.parametrize("verfahren,alpha", [("etd", 1.0), ("rg", 2.0), ("gtd2", 1.0), ("tdc", 0.5)])
def test_tempo_gegen_schrittweises_zaehlen(hand, exakt, aufgaben, verfahren, alpha):
    punkt = exakt["etd" if verfahren == "etd" else "rg" if verfahren == "rg" else "td"]
    status, t = V.tempo(aufgaben["lager5x2"], verfahren, alpha)
    assert status == "ok"
    assert t == _zaehle(hand, verfahren, alpha, punkt)


# ---------------------------------------------------------------- Stichproben
MASKE = (1 << 64) - 1


def _splitmix(seed, i):
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & MASKE
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASKE
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASKE
    return z ^ (z >> 31)


def _roh(seed, strom, lauf, t):
    return _splitmix(seed, (strom << 48) | (lauf << 32) | t)


def _baird_eigen(verfahren, alpha, T, seed, lauf):
    """Baird mit Bahn der Verhaltenspolitik, in reinem Python: eigene Merkmale, eigener Zufall, eigene Aktualisierung."""
    phi = [[0.0] * 8 for _ in range(7)]
    for i in range(6):
        phi[i][i], phi[i][7] = 2.0, 1.0
    phi[6][6], phi[6][7] = 1.0, 2.0
    w = [1.0] * 6 + [10.0, 1.0]
    v = [0.0] * 8
    s = ((_roh(seed, 61, lauf, 0) >> 32) * 7) >> 32
    F, rho_alt = 0.0, 0.0
    for t in range(1, T + 1):
        solid = (((_roh(seed, 62, lauf, t) >> 32) * 7) >> 32) == 0
        s2 = 6 if solid else ((_roh(seed, 63, lauf, t) >> 32) * 6) >> 32
        rho = 7.0 if solid else 0.0
        delta = 0.99 * sum(a * b for a, b in zip(phi[s2], w)) - sum(a * b for a, b in zip(phi[s], w))
        if verfahren == "tdc":
            fv = sum(a * b for a, b in zip(phi[s], v))
            w = [w[i] + alpha * rho * (delta * phi[s][i] - 0.99 * fv * phi[s2][i]) for i in range(8)]
            v = [v[i] + alpha * rho * (delta - fv) * phi[s][i] for i in range(8)]
        else:
            F = 0.99 * rho_alt * F + 1.0
            rho_alt = rho
            w = [w[i] + alpha * F * rho * delta * phi[s][i] for i in range(8)]
        s = s2
    werte = [sum(a * b for a, b in zip(phi[j], w)) for j in range(7)]
    return (sum(x * x for x in werte) / 7) ** 0.5


@pytest.mark.parametrize("verfahren", ["tdc", "etd"])
def test_stichproben_baird_gegen_reine_python_rechnung(aufgaben, verfahren):
    alpha, T, seed = 2.0 ** -10, 600, 5
    out, _ = S.lauf(aufgaben["baird0"], verfahren, alpha, T, np.arange(3), seed, {T})
    for lauf in range(3):
        assert out[T][lauf] == pytest.approx(_baird_eigen(verfahren, alpha, T, seed, lauf), rel=1e-9)
        assert S.einzellauf(aufgaben["baird0"], verfahren, alpha, T, seed, {T})[T] == pytest.approx(out[T][0], rel=1e-9)


@pytest.mark.parametrize("verfahren", S.VERFAHREN_STICH)
def test_einzellauf_gleich_vektorisiertem_lauf(aufgaben, verfahren):
    for name in ("lager5x2", "lager3x2", "baird1"):
        punkte = {1, 17, 300, 900}
        out, _ = S.lauf(aufgaben[name], verfahren, 2.0 ** -6, 900, np.arange(2), 11, punkte)
        einzel = S.einzellauf(aufgaben[name], verfahren, 2.0 ** -6, 900, 11, punkte)
        for t in punkte:
            assert einzel[t] == pytest.approx(out[t][0], rel=1e-9, abs=1e-12) or (np.isinf(einzel[t]) and np.isinf(out[t][0])), (name, t)


def test_lager_stichprobe_td_gegen_eigene_rechnung(hand, aufgaben):
    """Lager: eigene Ziehung der Plätze (kumulierte Anteile, reines Python) und eigene TD-Aktualisierung."""
    seed, alpha, T = 3, 0.05, 500
    d = [float(x) for x in hand.d]
    kum, s = [], 0.0
    for x in d:
        s += x
        kum.append(s)
    w = [0.0] * 3
    for t in range(1, T + 1):
        u = (_roh(seed, 60, 0, t) >> 11) * (1.0 / float(1 << 53)) * kum[-1]
        s_i = sum(1 for k in kum if k <= u)
        s_i = min(s_i, 8)
        f = [float(x) for x in hand.phi[s_i]]
        nach = hand.nach[s_i]
        f2 = [0.0] * 3 if nach is None else [float(x) for x in hand.phi[nach]]
        delta = -1.0 + sum(a * b for a, b in zip(f2, w)) - sum(a * b for a, b in zip(f, w))
        w = [w[i] + alpha * delta * f[i] for i in range(3)]
    erwartet = sum(float(hand.mu[i]) * (sum(float(hand.phi[i][k]) * w[k] for k in range(3)) - float(hand.v[i])) ** 2 for i in range(9)) ** 0.5
    assert S.einzellauf(aufgaben["lager5x2"], "td", alpha, T, seed, {T})[T] == pytest.approx(erwartet, rel=1e-9)
