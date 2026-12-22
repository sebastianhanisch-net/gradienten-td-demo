"""Welt der Demo: Baird-Gegenbeispiel, Lagergänge („Schnelldreher“) und die Maßstäbe (beste Darstellung, Wertfehler).

Die Funktionen bis zur Marke „eigene Ergänzungen“ sind wortgleich aus dem gemeinsamen Messkern der Reihe übernommen (tests/test_kern_kopien.py prüft die Prüfsummen).
Darunter stehen die Aufgaben, die nur diese Demo braucht: zwei Zustände, Lager 3 × 2 mit einem Gewicht je Gang und je Tiefe, A-presplit. Nur numpy, nur Grundrechenarten und
ein lineares Gleichungssystem."""

from dataclasses import dataclass

import numpy as np


def beste_gewichte(phi, v, mu) -> np.ndarray:
    """Projektion: kleinster mit mu gewichteter quadratischer Fehler (auch bei abhängigen Merkmalen)."""
    w = np.sqrt(mu)
    return np.linalg.lstsq(phi * w[:, None], v * w, rcond=None)[0]


def fehler(phi, w, v, mu) -> float:
    """Wurzel des mit mu gewichteten mittleren quadratischen Wertfehlers."""
    return float(np.sqrt(mu @ (phi @ w - v) ** 2))


BAIRD_GAMMA = 0.99

BAIRD_W0 = np.array([1.0, 1, 1, 1, 1, 1, 10, 1])


def baird():
    """Sutton und Barto, Abschnitt 11.2: Phi (7, 8), P der Zielpolitik (immer Zustand 7), Belohnung 0, wahrer Wert 0."""
    phi = np.zeros((7, 8))
    for i in range(6):
        phi[i, i], phi[i, 7] = 2.0, 1.0
    phi[6, 6], phi[6, 7] = 1.0, 2.0
    P = np.zeros((7, 7))
    P[:, 6] = 1.0
    return phi, P


def baird_verteilung(anteil_onpolicy: float) -> np.ndarray:
    """(1 − m) gleichverteilt + m alles in Zustand 7 (die Verteilung der Zielpolitik)."""
    d = np.full(7, (1.0 - anteil_onpolicy) / 7.0)
    d[6] += anteil_onpolicy
    return d


@dataclass(frozen=True)
class Lager:
    """`gaenge` Gänge mit je `tiefe` Plätzen, vorn eine Querfahrt (Tiefe 0). Die Packstation ist die Zelle (station, 0).
    Zielpolitik: kürzester Weg zur Station (Gleichstand: kleinere Tiefe, dann kleinerer Gang), je Schritt −1, an der
    Station endet die Fahrt; mit Wahrscheinlichkeit `rutschen` bleibt der Roboter stehen. Zustände = alle Zellen außer
    der Station, geordnet nach (Gang, Tiefe)."""
    gaenge: int
    tiefe: int
    station: int
    zellen: tuple          # ((gang, tiefe), ...)
    P: np.ndarray          # (n, n); Zeilensumme < 1 dort, wo die Station erreicht wird
    r: np.ndarray          # (n,)
    v: np.ndarray          # (n,) exakter Wert unter der Zielpolitik
    weg: np.ndarray        # (n,) Weglänge zur Station

    @property
    def n(self) -> int:
        return len(self.r)


def lager(gaenge: int = 5, tiefe: int = 2, station: int = 2, rutschen: float = 0.0) -> Lager:
    ziel = (station, 0)
    zellen = tuple((g, t) for g in range(gaenge) for t in range(tiefe) if (g, t) != ziel)
    alle = set(zellen) | {ziel}

    def nachbarn(z):
        g, t = z
        kandidaten = [(g, t - 1), (g, t + 1)] + ([(g - 1, t), (g + 1, t)] if t == 0 else [])
        return [y for y in kandidaten if y in alle]

    weg = {ziel: 0}
    front = [ziel]
    while front:
        neu = []
        for z in front:
            for y in nachbarn(z):
                if y not in weg:
                    weg[y] = weg[z] + 1
                    neu.append(y)
        front = neu
    idx = {z: i for i, z in enumerate(zellen)}
    n = len(zellen)
    P = np.zeros((n, n))
    for i, z in enumerate(zellen):
        y = min(nachbarn(z), key=lambda a: (weg[a], a[1], a[0]))
        P[i, i] += rutschen
        if y != ziel:
            P[i, idx[y]] += 1.0 - rutschen
    r = np.full(n, -1.0)
    v = np.linalg.solve(np.eye(n) - P, r)
    return Lager(gaenge, tiefe, station, zellen, P, r, v, np.array([weg[z] for z in zellen], dtype=float))


def lager_merkmale(l: Lager) -> np.ndarray:
    """[1, Gang / (gaenge − 1), Tiefe / (tiefe − 1)]."""
    g = np.array([z[0] for z in l.zellen], dtype=float) / max(1, l.gaenge - 1)
    t = np.array([z[1] for z in l.zellen], dtype=float) / max(1, l.tiefe - 1)
    return np.column_stack([np.ones(l.n), g, t])


def onpolicy(P, start=None) -> np.ndarray:
    """Besuchsverteilung der Zielpolitik in Episoden (Start gleichverteilt, falls nichts angegeben)."""
    n = len(P)
    e = np.full(n, 1.0 / n) if start is None else np.asarray(start, dtype=float) / np.sum(start)
    d = np.linalg.solve((np.eye(n) - P).T, e)
    return d / d.sum()

# Vorgabebeispiel „Schnelldreher“: lager(5, 2, 2), drei Plätze (Indizes in zellen), Mischgewicht p
SCHNELLDREHER_PLAETZE = ((0, 0), (2, 1), (4, 1))


def lager_verteilung(l: Lager, plaetze, p: float) -> np.ndarray:
    """Anteil p der Aktualisierungen gezielt an `plaetze` (gleich verteilt), der Rest gleich auf alle Plätze."""
    d = np.full(l.n, (1.0 - p) / l.n)
    for z in plaetze:
        d[l.zellen.index(z)] += p / len(plaetze)
    return d


# ---------------------------------------------------------------- eigene Ergänzungen dieser Demo


@dataclass(frozen=True)
class Aufgabe:
    """Eine Bewertungsaufgabe mit linearer Näherung: Merkmale `phi` (n, k), Übergänge `P` (Zeilensumme < 1 heißt Ende), Belohnung `r`, Diskont `gamma`,
    Datenverteilung `d` (woher die Aktualisierungen kommen), Fehlergewichtung `mu`, Startgewichte `w0`, wahre Werte `v`, Namen der Zustände."""
    name: str
    phi: np.ndarray
    P: np.ndarray
    r: np.ndarray
    gamma: float
    d: np.ndarray
    mu: np.ndarray
    w0: np.ndarray
    v: np.ndarray
    zustaende: tuple

    @property
    def n(self) -> int:
        return len(self.r)

    @property
    def k(self) -> int:
        return self.phi.shape[1]


def _aufgabe(name, phi, P, r, gamma, d, mu, zustaende, w0=None) -> Aufgabe:
    n, k = phi.shape
    v = np.linalg.solve(np.eye(n) - gamma * P, r)
    return Aufgabe(name, phi, P, r, gamma, d, mu, np.zeros(k) if w0 is None else np.asarray(w0, float), v, tuple(zustaende))


def einsen_merkmale(idx, k) -> np.ndarray:
    """Eins-aus-k-Merkmale: Zeile i hat eine 1 in Spalte idx[i]."""
    m = np.zeros((len(idx), k))
    m[np.arange(len(idx)), idx] = 1.0
    return m


def gang_tiefe_merkmale(l: Lager) -> np.ndarray:
    """Je Gang ein Gewicht und je Tiefe ein Gewicht (die Summe beider ist der Schätzwert)."""
    return np.column_stack([einsen_merkmale([z[0] for z in l.zellen], l.gaenge), einsen_merkmale([z[1] for z in l.zellen], l.tiefe)])


def lager_namen(l: Lager) -> tuple:
    return tuple(f"Gang {g + 1}, Platz {t + 1}" for g, t in l.zellen)


LAGER3X2_PLAETZE = ((0, 1), (1, 1), (2, 0))


def lager_aufgabe(art: str, p: float = 0.9, rutschen: float = 0.0) -> Aufgabe:
    """art '5x2': Merkmale [1, Gang, Tiefe], Schnelldreher auf SCHNELLDREHER_PLAETZE. art '3x2': je Gang und Tiefe ein Gewicht, LAGER3X2_PLAETZE.
    Datenverteilung: Anteil `p` gezielt an den drei Plätzen, Rest gleich auf alle; Fehlergewichtung: Besuche der Zielpolitik (Start gleichverteilt)."""
    if art == "5x2":
        l = lager(5, 2, 2, rutschen)
        phi, plaetze = lager_merkmale(l), SCHNELLDREHER_PLAETZE
    else:
        l = lager(3, 2, 0, rutschen)
        phi, plaetze = gang_tiefe_merkmale(l), LAGER3X2_PLAETZE
    d = lager_verteilung(l, plaetze, p)
    return _aufgabe(f"lager{art}", phi, l.P, l.r, 1.0, d, onpolicy(l.P), lager_namen(l))


def baird_aufgabe(belohnung: float = 0.0, anteil_onpolicy: float = 0.0) -> Aufgabe:
    """Baird: Daten gleich über die sieben Zustände (bzw. mit Anteil der Zielpolitik), Fehlergewichtung gleich, Startgewichte BAIRD_W0, wahrer Wert belohnung/(1 − γ)."""
    phi, P = baird()
    d = baird_verteilung(anteil_onpolicy)
    return _aufgabe(f"baird{int(belohnung)}", phi, P, np.full(7, float(belohnung)), BAIRD_GAMMA, d, np.full(7, 1.0 / 7.0),
                    tuple(f"Zustand {i + 1}" for i in range(7)), BAIRD_W0)


def zwei_aufgabe(p: float) -> Aufgabe:
    """Zwei Zustände, ein Merkmal (1 und 2): s1 → s2 → Ende, Belohnung 0 dann 1, γ = 1; Anteil p der Aktualisierungen in s1. Wahre Werte 1 und 1."""
    phi = np.array([[1.0], [2.0]])
    P = np.array([[0.0, 1.0], [0.0, 0.0]])
    return _aufgabe("zwei", phi, P, np.array([0.0, 1.0]), 1.0, np.array([p, 1.0 - p]), np.array([0.5, 0.5]), ("Zustand 1", "Zustand 2"))


def presplit_aufgabe(q: float = 0.5) -> Aufgabe:
    """A-presplit nach Sutton und Barto, Abschnitt 11.5: Fahrten beginnen mit Wahrscheinlichkeit q in A1, sonst in A2 (beide sehen für den Lerner gleich aus),
    A1 → B → Ende mit Belohnung 1, A2 → C → Ende mit Belohnung 0. Zustände (A1, A2, B, C), drei Gewichte (A, B, C). Datenverteilung = Besuche der Fahrten."""
    phi = einsen_merkmale([0, 0, 1, 2], 3)
    P = np.zeros((4, 4))
    P[0, 2] = 1.0
    P[1, 3] = 1.0
    d = np.array([q, 1.0 - q, q, 1.0 - q]) / 2.0
    return _aufgabe("presplit", phi, P, np.array([0.0, 0.0, 1.0, 0.0]), 1.0, d, d, ("A1", "A2", "B", "C"))


BEISPIELE = ("lager5x2", "lager3x2", "baird0", "baird1")


def aufgabe(name: str) -> Aufgabe:
    """Die vier Beispiele der Seitenleiste (Lager mit p = 0,9; „baird1“ = Baird mit Belohnung −1)."""
    if name == "lager5x2":
        return lager_aufgabe("5x2")
    if name == "lager3x2":
        return lager_aufgabe("3x2")
    if name == "baird0":
        return baird_aufgabe(0.0)
    if name == "baird1":
        return baird_aufgabe(-1.0)
    raise ValueError(name)
