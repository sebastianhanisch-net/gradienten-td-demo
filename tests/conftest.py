"""Gemeinsame Fixtures: die vier Beispiele und ein von Hand hingeschriebenes Lager 5 × 2 (unabhängig von gtd_welt)."""

import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gtd_welt as W  # noqa: E402

# Lager 5 × 2 von Hand: Plätze (Gang, Tiefe) ohne die Packstation (Gang 2, Tiefe 0) in der Reihenfolge (Gang, Tiefe).
# Zielpolitik: von hinten (Tiefe 1) zuerst nach vorn; vorn (Tiefe 0) waagrecht Richtung Gang 2; (2, 1) geht direkt zur Station.
PLAETZE_HAND = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)]
NACH_HAND = {(0, 0): (1, 0), (0, 1): (0, 0), (1, 0): "ziel", (1, 1): (1, 0), (2, 1): "ziel", (3, 0): "ziel", (3, 1): (3, 0), (4, 0): (3, 0), (4, 1): (4, 0)}
HEISS_HAND = [(0, 0), (2, 1), (4, 1)]


class HandLager:
    """Das Lager 5 × 2 in exakten Brüchen: Merkmale [1, Gang/4, Tiefe], Belohnung −1, 90 % der Aktualisierungen gezielt an drei Plätzen, Rest gleich auf 9."""

    def __init__(self):
        n = len(PLAETZE_HAND)
        self.n = n
        self.phi = [[F(1), F(g, 4), F(t)] for g, t in PLAETZE_HAND]
        self.nach = [None if NACH_HAND[z] == "ziel" else PLAETZE_HAND.index(NACH_HAND[z]) for z in PLAETZE_HAND]
        self.r = [F(-1)] * n
        self.d = [F(1, 10) / n + (F(9, 10) / 3 if z in HEISS_HAND else 0) for z in PLAETZE_HAND]
        # wahre Werte: minus Weglänge zur Station
        self.v = []
        for i in range(n):
            j, schritte = i, 1
            while self.nach[j] is not None:
                j, schritte = self.nach[j], schritte + 1
            self.v.append(F(-schritte))
        # Besuche der Zielpolitik bei gleichverteiltem Start: jeder Platz zählt 1 + Zahl der Plätze, deren Weg über ihn führt
        besuche = [F(1)] * n
        for i in range(n):
            j = i
            while self.nach[j] is not None:
                j = self.nach[j]
                besuche[j] += 1
        self.mu = [b / sum(besuche) for b in besuche]

    def x(self, i):
        """Zeile i von Φ − PΦ."""
        nach = self.nach[i]
        folge = [F(0)] * 3 if nach is None else self.phi[nach]
        return [a - b for a, b in zip(self.phi[i], folge)]

    def fehler_quadrat(self, w):
        return sum(self.mu[i] * (sum(a * b for a, b in zip(self.phi[i], w)) - self.v[i]) ** 2 for i in range(self.n))


def loese(A, b):
    """Gauß mit Brüchen (quadratisch, regulär)."""
    n = len(b)
    M = [[F(x) for x in zeile] + [F(b[i])] for i, zeile in enumerate(A)]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        M[k] = [x / M[k][k] for x in M[k]]
        for i in range(n):
            if i != k:
                M[i] = [a - M[i][k] * c for a, c in zip(M[i], M[k])]
    return [M[i][n] for i in range(n)]


@pytest.fixture(scope="session")
def hand():
    return HandLager()


@pytest.fixture(scope="session")
def aufgaben():
    return {name: W.aufgabe(name) for name in W.BEISPIELE}
