"""Alles, was zu teuer für einen Klick ist: Stichprobenbänder, bestes Schrittmaß je Verfahren und die Zählung über die kippenden Lagerfälle.

`tools/rechne_tabelle.py` ruft `tabelle()` auf und schreibt `gtd_tabelle.json` (mit `--check` nur Vergleich). Die App liest die Datei über `gtd_tabelle.py`."""

import itertools
import math

import numpy as np

import gtd_stich as S
import gtd_verfahren as V
import gtd_welt as W

SEED_BAENDER = 1
LAEUFE = 100
T_STICH = 20000
ALPHAS_STICH = (2.0 ** -3, 2.0 ** -6, 2.0 ** -10)
BETA_STICH = 1.0
ETD_KLEIN = 2.0 ** -20                       # Zusatzmessung: Emphatic-TD auf Baird mit winzigem Schrittmaß
ETD_SEEDS = (1, 2, 3, 4, 5)                   # Streuung der Emphatic-Zahl auf Baird über fünf Reihen zu je 100 Läufen
FAELLE = (("linear", 0.9), ("linear", 0.99), ("gang+tiefe", 0.9), ("gang+tiefe", 0.99))
INSTABIL_AB = -1e-10                          # kleinster Realteil der Eigenwerte von A, darunter läuft Semi-Gradient-TD davon


def stichpunkte():
    return sorted({t for t in V.zeitpunkte(T_STICH, 1.2) if t > 0})


def rund(x, stellen=6):
    """6 geltende Stellen; nicht endlich: None."""
    if x is None or not math.isfinite(float(x)):
        return None
    x = float(x)
    return 0.0 if x == 0.0 else float(f"{x:.{stellen - 1}e}")


def band(beispiel, verfahren, alpha, T=T_STICH, laeufe=LAEUFE, seed=SEED_BAENDER, punkte=None):
    """Median, 10- und 90-%-Wert des Wertfehlers je Zeitpunkt über `laeufe` Läufe (TDC mit β = α)."""
    a = W.aufgabe(beispiel)
    punkte = stichpunkte() if punkte is None else punkte
    out, _ = S.lauf(a, verfahren, alpha, T, np.arange(laeufe), seed, set(punkte), BETA_STICH)
    q10, med, q90 = [], [], []
    for t in punkte:
        e = np.sort(out[t])
        q10.append(rund(e[int(math.floor(0.1 * (len(e) - 1)))]))
        med.append(rund(float(np.median(e))))
        q90.append(rund(e[int(math.ceil(0.9 * (len(e) - 1)))]))
    return {"q10": q10, "median": med, "q90": q90, "max": rund(float(out[punkte[-1]].max()))}


def stichproben(beispiel):
    a = W.aufgabe(beispiel)
    d = {"start": rund(V.wertfehler(a, a.w0))}
    for verfahren in S.VERFAHREN_STICH:
        d[verfahren] = {"punkt": rund(V.wertfehler(a, V.loesungspunkt(a, verfahren))),
                        "alpha": {repr(al): band(beispiel, verfahren, al) for al in ALPHAS_STICH}}
    return d


def bestes_je_beispiel(beispiel, verfahren=("td", "rg", "tdc", "gtd2", "tdrc", "etd")):
    a = W.aufgabe(beispiel)
    return {v: V.bestes_tempo(a, v) for v in verfahren}


# ---------------------------------------------------------------- Zählung über die Lagerfälle
def lagerfaelle(familie, anteil):
    """Alle Lager 2–6 Gänge × 2–6 Plätze (höchstens 24 Plätze, Station in der linken Hälfte) und alle Mengen aus drei Plätzen, auf die der Anteil `anteil` der
    Aktualisierungen gezielt geht (Rest gleich auf alle übrigen): (Lager, Merkmale, Datenverteilung)."""
    for gaenge in range(2, 7):
        for tiefe in range(2, 7):
            for station in range((gaenge + 1) // 2):
                l = W.lager(gaenge, tiefe, station)
                if l.n > 24:
                    continue
                phi = W.lager_merkmale(l) if familie == "linear" else W.gang_tiefe_merkmale(l)
                for c in itertools.combinations(range(l.n), 3):
                    d = np.full(l.n, (1.0 - anteil) / l.n)
                    d[list(c)] += anteil / 3.0
                    yield l, phi, d


def kleinster_realteil(phi, X, d):
    """Kleinster Realteil der Eigenwerte von A = Φ'DX auf dem Zeilenraum der Merkmale."""
    _, s, vt = np.linalg.svd(phi * np.sqrt(d)[:, None], full_matrices=False)
    basis = vt[s > 1e-9 * s[0]].T
    return float(np.linalg.eigvals(basis.T @ (phi.T @ (d[:, None] * X)) @ basis).real.min())


def zaehle(familie, anteil):
    """Gesamtzahl, Zahl der kippenden Fälle und, für diese, wie oft ein Lösungspunkt schlechter ist als gar nicht lernen (w = 0) sowie das Maximum je Punkt."""
    gesamt = kippt = 0
    schlechter = {"td": 0, "rg": 0, "etd": 0, "beste": 0}
    maximum = {k: 0.0 for k in schlechter}
    for l, phi, d in lagerfaelle(familie, anteil):
        gesamt += 1
        if kleinster_realteil(phi, phi - l.P @ phi, d) >= INSTABIL_AB:
            continue
        kippt += 1
        a = W.Aufgabe("fall", phi, l.P, l.r, 1.0, d, W.onpolicy(l.P), np.zeros(phi.shape[1]), l.v, ())
        start = float(V.wertfehler(a, a.w0))
        for name in schlechter:
            e = float(V.wertfehler(a, V.loesungspunkt(a, name)))
            maximum[name] = max(maximum[name], e)
            if e > start + 1e-9:
                schlechter[name] += 1
    return {"gesamt": gesamt, "kippt": kippt, "schlechter": schlechter, "maximum": {k: rund(v) for k, v in maximum.items()}}


def faelle_zaehlung():
    teile = {f"{f}|{p}": zaehle(f, p) for f, p in FAELLE}
    summe = {"gesamt": sum(t["gesamt"] for t in teile.values()), "kippt": sum(t["kippt"] for t in teile.values()),
             "schlechter": {k: sum(t["schlechter"][k] for t in teile.values()) for k in ("td", "rg", "etd", "beste")},
             "maximum": {k: max(t["maximum"][k] for t in teile.values()) for k in ("td", "rg", "etd", "beste")}}
    return {"teile": teile, "summe": summe}


def etd_klein():
    """Emphatic-TD auf Baird (Belohnung 0) mit α = 2^-20: Median des Fehlers nach 20 000 Übergängen über 100 Läufe."""
    b = band("baird0", "etd", ETD_KLEIN, punkte=[T_STICH])
    return {"alpha": ETD_KLEIN, "median": b["median"][0], "q90": b["q90"][0]}


def etd_seeds(alpha=2.0 ** -10):
    """Emphatic-TD auf Baird (Belohnung 0): Median und 90-%-Wert nach 20 000 Übergängen für fünf Zufalls-Seeds zu je 100 Läufen."""
    out = {}
    for seed in ETD_SEEDS:
        b = band("baird0", "etd", alpha, punkte=[T_STICH], seed=seed)
        out[str(seed)] = {"median": b["median"][0], "q90": b["q90"][0]}
    return out


def tabelle(fortschritt=lambda s: None):
    fortschritt("Stichproben")
    stich = {}
    for name in W.BEISPIELE:
        stich[name] = stichproben(name)
        fortschritt(f"  {name} fertig")
    fortschritt("bestes Schrittmaß")
    bestes = {}
    for name in W.BEISPIELE:
        bestes[name] = bestes_je_beispiel(name)
        fortschritt(f"  {name} fertig")
    fortschritt("Zählung der Lagerfälle")
    faelle = faelle_zaehlung()
    return {"seed": SEED_BAENDER, "laeufe": LAEUFE, "T": T_STICH, "punkte": stichpunkte(), "stichproben": stich, "bestes": bestes, "faelle": faelle, "etd_klein": etd_klein(), "etd_seeds": etd_seeds()}
