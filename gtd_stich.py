"""Die Verfahren mit Stichproben: ein Schritt ist ein Übergang. Alle Läufe laufen gleichzeitig (Läufe als Achse), Zufall nur SplitMix64.

Wie gezogen wird:
* Lager: je Schritt ein Platz s aus der Datenverteilung d, Folgeplatz nach der Zielpolitik (ohne Rutschen also eindeutig).
* Lager, Emphatic-TD: ganze Fahrten ab einem aus d gezogenen Platz bis zur Station, jeder Schritt mit Gewicht 1. Im Erwartungswert ist das dieselbe Gewichtung wie
  die Betonung m = (I − P')^-1 d; die Daten sind aber andere als bei den anderen Verfahren.
* Baird: eine Bahn der Verhaltenspolitik (6/7 zu einem der Zustände 1 bis 6, 1/7 zu Zustand 7) mit Wichtung ρ (7 beim Zustand 7, sonst 0); Emphatic-TD mit
  der Betonung F_t = γ ρ_{t−1} F_{t−1} + 1.
Zählstrom je Zweck: STROM_*; der t-te Zug eines Laufs hängt nur von (Zufalls-Seed, Strom, Lauf, t)."""

import numpy as np

import gtd_rng as rng
import gtd_verfahren as V

STROM_PLATZ = 60
STROM_BAIRD_START = 61
STROM_BAIRD_AKTION = 62
STROM_BAIRD_ZIEL = 63
BLOCK = 4096
VERFAHREN_STICH = ("td", "rg", "tdc", "etd")


def nachfolger(P):
    """Folgezustand je Zustand bei deterministischen Übergängen; n bedeutet Ende."""
    return np.where(P.sum(axis=1) > 0.5, P.argmax(axis=1), len(P))


def _ziehe(u, cum):
    """Index nach kumulierten Gewichten für gleichverteilte u in [0, 1)."""
    return np.minimum(np.searchsorted(cum, u * cum[-1], side="right"), len(cum) - 1)


def lauf(a, verfahren, alpha, T, laeufe, seed, punkte, beta_rel=1.0):
    """`len(laeufe)` Stichprobenläufe über T Übergänge. Rückgabe: (fehler, gewichte) mit fehler[t] = Wertfehler je Lauf nach t Übergängen (t aus `punkte`)
    und den letzten Gewichten (Läufe, k). Nicht endliche Fehler werden als inf gemeldet."""
    laeufe = np.asarray(laeufe, dtype=np.uint64)
    R = len(laeufe)
    baird = a.name.startswith("baird")
    etd_fahrten = verfahren == "etd" and not baird
    phi = a.phi
    phi_e = np.vstack([phi, np.zeros(a.k)])          # Zeile n: Ende (alle Merkmale 0)
    succ = nachfolger(a.P)
    cum = np.cumsum(a.d)
    gamma = a.gamma
    w = np.tile(a.w0, (R, 1))
    v = np.zeros((R, a.k))
    beta = alpha * beta_rel
    out = {}
    ende = a.n
    if baird:
        s = rng.ganzzahl(seed, STROM_BAIRD_START, laeufe, 0, a.n)
        F, rho_alt = np.zeros(R), np.zeros(R)
    elif etd_fahrten:
        s = _ziehe(rng.uniform(seed, STROM_PLATZ, laeufe, 0), cum)
    t = 0
    with np.errstate(over="ignore", invalid="ignore"):
        while t < T:
            n_block = min(BLOCK, T - t)
            schritte = np.arange(t + 1, t + n_block + 1, dtype=np.uint64)
            if baird:
                gerade = rng.ganzzahl(seed, STROM_BAIRD_AKTION, laeufe[None, :], schritte[:, None], 7) == 0
                ziele = rng.ganzzahl(seed, STROM_BAIRD_ZIEL, laeufe[None, :], schritte[:, None], 6)
            else:
                u = rng.uniform(seed, STROM_PLATZ, laeufe[None, :], schritte[:, None])
                gezogen = _ziehe(u, cum)
            for i in range(n_block):
                t += 1
                if baird:
                    solid = gerade[i]
                    s2 = np.where(solid, 6, ziele[i])
                    rho = np.where(solid, 7.0, 0.0)
                else:
                    if not etd_fahrten:
                        s = gezogen[i]
                    s2 = succ[s]
                    rho = 1.0
                f, f2 = phi[s], phi_e[s2]
                delta = a.r[s] + gamma * np.einsum("ij,ij->i", f2, w) - np.einsum("ij,ij->i", f, w)
                if verfahren == "td":
                    w += (alpha * rho * delta)[:, None] * f
                elif verfahren == "rg":
                    w += (alpha * rho * delta)[:, None] * (f - gamma * f2)
                elif verfahren == "tdc":
                    fv = np.einsum("ij,ij->i", f, v)
                    w += (alpha * rho * delta)[:, None] * f - (alpha * rho * gamma * fv)[:, None] * f2
                    v += (beta * rho * (delta - fv))[:, None] * f
                elif verfahren == "etd":
                    if baird:
                        F = gamma * rho_alt * F + 1.0
                        rho_alt = rho
                        w += (alpha * F * rho * delta)[:, None] * f
                    else:
                        w += (alpha * delta)[:, None] * f
                else:
                    raise ValueError(verfahren)
                if baird:
                    s = s2
                elif etd_fahrten:
                    s = np.where(s2 == ende, gezogen[i], np.minimum(s2, a.n - 1))
                if t in punkte:
                    e = V.wertfehler(a, w)
                    out[t] = np.where(np.isfinite(e), e, np.inf)
    return out, w


def einzellauf(a, verfahren, alpha, T, seed, punkte, beta_rel=1.0):
    """Ein Lauf (Laufnummer 0) wie `lauf`, aber in gewöhnlichen Python-Zahlen (bei wenigen Gewichten deutlich schneller). Rückgabe: {t: Wertfehler}."""
    null = np.zeros(1, dtype=np.uint64)
    baird = a.name.startswith("baird")
    etd_fahrten = verfahren == "etd" and not baird
    schritte = np.arange(1, T + 1, dtype=np.uint64)
    phi = [list(map(float, z)) for z in a.phi] + [[0.0] * a.k]
    succ = [int(x) for x in nachfolger(a.P)]
    r = [float(x) for x in a.r]
    cum = np.cumsum(a.d)
    gamma, beta = float(a.gamma), alpha * beta_rel
    w = [float(x) for x in a.w0]
    v = [0.0] * a.k
    kk = range(a.k)
    if baird:
        gerade = (rng.ganzzahl(seed, STROM_BAIRD_AKTION, null, schritte, 7) == 0).tolist()
        ziele = rng.ganzzahl(seed, STROM_BAIRD_ZIEL, null, schritte, 6).tolist()
        s = int(rng.ganzzahl(seed, STROM_BAIRD_START, null, 0, a.n)[0])
    else:
        gezogen = _ziehe(rng.uniform(seed, STROM_PLATZ, null, schritte), cum).tolist()
        s = int(_ziehe(rng.uniform(seed, STROM_PLATZ, null, 0), cum)[0]) if etd_fahrten else 0
    F, rho_alt = 0.0, 0.0
    out = {}
    for t in range(1, T + 1):
        if baird:
            solid = gerade[t - 1]
            s2, rho = (6, 7.0) if solid else (ziele[t - 1], 0.0)
        else:
            if not etd_fahrten:
                s = gezogen[t - 1]
            s2, rho = succ[s], 1.0
        f, f2 = phi[s], phi[s2]
        wert = sum(f[i] * w[i] for i in kk)
        delta = r[s] + gamma * sum(f2[i] * w[i] for i in kk) - wert
        if verfahren == "td":
            c = alpha * rho * delta
            w = [w[i] + c * f[i] for i in kk]
        elif verfahren == "rg":
            c = alpha * rho * delta
            w = [w[i] + c * (f[i] - gamma * f2[i]) for i in kk]
        elif verfahren == "tdc":
            fv = sum(f[i] * v[i] for i in kk)
            c, c2 = alpha * rho * delta, alpha * rho * gamma * fv
            w = [w[i] + c * f[i] - c2 * f2[i] for i in kk]
            cv = beta * rho * (delta - fv)
            v = [v[i] + cv * f[i] for i in kk]
        elif verfahren == "etd":
            if baird:
                F = gamma * rho_alt * F + 1.0
                rho_alt = rho
                c = alpha * F * rho * delta
            else:
                c = alpha * delta
            w = [w[i] + c * f[i] for i in kk]
        else:
            raise ValueError(verfahren)
        if baird:
            s = s2
        elif etd_fahrten:
            s = gezogen[t - 1] if s2 == a.n else s2
        if t in punkte:
            e = float(V.wertfehler(a, np.array(w))) if all(abs(x) < 1e150 for x in w) else float("inf")
            out[t] = e if np.isfinite(e) else float("inf")
        if t % 256 == 0 and any(abs(x) > 1e150 for x in w):      # davongelaufen: alle späteren Zeitpunkte sind unendlich
            for q in punkte:
                if q > t:
                    out[q] = float("inf")
            break
    return out
