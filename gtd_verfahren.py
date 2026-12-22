"""Die Verfahren in Erwartung: Aktualisierungen als lineare Abbildung, Lösungspunkte, Verläufe und Tempo.

Jedes Verfahren wird als x' = M x + c geschrieben (x enthält die Gewichte w, bei TDC, GTD2 und TDRC dahinter den zweiten Vektor v). Alle Aktualisierungen sind
über die Datenverteilung d gemittelt („erwartet“). Verfahren: "td" (Semi-Gradient-TD), "rg" (Residual-Gradient), "tdc", "gtd2", "tdrc", "etd" (Emphatic-TD).
Gezählt wird in erwarteten Aktualisierungen, nie in Übergängen. Nur numpy."""

import numpy as np

from gtd_welt import beste_gewichte

VERFAHREN = ("td", "rg", "tdc", "etd")        # die vier Verfahren der App
ZUSATZ = ("gtd2", "tdrc")                      # nur in Fußnote bzw. Grenzen erwähnt und gemessen
NAMEN = {"td": "Semi-Gradient-TD", "rg": "Residual-Gradient", "tdc": "TDC", "gtd2": "GTD2", "tdrc": "TDRC", "etd": "Emphatic-TD", "beste": "beste Darstellung",
         "start": "gar nicht lernen (Start)"}
ZWEI_VEKTOREN = ("tdc", "gtd2", "tdrc")
TDRC_REG = 1.0                                 # Vorgabe von Ghiassian u. a. (2020)
RADIUS_TOL = 1e-7                              # Spektralradius über 1 + RADIUS_TOL: die erwartete Iteration läuft davon
TOL_TEMPO = 0.01                               # „1 % des Anfangsabstands“
T_MAX = 2 ** 24                                # so weit sucht tempo() höchstens


def bausteine(a):
    """X = Φ − γPΦ, A = Φ'DX, b = Φ'Dr, C = Φ'DΦ, B = γ(PΦ)'DΦ (mit D = diag(d))."""
    D = a.d[:, None]
    X = a.phi - a.gamma * (a.P @ a.phi)
    return X, a.phi.T @ (D * X), a.phi.T @ (a.d * a.r), a.phi.T @ (D * a.phi), a.gamma * (a.P @ a.phi).T @ (D * a.phi)


def betonung(a):
    """Gewichte des Emphatic-TD (Interesse 1): m = (I − γP')^-1 d. Nicht auf Summe 1 normiert."""
    return np.linalg.solve(np.eye(a.n) - a.gamma * a.P.T, a.d)


def matrix_und_vektor(a, verfahren):
    """(M, c) eines Ein-Vektor-Verfahrens, für das der Lösungspunkt aus M w = c folgt: TD, TDC, GTD2 und TDRC (A, b), Residual-Gradient, Emphatic."""
    X, A, b, _, _ = bausteine(a)
    if verfahren in ("td", "tdc", "gtd2", "tdrc"):
        return A, b
    if verfahren == "rg":
        return X.T @ (a.d[:, None] * X), X.T @ (a.d * a.r)
    if verfahren == "etd":
        m = betonung(a)
        return a.phi.T @ (m[:, None] * X), a.phi.T @ (m * a.r)
    raise ValueError(verfahren)


def system(a, verfahren, alpha, beta_rel=1.0):
    """(M, c, x0) der erwarteten Aktualisierung; beta_rel = β/α (Schrittmaß des zweiten Vektors bei TDC und GTD2)."""
    k = a.k
    I = np.eye(k)
    if verfahren in ("td", "rg", "etd"):
        M, c = matrix_und_vektor(a, verfahren)
        return I - alpha * M, alpha * c, a.w0.copy()
    X, A, b, C, B = bausteine(a)
    x0 = np.concatenate([a.w0, np.zeros(k)])
    beta = alpha * beta_rel
    if verfahren == "tdc":
        M = np.block([[I - alpha * A, -alpha * B], [-beta * A, I - beta * C]])
        return M, np.concatenate([alpha * b, beta * b]), x0
    if verfahren == "gtd2":
        M = np.block([[I, alpha * A.T], [-beta * A, I - beta * C]])
        return M, np.concatenate([np.zeros(k), beta * b]), x0
    if verfahren == "tdrc":
        M = np.block([[I - alpha * A, -alpha * B], [-alpha * A, I - alpha * (C + TDRC_REG * I)]])
        return M, np.concatenate([alpha * b, alpha * b]), x0
    raise ValueError(verfahren)


def loesungspunkt(a, verfahren):
    """Gewichte des Punkts, auf den das Verfahren in Erwartung zuläuft (bei TD: der Fixpunkt, auch wenn er nie erreicht wird).
    Bei abhängigen Merkmalen: der Punkt, der von w0 aus am nächsten liegt (die Werte Φw sind eindeutig)."""
    if verfahren == "start":
        return a.w0.copy()
    if verfahren == "beste":
        return beste_gewichte(a.phi, a.v, a.mu)
    M, c = matrix_und_vektor(a, verfahren)
    return a.w0 + np.linalg.lstsq(M, c - M @ a.w0, rcond=1e-12)[0]


def wertfehler(a, w):
    """Wurzel des mit mu gewichteten mittleren quadratischen Wertfehlers; w (k,) oder (m, k)."""
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.asarray(w, float) @ a.phi.T
        return np.sqrt(((x - a.v) ** 2) @ a.mu)


def radius(M):
    return float(np.abs(np.linalg.eigvals(M)).max())


def laeuft_davon(a, verfahren, alpha, beta_rel=1.0):
    """True, wenn die erwartete Iteration bei diesem Schrittmaß davonläuft (Spektralradius > 1)."""
    return radius(system(a, verfahren, alpha, beta_rel)[0]) > 1.0 + RADIUS_TOL


def _potenz(M, c, x0, t):
    """x_t für x_{k+1} = M x_k + c in log t Matrixmultiplikationen."""
    n = len(x0)
    Z = np.zeros((n + 1, n + 1))
    Z[:n, :n] = M
    Z[:n, n] = c
    Z[n, n] = 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        Y = np.linalg.matrix_power(Z, int(t))
        return Y[:n, :n] @ x0 + Y[:n, n]


def zeitpunkte(t_max, faktor=1.1):
    """0, 1, 2, …, dann geometrisch wachsend (nur Gleitkomma-Multiplikation) bis t_max."""
    ts, t = [0], 1
    while t < t_max:
        ts.append(t)
        t = max(t + 1, int(t * faktor))
    ts.append(int(t_max))
    return ts


def verlauf(a, verfahren, alpha, beta_rel, ts):
    """Wertfehler nach t erwarteten Aktualisierungen für alle t aus ts (nicht endlich: inf)."""
    M, c, x0 = system(a, verfahren, alpha, beta_rel)
    out = []
    for t in ts:
        x = _potenz(M, c, x0, t)
        e = float(wertfehler(a, x[: a.k]))
        out.append(e if np.isfinite(e) else float("inf"))
    return out


def tempo(a, verfahren, alpha, beta_rel=1.0, tol=TOL_TEMPO, t_max=T_MAX):
    """Zahl der erwarteten Aktualisierungen, ab der der Werteabstand zum eigenen Lösungspunkt höchstens tol mal dem Anfangsabstand bleibt.

    Rückgabe: (Status, t) mit Status "ok" (t gültig), "davon" (läuft davon) oder "nicht_erreicht" (bis t_max nicht). Geprüft wird an jedem Zeitpunkt bis 2 000 und danach
    geometrisch (Schritt 1 %) bis t_max, zwischen dem letzten Ausreißer und dem nächsten Punkt halbiert."""
    M, c, x0 = system(a, verfahren, alpha, beta_rel)
    if radius(M) > 1.0 + RADIUS_TOL:
        return "davon", None
    wf = loesungspunkt(a, verfahren)
    Phi_w = a.phi
    d0 = float(np.sqrt(a.mu @ (Phi_w @ (a.w0 - wf)) ** 2))
    if d0 <= 1e-12:                           # Start liegt (bis auf Rundung) schon im Lösungspunkt
        return "ok", 0

    def abstand(x):
        with np.errstate(over="ignore", invalid="ignore"):
            d = float(np.sqrt(a.mu @ (Phi_w @ (x[: a.k] - wf)) ** 2)) / d0
        return d if np.isfinite(d) else float("inf")

    x, letzter_aussen = x0.copy(), 0
    for t in range(1, 2001):
        x = M @ x + c
        if abstand(x) > tol:
            letzter_aussen = t
    grob = [t for t in zeitpunkte(t_max, 1.01) if t > 2000]
    aussen_grob, ruhig = None, 0
    for i, t in enumerate(grob):
        d = abstand(_potenz(M, c, x0, t))
        if d > 1e6:
            return "davon", None
        aussen_grob, ruhig = (i, 0) if d > tol else (aussen_grob, ruhig + 1)
        if ruhig >= 250:                      # 250 Punkte zu je 1 % mehr: Faktor 12 ohne neuen Ausreißer
            break
    if aussen_grob is None:
        return ("ok", letzter_aussen + 1) if letzter_aussen < 2000 else ("ok", 2001)
    if aussen_grob == len(grob) - 1:
        return "nicht_erreicht", None
    lo, hi = grob[aussen_grob], grob[aussen_grob + 1]
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (m, hi) if abstand(_potenz(M, c, x0, m)) > tol else (lo, m)
    return "ok", hi


ALPHA_GITTER = tuple(2.0 ** -i for i in range(-1, 14))       # 2^1 bis 2^-13
BETA_GITTER = (0.25, 1.0, 4.0, 16.0, 64.0)


def bestes_tempo(a, verfahren, alphas=ALPHA_GITTER, betas=BETA_GITTER):
    """Kleinstes Tempo über das Schrittmaßgitter: dict mit t, alpha, beta_rel, Randmarke und dem Bereich der alpha, die 1 % innerhalb T_MAX erreichen
    (alpha außerhalb können trotzdem konvergieren, nur zu langsam); None, wenn keines."""
    beta_liste = betas if verfahren in ("tdc", "gtd2") else (1.0,)
    beste, konvergent = None, []
    for al in alphas:
        for br in beta_liste:
            status, t = tempo(a, verfahren, al, br)
            if status == "ok":
                konvergent.append(al)
                if beste is None or t < beste["t"]:
                    beste = {"t": t, "alpha": al, "beta_rel": br}
    if beste is None:
        return None
    beste["rand"] = beste["alpha"] in (alphas[0], alphas[-1])
    beste["beta_rand"] = verfahren in ("tdc", "gtd2") and beste["beta_rel"] in (betas[0], betas[-1])
    beste["alpha_min"], beste["alpha_max"] = min(konvergent), max(konvergent)
    return beste


def einzelstichprobe_punkt(a):
    """Gewichte, auf die der Residual-Gradient mit EINER Stichprobe je Schritt zuläuft: er minimiert den mittleren quadratischen TD-Fehler
    Σ d(s) P(s, s') (r + γ w·φ(s') − w·φ(s))² statt des Bellman-Fehlers (Ende zählt als s' mit Merkmalen 0)."""
    Pe = np.column_stack([a.P, np.clip(1.0 - a.P.sum(axis=1), 0.0, None)])
    phi_e = np.vstack([a.phi, np.zeros(a.k)])
    q = a.d[:, None] * Pe
    x = a.phi[:, None, :] - a.gamma * phi_e[None, :, :]
    M = np.einsum("st,sti,stj->ij", q, x, x)
    c = np.einsum("st,sti,s->i", q, x, a.r)
    return a.w0 + np.linalg.lstsq(M, c - M @ a.w0, rcond=1e-12)[0]
