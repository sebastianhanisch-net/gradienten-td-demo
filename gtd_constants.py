"""Konstanten: Beispiele, Regler-Werte, Farben und Presets."""

BEISPIEL_NAMEN = {
    "lager5x2": "Lager 5 × 2 (Schnelldreher)",
    "lager3x2": "Lager 3 × 2 (Werte darstellbar)",
    "baird0": "Baird (Belohnung 0)",
    "baird1": "Baird (Belohnung −1)",
}
BEISPIELE = tuple(BEISPIEL_NAMEN)

ALPHAS = tuple(2.0 ** -i for i in range(10, -2, -1))      # 2^-10 bis 2^1: Schrittmaß der erwarteten Aktualisierung
DEFAULT_ALPHA = 0.25
BETAS = (0.25, 1.0, 4.0, 16.0, 64.0)                     # β/α (Schrittmaß des zweiten Vektors bei TDC)
DEFAULT_BETA = 1.0
T_MAX_KURVE = 10 ** 6                                    # Achse des Verlaufs: eine Million erwartete Aktualisierungen

VERFAHREN_WAHL = ("td", "rg", "tdc", "etd")
DEFAULT_E1 = "tdc"
DEFAULT_E3 = "tdc"
ALPHAS_STICH = (2.0 ** -10, 2.0 ** -6, 2.0 ** -3)        # müssen gtd_messung.ALPHAS_STICH entsprechen (Test)
DEFAULT_ALPHA_STICH = 2.0 ** -6

SEED_MAX, DEFAULT_SEED = 999999, 7
P2_MIN, P2_MAX, DEFAULT_P2 = 0.0, 1.0, 0.9               # Anteil der Aktualisierungen in Zustand 1 (zwei Zustände)
Q_MIN, Q_MAX, DEFAULT_Q = 0.1, 0.9, 0.5                  # A-presplit: Anteil der Fahrten, die in A1 beginnen
RUTSCH_MIN, RUTSCH_MAX, DEFAULT_RUTSCH = 0.0, 0.5, 0.2   # Lager mit Rutschen: Wahrscheinlichkeit, stehen zu bleiben
RUTSCH_LAGER = {"3x2": "Lager 3 × 2", "5x2": "Lager 5 × 2"}

FARBEN = {"td": "#d62728", "rg": "#4c78a8", "tdc": "#e8853d", "etd": "#2F6B65", "beste": "#7f7f7f", "start": "#bbbbbb"}
FARBE_WAHR = "#111111"
FEHLER_UNTEN, FEHLER_OBEN = 1e-3, 1e4                    # Anzeigefenster der Fehlerkurven (log); Werte außerhalb werden am Rand gezeichnet

PRESETS = {
    "Lager 5 × 2: verschiedene Lösungspunkte": {},
    "Lager 3 × 2: alle beim wahren Wert": {"beispiel": "lager3x2"},
    "Baird: dasselbe Ziel, sehr verschieden schnell": {"beispiel": "baird0"},
    "Schrittmaß zu groß": {"alpha": 1.0},
    "Stichproben: Emphatic auf Baird scheitert": {"beispiel": "baird0", "e3": "etd", "e3a": 2.0 ** -10},
}
PRESET_HELP = {
    "Lager 5 × 2: verschiedene Lösungspunkte": "Voreinstellung: Lager mit zwei Merkmalen plus Konstante, 90 % der Aktualisierungen gezielt an drei Plätzen. Emphatic-TD, Residual-Gradient und TDC haben je einen eigenen Lösungspunkt, verschieden weit von den wahren Werten; TDC teilt seinen mit dem TD-Fixpunkt.",
    "Lager 3 × 2: alle beim wahren Wert": "Die wahren Werte sind mit den Merkmalen exakt darstellbar; alle Lösungspunkte treffen sie.",
    "Baird: dasselbe Ziel, sehr verschieden schnell": "Baird-Gegenbeispiel: Alle Verfahren außer Semi-Gradient-TD laufen in Erwartung auf den wahren Wert zu. Bei α = 0,25 brauchen TDC und Residual-Gradient rund 605.000 erwartete Aktualisierungen, Emphatic-TD 2.",
    "Schrittmaß zu groß": "Lager 5 × 2 mit α = 1: auch ein Verfahren, das sonst nicht davonläuft, tut es jetzt.",
    "Stichproben: Emphatic auf Baird scheitert": "Emphatic-TD mit einzelnen Übergängen auf Baird bei α = 2⁻¹⁰.",
}
