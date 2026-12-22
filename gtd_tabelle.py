"""Liest die vorgerechnete Tabelle `gtd_tabelle.json` (Erzeuger: tools/rechne_tabelle.py)."""

import json
from functools import lru_cache
from pathlib import Path

PFAD = Path(__file__).resolve().parent / "gtd_tabelle.json"


@lru_cache(maxsize=1)
def laden():
    return json.loads(PFAD.read_text(encoding="utf-8"))


def band(beispiel, verfahren, alpha):
    """(punkte, q10, median, q90, max, punktfehler, startfehler) der Stichprobenläufe; None in den Listen heißt: nicht endlich."""
    d = laden()
    s = d["stichproben"][beispiel]
    z = s[verfahren]["alpha"][repr(alpha)]
    return d["punkte"], z["q10"], z["median"], z["q90"], z["max"], s[verfahren]["punkt"], s["start"]


def bestes(beispiel):
    return laden()["bestes"][beispiel]


def faelle():
    return laden()["faelle"]


def etd_seeds():
    return laden()["etd_seeds"]
