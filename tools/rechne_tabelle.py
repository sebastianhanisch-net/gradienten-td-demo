"""Erzeugt `gtd_tabelle.json` (Stichprobenbänder, bestes Schrittmaß, Zählung der Lagerfälle). Laufzeit einige Minuten.

    python tools/rechne_tabelle.py          # schreibt die Datei
    python tools/rechne_tabelle.py --check  # rechnet neu und vergleicht mit der Datei (relative Toleranz 1e-4), schreibt nichts"""

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gtd_messung as M  # noqa: E402

ZIEL = ROOT / "gtd_tabelle.json"
TOL = 1e-4


def unterschiede(a, b, pfad="", tol=TOL):
    """Liste der Stellen, an denen zwei JSON-Bäume abweichen (Zahlen mit relativer Toleranz, sehr große und winzige Werte nur in der Größenordnung)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{pfad}: Schlüssel {sorted(set(a) ^ set(b))}"]
        return [u for k in a for u in unterschiede(a[k], b[k], f"{pfad}/{k}", tol)]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        return [u for i, (x, y) in enumerate(zip(a, b)) for u in unterschiede(x, y, f"{pfad}/{i}", tol)]
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return [] if a == b else [f"{pfad}: {a} gegen {b}"]
    a, b = float(a), float(b)
    if abs(a) < 1e-9 and abs(b) < 1e-9:
        return []
    if abs(a) > 1e6 and abs(b) > 1e6:
        return [] if abs(math.log10(abs(a)) - math.log10(abs(b))) < 0.5 else [f"{pfad}: {a} gegen {b}"]
    return [] if math.isclose(a, b, rel_tol=tol) else [f"{pfad}: {a} gegen {b}"]


def main():
    t0 = time.time()
    neu = json.loads(json.dumps(M.tabelle(lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True))))
    if "--check" in sys.argv:
        alt = json.loads(ZIEL.read_text(encoding="utf-8"))
        u = unterschiede(alt, neu)
        for zeile in u[:40]:
            print("  ", zeile)
        print(f"GESAMT: {len(u)} Abweichungen")
        sys.exit(1 if u else 0)
    ZIEL.write_text(json.dumps(neu, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"geschrieben: {ZIEL} ({ZIEL.stat().st_size} Byte, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
