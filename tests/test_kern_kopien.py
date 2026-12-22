"""Kern-Kopien: Die aus dem gemeinsamen Messkern der Reihe übernommenen Teile sind wortgleich geblieben (Prüfsumme des Quelltextes) und SplitMix64 liefert die festen
Referenzwerte. Die Prüfsummen wurden beim Bau gegen die Originale bestätigt; liegt der Planungsordner neben dem Demo-Ordner, wird zusätzlich direkt verglichen."""

import ast
import hashlib
import inspect
from pathlib import Path

import pytest

import gtd_rng as rng
import gtd_welt as W

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT.parent / "funktionsapproximation-planung" / "kern"
NAMEN = ["beste_gewichte", "fehler", "baird", "baird_verteilung", "Lager", "lager", "lager_merkmale", "onpolicy", "lager_verteilung"]
SHA_QUELLTEXT = {
    "beste_gewichte": "0b62ff6d105968dbfd197a7b6b76ee83bb18f6df52def1ae332d56ebb47a6a75",
    "fehler": "7e2714d5685bdd63f2caed2b619ba8304e8e78cbd29290feb19410ed3afc71e0",
    "baird": "daa4fc5d211c8653872bd09dc5ca092456d1f8f5c348b495800e5fb78329a6d9",
    "baird_verteilung": "4d9b7690778acec1cf7fc5f3af81776df2b013d8c427eff7fddc1ff480693d70",
    "Lager": "9dd435d821e54f5b91538b2ce8bd76ccba5b3918d92ea827182facbb3eba44d2",
    "lager": "54be32d3b684b1c7932852d03a7c6a3cd20354b18452512780373f6c399d1afc",
    "lager_merkmale": "ea0432c0a3d90b68a2a4f4d18427af9de71fb84d932260c1f48527aff4a44242",
    "onpolicy": "ea653cb5a4b679cf45a716fce6abaa05f72441d86c026c60299a703b6aee1056",
    "lager_verteilung": "bbd9784eeb70756d5187fb41fcc1a47e668f4abd4836257244481408127c50ae",
}
SHA_RNG = "18f67b654f56a105ffcd357bd8de0a56ba9dbd60170c48e5ce3a8fa1c818fc63"


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("name", NAMEN)
def test_uebernommene_funktionen_sind_wortgleich(name):
    assert _sha(inspect.getsource(getattr(W, name)).rstrip().replace("\r\n", "\n")) == SHA_QUELLTEXT[name]


def test_konstanten_wie_im_messkern():
    assert W.BAIRD_GAMMA == 0.99 and list(W.BAIRD_W0) == [1, 1, 1, 1, 1, 1, 10, 1]
    assert W.SCHNELLDREHER_PLAETZE == ((0, 0), (2, 1), (4, 1))


def test_rng_ist_wortgleich_kopiert():
    assert _sha((ROOT / "gtd_rng.py").read_text(encoding="utf-8").replace("\r\n", "\n")) == SHA_RNG


@pytest.mark.skipif(not (PLAN / "fa_welt.py").exists(), reason="Planungsordner liegt nicht neben der Demo (CI)")
def test_gegen_die_originale_im_planungsordner():
    orig = (PLAN / "fa_welt.py").read_text(encoding="utf-8")
    seg = {n.name: ast.get_source_segment(orig, n) for n in ast.parse(orig).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for name in NAMEN:
        quelle = inspect.getsource(getattr(W, name)).rstrip()
        assert quelle.endswith(seg[name].rstrip()), name            # get_source_segment ohne Dekorator
    assert (ROOT / "gtd_rng.py").read_text(encoding="utf-8") == (PLAN / "fa_rng.py").read_text(encoding="utf-8")


def _splitmix(seed, i):
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix64_referenzwerte():
    assert tuple(int(x) for x in rng.splitmix_u64(0, [0, 1, 2])) == rng.REFERENZ_SEED0
    for seed in (0, 7, 1234567):
        for i in (0, 1, 17, (60 << 48) | (5 << 32) | 77):
            assert int(rng.splitmix_u64(seed, i)) == _splitmix(seed, i)
