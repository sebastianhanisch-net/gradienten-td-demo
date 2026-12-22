"""Presets: Vollständigkeit, gültige Werte, und je Preset die erwarteten Verdikt-Zeilen der laufenden App."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import gtd_constants as C
import gtd_messung as M
import gtd_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
STANDARD, LAGER32, BAIRD, GROSS, EMPH = list(C.PRESETS)

# Verdikt-Stücke je Preset: Kernfrage (E1), Tempo (E2), Stichproben (E3)
ERWARTET = {
    STANDARD: ["**Jedes hat seinen eigenen Punkt.**", "Residual-Gradient nach 1065, TDC nach 2692, Emphatic-TD nach 77.", "**Am Lösungspunkt.** TDC"],
    LAGER32: ["**Alle gleich:**", "Residual-Gradient nach 1159, TDC nach 1455, Emphatic-TD nach 61.", "**Am Lösungspunkt.** TDC"],
    BAIRD: ["**Alle gleich:**", "Residual-Gradient nach 605.526, TDC nach 604.973, Emphatic-TD nach 2.", "**Noch unterwegs.** TDC"],
    GROSS: ["**Jedes hat seinen eigenen Punkt.**", "**TDC läuft davon.**", "**Am Lösungspunkt.** TDC"],
    EMPH: ["**Alle gleich:**", "Emphatic-TD nach 2.", "**Scheitert.** Emphatic-TD"],
}


def test_jedes_preset_hat_einen_hilfetext_und_nur_gueltige_werte():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert C.PRESET_HELP[name]
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert spec.optionen is None or wert in spec.optionen, (name, key)


def test_stichproben_schrittmasse_stimmen_mit_der_tabelle_ueberein():
    assert C.ALPHAS_STICH == tuple(sorted(M.ALPHAS_STICH))
    assert C.DEFAULT_ALPHA_STICH in C.ALPHAS_STICH


def test_permalink_werte_werden_begrenzt():
    assert P._passend(P.SETTING_SPECS["alpha_wahl"], 0.3) == 0.25
    assert P._passend(P.SETTING_SPECS["beispiel_wahl"], "unsinn") == "lager5x2"
    assert P._passend(P.SETTING_SPECS["e4_p"], 9.0) == C.RUTSCH_MAX
    assert P._passend(P.SETTING_SPECS["seed_input"], -5) == 0


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_erwarteten_verdikte(name):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    texte = [e.value for e in [*at.success, *at.info, *at.warning]]
    for stueck in ERWARTET[name]:
        assert any(stueck in t for t in texte), (name, stueck, texte)
