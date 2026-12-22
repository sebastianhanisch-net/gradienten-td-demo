"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Die Tests unten stellen sicher, dass wirklich JEDER Regler
(Seitenleiste und Hauptbereich) dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import gtd_constants as C
import gtd_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der App")


def _anderer_wert(spec, aktuell):
    if spec.optionen is not None:
        return next(o for o in spec.optionen if o != aktuell)
    return spec.hi if aktuell != spec.hi else spec.lo


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_app_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_ein_preset_setzt_jeden_regler_auch_den_ohne_eintrag(name):
    at = _app()
    for state_key, spec in P.SETTING_SPECS.items():
        regler = _regler(at, state_key)
        regler.set_value(_anderer_wert(spec, regler.value))
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    preset_key_of = {state_key: key for key, state_key in P.PRESET_KEYS.items()}
    for state_key, spec in P.SETTING_SPECS.items():
        erwartet = C.PRESETS[name].get(preset_key_of.get(state_key), spec.default)
        assert _regler(at, state_key).value == erwartet, (name, state_key)
    assert _typen(at)[name] == "primary"


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    regler.set_value(_anderer_wert(spec, regler.value)).run()
    assert not at.exception
    name = next(iter(C.PRESETS))
    assert _typen(at)[name] == "secondary"                       # ein anderes Preset darf aufleuchten, wenn die Regler genau seinem Stand entsprechen
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"
