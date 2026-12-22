"""End-to-end Smoke-Test über Streamlits AppTest: Standard, jeder Button, jeder Regler an den Rändern, jede Auswahl, Permalink, PDF erst auf Klick."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import gtd_constants as C
import gtd_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _ok(at, *hinweis):
    assert not at.exception, (*hinweis, [str(e) for e in at.exception])


def test_app_loads_without_exception():
    at = _fresh_app()
    assert not at.error


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        _ok(at, label)


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert len(labels) == 3
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            slider.set_value(slider.min if edge == "min" else slider.max).run(timeout=TIMEOUT)
            _ok(at, label, edge)


@pytest.mark.parametrize("art,key", [("selectbox", "beispiel_wahl"), ("select_slider", "alpha_wahl"), ("select_slider", "beta_wahl"),
                                     ("select_slider", "e3_alpha"), ("radio", "e1_verfahren"), ("radio", "e3_verfahren"), ("radio", "e4_lager")])
def test_jede_auswahl_laeuft_durch(art, key):
    at = _fresh_app()
    for wert in P.SETTING_SPECS[key].optionen:
        getattr(at, art)(key=key).set_value(wert).run(timeout=TIMEOUT)
        _ok(at, key, wert)


@pytest.mark.parametrize("beispiel", ["lager5x2", "baird0"])
def test_beispiele_mit_extremen_schrittmassen(beispiel):
    at = _fresh_app()
    at.selectbox(key="beispiel_wahl").set_value(beispiel).run(timeout=TIMEOUT)
    for alpha in (min(C.ALPHAS), max(C.ALPHAS)):
        for beta in (min(C.BETAS), max(C.BETAS)):
            at.select_slider(key="alpha_wahl").set_value(alpha)
            at.select_slider(key="beta_wahl").set_value(beta).run(timeout=TIMEOUT)
            _ok(at, beispiel, alpha, beta)
    for v in C.VERFAHREN_WAHL:
        at.radio(key="e3_verfahren").set_value(v)
        at.select_slider(key="e3_alpha").set_value(max(C.ALPHAS_STICH)).run(timeout=TIMEOUT)
        _ok(at, beispiel, v)


def test_permalink_wird_uebernommen_und_begrenzt():
    at = AppTest.from_file(APP_PATH)
    for k, v in {"beispiel": "baird1", "alpha": "0.3", "seed": "42", "rutsch": "7", "e3": "etd", "lager": "5x2", "q": "0.2"}.items():
        at.query_params[k] = v
    at.run(timeout=TIMEOUT)
    _ok(at)
    assert at.selectbox(key="beispiel_wahl").value == "baird1"
    assert at.select_slider(key="alpha_wahl").value == 0.25
    assert at.number_input(key="seed_input").value == 42
    assert at.slider(key="e4_p").value == C.RUTSCH_MAX
    assert at.radio(key="e3_verfahren").value == "etd" and at.radio(key="e4_lager").value == "5x2"
    assert at.slider(key="e4_q").value == pytest.approx(0.2)


def test_die_adresszeile_spiegelt_die_einstellungen():
    at = _fresh_app()
    at.selectbox(key="beispiel_wahl").set_value("lager3x2").run(timeout=TIMEOUT)
    assert at.query_params["beispiel"] in ("lager3x2", ["lager3x2"])      # je nach Streamlit-Version Text oder Liste
    assert at.query_params["alpha"] in ("0.25", ["0.25"])


def test_pdf_erst_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    next(b for b in at.button if b.label.startswith("📄")).click().run(timeout=TIMEOUT)
    _ok(at)
    assert len(at.get("download_button")) == 1
    at.selectbox(key="beispiel_wahl").set_value("baird0").run(timeout=TIMEOUT)
    assert not at.get("download_button")                       # alter Bericht passt nicht mehr zur Einstellung


def test_zufalls_seed_aendert_nur_den_eigenen_lauf():
    at = _fresh_app()
    text = lambda: next(c.value for c in at.caption if c.value.startswith("Ihr Lauf (Zufalls-Seed"))
    vorher = text()
    verdikt = [e.value for e in at.success]
    at.number_input(key="seed_input").set_value(1234).run(timeout=TIMEOUT)
    _ok(at)
    assert text() != vorher and "1234" in text()
    assert [e.value for e in at.success] == verdikt
