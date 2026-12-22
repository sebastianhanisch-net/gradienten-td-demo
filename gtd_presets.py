"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import gtd_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    optionen: tuple | None = None      # Auswahlregler: nur diese Werte sind gültig


SETTING_SPECS = {
    "beispiel_wahl": SettingSpec("beispiel", str, "lager5x2", optionen=C.BEISPIELE),
    "alpha_wahl": SettingSpec("alpha", float, C.DEFAULT_ALPHA, optionen=C.ALPHAS),
    "beta_wahl": SettingSpec("beta", float, C.DEFAULT_BETA, optionen=C.BETAS),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "p2_slider": SettingSpec("p2", float, C.DEFAULT_P2, C.P2_MIN, C.P2_MAX),
    "e1_verfahren": SettingSpec("e1", str, C.DEFAULT_E1, optionen=C.VERFAHREN_WAHL),
    "e3_verfahren": SettingSpec("e3", str, C.DEFAULT_E3, optionen=C.VERFAHREN_WAHL),
    "e3_alpha": SettingSpec("e3a", float, C.DEFAULT_ALPHA_STICH, optionen=C.ALPHAS_STICH),
    "e4_q": SettingSpec("q", float, C.DEFAULT_Q, C.Q_MIN, C.Q_MAX),
    "e4_lager": SettingSpec("lager", str, "3x2", optionen=tuple(C.RUTSCH_LAGER)),
    "e4_p": SettingSpec("rutsch", float, C.DEFAULT_RUTSCH, C.RUTSCH_MIN, C.RUTSCH_MAX),
}
# Schlüssel im Preset -> Regler
PRESET_KEYS = {spec.url_param: key for key, spec in SETTING_SPECS.items()}


def _passend(spec, wert):
    """Wert auf den erlaubten Bereich begrenzen (bei Auswahlen: nächster Zahlenwert bzw. Standard)."""
    if spec.optionen is not None:
        if wert in spec.optionen:
            return wert
        if spec.caster is float:
            return min(spec.optionen, key=lambda o: abs(o - wert))
        return spec.default
    if spec.lo is not None:
        wert = max(spec.lo, wert)
    if spec.hi is not None:
        wert = min(spec.hi, wert)
    return wert


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die erlaubten Werte begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if isinstance(value, float) and value != value:      # nan
                continue
            st.session_state[state_key] = _passend(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
