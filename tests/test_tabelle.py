"""Die vorgerechnete Tabelle (gtd_tabelle.json) passt zum Code: Aufbau vollständig, ausgewählte Zellen neu gerechnet (Band statt Gleichheit, weil sich Rundung
zwischen Rechnern unterscheiden kann). Vollvergleich: `python tools/rechne_tabelle.py --check` (einige Minuten)."""

import pytest

import gtd_messung as M
import gtd_stich as S
import gtd_tabelle as T
import gtd_verfahren as V
import gtd_welt as W


def _nah(alt, neu):
    """None = nicht endlich; sehr große Werte nur in der Größenordnung, sehr kleine nur absolut."""
    if alt is None or neu is None:
        return alt is None and neu is None
    if max(abs(alt), abs(neu)) > 1e6:
        return 0.1 < abs(neu / alt) < 10
    return neu == pytest.approx(alt, rel=1e-3, abs=1e-9)


def test_aufbau_der_tabelle():
    d = T.laden()
    assert (d["seed"], d["laeufe"], d["T"]) == (M.SEED_BAENDER, M.LAEUFE, M.T_STICH) == (1, 100, 20000)
    assert d["punkte"] == M.stichpunkte() and d["punkte"][-1] == 20000
    for name in W.BEISPIELE:
        for v in S.VERFAHREN_STICH:
            for al in M.ALPHAS_STICH:
                punkte, q10, med, q90, maximum, punktfehler, start = T.band(name, v, al)
                assert len(punkte) == len(q10) == len(med) == len(q90)
        assert set(d["bestes"][name]) == {"td", "rg", "tdc", "gtd2", "tdrc", "etd"}


@pytest.mark.parametrize("beispiel,verfahren,alpha", [("lager5x2", "etd", 2.0 ** -6), ("baird0", "etd", 2.0 ** -10), ("lager3x2", "tdc", 2.0 ** -6)])
def test_band_neu_gerechnet(beispiel, verfahren, alpha):
    punkte, q10, med, q90, maximum, _, _ = T.band(beispiel, verfahren, alpha)
    neu = M.band(beispiel, verfahren, alpha)
    for i in (0, len(punkte) // 2, len(punkte) - 1):
        assert _nah(med[i], neu["median"][i]), (punkte[i], med[i], neu["median"][i])
        assert _nah(q10[i], neu["q10"][i]) and _nah(q90[i], neu["q90"][i])
    assert _nah(maximum, neu["max"])


@pytest.mark.parametrize("beispiel,verfahren", [("lager5x2", "rg"), ("lager5x2", "etd"), ("lager3x2", "etd"), ("lager5x2", "tdrc")])
def test_bestes_schrittmass_neu_gerechnet(beispiel, verfahren):
    alt = T.bestes(beispiel)[verfahren]
    neu = V.bestes_tempo(W.aufgabe(beispiel), verfahren)
    if alt is None:
        assert neu is None
        return
    assert neu["t"] == pytest.approx(alt["t"], rel=0.01)
    assert (neu["alpha"], neu["beta_rel"]) == (alt["alpha"], alt["beta_rel"])


def test_zaehlung_der_lagerfaelle_neu_gerechnet():
    """Ein Teil der vier (27.806 Fälle); alle vier vergleicht `--check`."""
    alt = T.faelle()["teile"]["linear|0.9"]
    neu = M.zaehle("linear", 0.9)
    assert (neu["gesamt"], neu["kippt"], neu["schlechter"]) == (alt["gesamt"], alt["kippt"], alt["schlechter"])
    for k in ("td", "rg", "etd", "beste"):
        assert _nah(alt["maximum"][k], neu["maximum"][k]) or alt["maximum"][k] < 1e-9
