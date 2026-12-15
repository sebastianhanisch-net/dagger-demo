"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet."""

import dag_constants as C
import dag_evaluation as ev
import dag_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    p = C.PRESETS[next(iter(C.PRESETS))]
    assert ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["je_runde"], p["lerner"], p["runde"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_lerner_index_und_namen_passen_zusammen():
    assert len(C.LERNER_NAMEN) == C.LERNER_MAX - C.LERNER_MIN + 1
    assert [ev.Settings(lerner=i).art for i in range(10)] == ["Tabelle", "1-NN"] + ["Baum"] * 8
    assert C.LERNER_NAMEN[C.DEFAULT_LERNER] == "Baum, Tiefe 5" and ev.Settings().tiefe == 5


def test_jedes_preset_rechnet_und_der_kleine_fall_zeigt_den_handgerechneten_verlauf():
    for name, p in C.PRESETS.items():
        a = ev.analysiere(ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["je_runde"], p["lerner"], p["runde"]))
        assert a.gezeigt.k == p["runde"], name
    p = C.PRESETS["Kleiner Fall (7 Felder)"]
    a = ev.analysiere(ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["je_runde"], p["lerner"], p["runde"]))
    assert a.inst.lab.n_zustaende == 7 and [round(r.bew.regret) for r in a.runden[:4]] == [36, 36, 0, 0]
