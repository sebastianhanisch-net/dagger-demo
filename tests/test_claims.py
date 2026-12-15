"""Jede Zahl der README (Abschnitt „Befunde“) wird hier nachgerechnet, mit denselben Funktionen wie in der App (`dag_evaluation`, `dagger`).

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 x 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), je Runde ein Lauf des Lerners, Mittel des Regrets über die Labyrinthe, Regret
„Ausfall“ über 5. Zur Stabilität dienen zwei weitere Mengen von je 40 Labyrinthen (Seeds 200000 bis 200039 und 300000 bis 300039). Der Gang ist ein fester Gang der Länge 20 mit 40 Zufalls-Seeds."""

from functools import lru_cache
from pathlib import Path

import pytest

import dag_constants as C
import dag_evaluation as ev
import dagger as D

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
BASEN = (100000, 200000, 300000)
TABELLE, NN, BAUM3, BAUM5 = 0, 1, 4, 6


@lru_cache(maxsize=None)
def faelle(basis: int) -> dict:
    return {f["name"].split(":")[0] + ":" + f["name"].split(":")[1][:12]: f["verlauf"] for f in ev.faelle_verlauf(seeds=tuple(range(basis, basis + 40)))}


def fall(basis: int, nr: int) -> list:
    """nr: 0 Pfadfehler heilbar, 1 Kapazität, 2 nichts zu heilen, 3 Rauschen Baum 5, 4 Rauschen Tabelle, 5 Gang."""
    return list(faelle(basis).values())[nr]


def ausfaelle(v, k):
    return v[k]["dagger_ausfall"], v[k]["bc_ausfall"]


def test_die_sechs_faelle_sind_die_der_app():
    assert len(ev.FAELLE) == 6 and len({f[0] for f in ev.FAELLE}) == 6 and len(faelle(100000)) == 6      # sechs verschiedene Fälle, keiner geht beim Zusammenführen verloren
    assert [(f[1], f[2], f[3]) for f in ev.FAELLE] == [("labyrinth", 0, 6), ("labyrinth", 0, 4), ("labyrinth", 0, 0), ("labyrinth", 10, 6), ("labyrinth", 10, 0), ("gang", 5, 0)]


def test_heilbar_baum5_ohne_rutschen_dagger_heilt_verhaltensklonen_nicht():
    v = fall(100000, 0)
    assert ev.reihe_text(v, "dagger") == "23,25 → 8,85 → 10,65 → 5,40 → 0,00" and ev.reihe_text(v, "bc") == "23,25 → 23,25 → 23,25 → 23,25 → 23,25"
    assert [ausfaelle(v, k)[0] for k in C.RUNDEN_ZEIGEN] == [13, 5, 6, 3, 0] and {ausfaelle(v, k)[1] for k in C.RUNDEN_ZEIGEN} == {13}
    assert v[2]["dagger"] > v[1]["dagger"]               # nicht jede Runde ist besser (8,85 → 10,65)
    assert [ausfaelle(fall(b, 0), 10) for b in BASEN[1:]] == [(1, 8), (0, 9)]
    assert [ev.zahl(fall(b, 0)[0]["dagger"]) for b in BASEN[1:]] == ["14,40", "16,15"]


def test_kapazitaet_baum3_ohne_rutschen_dagger_heilt_nur_zum_teil():
    v = fall(100000, 1)
    assert ev.reihe_text(v, "dagger") == "55,60 → 53,80 → 44,80 → 41,35 → 39,50" and ev.reihe_text(v, "bc") == "55,60 → 55,60 → 55,60 → 55,60 → 55,60"
    assert [ausfaelle(v, k)[0] for k in C.RUNDEN_ZEIGEN] == [31, 30, 25, 23, 22] and {ausfaelle(v, k)[1] for k in C.RUNDEN_ZEIGEN} == {31}
    assert [ausfaelle(fall(b, 1), 10) for b in BASEN[1:]] == [(20, 22), (16, 30)]


def test_der_weg_des_experten_wird_von_baum3_oft_nicht_fehlerfrei_gelernt_von_baum5_seltener():
    zaehlung = {b: [ev.weg_gelernt_zaehlung(ev.feste_instanzen(10, 22, 0, tuple(range(b, b + 40))), "Baum", t) for t in (3, 5)] for b in BASEN}
    assert zaehlung == {100000: [8, 26], 200000: [13, 32], 300000: [10, 30]}
    for lerner in (TABELLE, NN):
        s = ev.Settings(lerner=lerner)
        assert ev.weg_gelernt_zaehlung(ev.feste_instanzen(10, 22, 0), s.art, s.tiefe) == 40


def test_tabelle_ohne_rutschen_hat_nichts_zu_heilen():
    for b in BASEN:
        v = fall(b, 2)
        assert all(z["dagger"] == pytest.approx(0.0, abs=1e-9) and z["bc"] == pytest.approx(0.0, abs=1e-9) and z["dagger_ausfall"] == z["bc_ausfall"] == 0 for z in v)


def test_rauschen_mit_rutschen_tabelle_dagger_liegt_hinter_verhaltensklonen():
    v = fall(100000, 4)
    assert ev.reihe_text(v, "dagger") == "11,16 → 7,55 → 5,63 → 4,58 → 2,99" and ev.reihe_text(v, "bc") == "11,16 → 5,98 → 5,08 → 3,60 → 2,33"
    assert [ausfaelle(v, k) for k in C.RUNDEN_ZEIGEN] == [(38, 38), (29, 23), (23, 16), (17, 7), (7, 1)]
    assert [ausfaelle(fall(b, 4), 10) for b in BASEN] == [(7, 1), (6, 0), (5, 0)]


def test_rauschen_mit_rutschen_baum5_uneinheitlich():
    v = fall(100000, 3)
    assert ev.reihe_text(v, "dagger") == "16,63 → 12,17 → 11,70 → 11,28 → 12,67" and ev.reihe_text(v, "bc") == "16,63 → 17,50 → 17,17 → 15,07 → 12,92"
    assert [ausfaelle(fall(b, 3), 10) for b in BASEN] == [(12, 24), (20, 22), (10, 10)]


def test_billiger_fehler_im_gang_gleichauf_und_ohne_ausfall():
    v = fall(100000, 5)
    assert ev.reihe_text(v, "dagger") == "1,88 → 1,82 → 1,77 → 1,62 → 1,45" and ev.reihe_text(v, "bc") == "1,88 → 1,81 → 1,79 → 1,60 → 1,38"
    for b in BASEN:
        assert all(z["dagger_ausfall"] == z["bc_ausfall"] == 0 for z in fall(b, 5))


def test_standardfall_seed_36_dagger_heilt_in_einer_runde():
    s = ev.Settings()
    assert (s.seed, s.lerner_name, s.rutschen, s.je_runde) == (36, "Baum, Tiefe 5", 0, 1)
    a = ev.analysiere(s)
    assert a.inst.lab.n_zustaende == 68 and a.inst.T == 80 and len(a.pfad) - 1 == 18 and ev.zahl(a.runden[0].bew.rueckgabe_experte) == "-8,00"
    assert [ev.zahl(r.bew.regret) for r in a.runden] == ["72,00"] + ["0,00"] * 10 and [ev.zahl(r.bc_bew.regret) for r in a.runden] == ["72,00"] * 11
    assert [r.n_etiketten for r in a.runden[:3]] == [18, 98, 116] and [r.n_zustaende for r in a.runden[:3]] == [18, 18, 18]
    assert ev.prozent(a.runden[0].bew.pfadtreffer) != "100,0 %" and ev.prozent(a.runden[1].bew.pfadtreffer) == "100,0 %"


def test_kapazitaet_seed_36_baum3_bleibt_in_allen_runden_bei_72():
    p = C.PRESETS["Kapazität: Baum Tiefe 3"]
    a = ev.analysiere(ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["je_runde"], p["lerner"], p["runde"]))
    assert [ev.zahl(r.bew.regret) for r in a.runden] == ["72,00"] * 11 and [ev.zahl(r.bc_bew.regret) for r in a.runden] == ["72,00"] * 11
    assert not ev.weg_fehlerfrei_gelernt(a.inst, "Baum", 3)
    assert not ev.weg_fehlerfrei_gelernt(a.inst, "Baum", 5)   # auch Tiefe 5 lernt den Weg ungewichtet nicht fehlerfrei; DAgger heilt trotzdem (andere Gewichte)


def test_rauschen_seed_36_ein_einzelnes_labyrinth_schwankt():
    p = C.PRESETS["Rauschen: mit Rutschen (10 %)"]
    a = ev.analysiere(ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["je_runde"], p["lerner"], p["runde"]))
    assert [ev.zahl(r.bew.regret) for r in a.runden[:5]] == ["19,46", "19,33", "0,06", "2,87", "2,87"]
    assert [ev.zahl(r.bc_bew.regret) for r in a.runden[:5]] == ["19,46", "19,46", "19,33", "0,06", "19,39"]


def test_kleiner_fall_dagger_heilt_in_runde_2_und_faellt_in_runde_8_zurueck():
    a = ev.analysiere(ev.Settings(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 0, 1, C.KLEIN_LERNER, 2))
    assert [round(r.bew.regret) for r in a.runden] == [36, 36, 0, 0, 0, 0, 0, 0, 36, 36, 36] and a.inst.lab.n_zustaende == 7
    assert [r.n_etiketten for r in a.runden[:4]] == [6, 38, 70, 76] and [r.n_etiketten for r in a.runden][8:] == [106, 138, 170]
    from collections import Counter
    z = Counter(s for s, _a in D.datensatz(a.inst, C.KLEIN_SEED, "Baum", 2, 8))
    assert dict(z) == {0: 7, 1: 7, 3: 38, 4: 36, 5: 9, 6: 9}           # die Felder, an denen der Lerner hing, tragen die meisten Etiketten
    assert a.runden[7].politik.argmax(axis=1)[0] == 1 and a.runden[8].politik.argmax(axis=1)[0] == 0     # Runde 8: Feld 0 bekommt Norden


def test_rueckgabe_des_experten_im_mittel_ohne_und_mit_rutschen():
    import bewertung as B
    for rutschen, mittel in ((0, "-8,20"), (10, "-10,37")):
        r = [B.rueckgabe(i.lab, i.experte, i.T) for _s, i in ev.feste_instanzen(10, 22, rutschen)]
        assert ev.zahl(sum(r) / len(r)) == mittel


def test_etiketten_sind_nicht_gleich_felder():
    a = ev.analysiere(ev.Settings())
    assert a.runden[1].n_etiketten == 98 and a.runden[1].n_zustaende == 18


def test_readme_nennt_die_gemessenen_zahlen():
    for s in ("23,25", "8,85", "10,65", "5,40", "55,60", "39,50", "41,35", "16,63", "12,67", "17,50", "11,16", "2,99", "5,98", "2,33", "1,88", "1,45", "1,38",
              "72,00", "0,06", "19,46", "36", "76", "138", "1014", "1760", "746", "539", "660", "98", "116", "−8,20", "−10,37"):
        assert s in README, s
