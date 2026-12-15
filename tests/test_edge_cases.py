"""Randfälle (DEMO-PLAYBOOK §1d): die Ecken des Reglerraums und kleine, degenerierte Eingaben."""

import itertools

import numpy as np
import pytest

import dag_constants as C
import dag_evaluation as ev
import dagger as D


@pytest.mark.parametrize("groesse,regal,rutschen,je", list(itertools.product((C.GROESSE_MIN, C.GROESSE_MAX), (C.REGAL_MIN, C.REGAL_MAX), (0, C.RUTSCHEN_MAX), (1, C.JE_RUNDE_MAX))))
def test_jede_ecke_des_labyrinth_reglerraums_laeuft_durch(groesse, regal, rutschen, je):
    for lerner in (0, 9):
        a = ev.analysiere(ev.Settings(groesse, regal, 1, rutschen, je, lerner, C.RUNDE_MAX))
        assert len(a.runden) == C.RUNDE_MAX + 1 and a.gezeigt.k == C.RUNDE_MAX
        assert all(np.isfinite(r.bew.regret) and np.isfinite(r.bc_bew.regret) and r.n_etiketten >= r.n_zustaende >= 1 for r in a.runden)
        assert all(a.inst.lab.ziel not in r.spur for r in a.runden)


def test_die_gezeigte_runde_wird_auf_die_grenzen_begrenzt():
    assert ev.analysiere(ev.Settings(runde=C.RUNDE_MAX)).gezeigt.k == C.RUNDE_MAX
    assert ev.analysiere(ev.Settings(runde=0)).gezeigt.k == 0


def test_null_runden_liefern_nur_runde_0():
    inst = D.baue_labyrinth(6, 22, 5, 0)
    rs = D.dagger(inst, 5, "Tabelle", 0, 0, 1)
    assert len(rs) == 1 and rs[0].k == 0 and rs[0].bew == rs[0].bc_bew


def test_viele_seeds_im_kleinsten_raster():
    for seed in range(60):
        a = ev.analysiere(ev.Settings(C.GROESSE_MIN, 35, seed, 20, 1, 3, 3))
        assert a.inst.lab.n_zustaende >= 2 and np.isfinite(a.gezeigt.bew.regret)


def test_verlauf_mit_einer_instanz_und_reihe_text_bei_kurzer_liste():
    paare = ev.feste_instanzen(6, 22, 0, seeds=(100000,))
    z = ev.verlauf(paare, "Baum", 3, 1, runden=3)
    assert len(z) == 4 and z[0]["n"] == 1 and z[0]["dagger"] == pytest.approx(z[0]["bc"])
    assert ev.reihe_text(z, "dagger") .count("→") == 2      # nur die Runden 0, 1, 2 der Auswahl (0, 1, 2, 5, 10) existieren


def test_zahlen_im_deutschen_format():
    assert ev.zahl(3.14159) == "3,14" and ev.zahl(0.0) == "0,00" and ev.prozent(0.056) == "5,6 %"
