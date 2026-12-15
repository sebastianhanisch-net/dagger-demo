"""Schicht Eigenschaften (ORACLE-PLAYBOOK §5): Aussagen, die für jedes Labyrinth gelten müssen, an den 40 festen Labyrinthen und in zwei Prozessen."""

import subprocess
import sys
from pathlib import Path

import pytest

import dag_constants as C
import dag_evaluation as ev
import dagger as D

TABELLE, NN, BAUM3, BAUM5 = 0, 1, 4, 6
WURZEL = Path(__file__).resolve().parent.parent


def _reihen(rutschen, lerner, runden=10, je=1):
    s = ev.Settings(lerner=lerner)
    return [D.dagger(inst, seed, s.art, s.tiefe, runden, je) for seed, inst in ev.feste_instanzen(10, 22, rutschen)]


def test_ohne_rutschen_aendern_mehr_laeufe_des_experten_verhaltensklonen_nicht():
    """Der Weg des Experten ist ohne Rutschen immer derselbe: der Datensatz von Verhaltensklonen und damit sein Regret bleiben in jeder Runde gleich."""
    for lerner in (BAUM3, BAUM5):
        for rs in _reihen(0, lerner):
            assert all(r.bc_bew.regret == pytest.approx(rs[0].bc_bew.regret, abs=1e-9) for r in rs)


def test_ohne_rutschen_hat_tabelle_und_1nn_nichts_zu_heilen():
    for lerner in (TABELLE, NN):
        for rs in _reihen(0, lerner):
            assert all(r.bew.regret == pytest.approx(0.0, abs=1e-9) and r.bc_bew.regret == pytest.approx(0.0, abs=1e-9) for r in rs)


def test_runde_0_ist_bei_beiden_verfahren_gleich_und_die_datensaetze_wachsen():
    for rutschen in (0, 10):
        for rs in _reihen(rutschen, BAUM5, runden=5):
            assert rs[0].bew == rs[0].bc_bew
            assert all(a.n_etiketten < b.n_etiketten and a.n_zustaende <= b.n_zustaende for a, b in zip(rs, rs[1:]))


def test_je_runde_kommen_hoechstens_je_runde_mal_t_etiketten_dazu():
    for je in (1, 2, 5):
        for rs in _reihen(10, BAUM5, runden=3, je=je):
            for a, b in zip(rs, rs[1:]):
                assert 0 < b.n_etiketten - a.n_etiketten <= je * 80 and b.bc_laeufe == 1 + je * b.k


def test_die_neuen_zustaende_stehen_vorher_nicht_im_datensatz():
    for rs in _reihen(10, BAUM5, runden=6):
        gesehen = set(rs[0].neue)
        for r in rs[1:]:
            assert not (set(r.neue) & gesehen)
            gesehen |= set(r.neue)
        assert len(gesehen) == rs[-1].n_zustaende


def test_regret_ist_nie_stark_negativ():
    """Der Experte ist nur für abgezinste Rückgabe optimal; knapp unter 0 ist möglich, deutlich darunter nicht."""
    for rutschen in (0, 10):
        for rs in _reihen(rutschen, BAUM3, runden=5):
            assert all(r.bew.regret > -1.0 and r.bc_bew.regret > -1.0 for r in rs)


def test_das_ergebnis_haengt_nur_vom_zufalls_seed_ab_auch_in_einem_zweiten_prozess():
    code = ("import sys; sys.path.insert(0, %r); import dagger as D; inst = D.baue_labyrinth(10, 22, 100003, 10); "
            "rs = D.dagger(inst, 100003, 'Baum', 5, 5, 1); print(repr([round(r.bew.regret, 9) for r in rs]), [r.n_etiketten for r in rs])" % str(WURZEL))
    ausgaben = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={"PYTHONHASHSEED": str(h), "PATH": ""}).stdout for h in (1, 2)}
    inst = D.baue_labyrinth(10, 22, 100003, 10)
    rs = D.dagger(inst, 100003, "Baum", 5, 5, 1)
    ich = f"{[round(r.bew.regret, 9) for r in rs]!r} {[r.n_etiketten for r in rs]}\n"
    assert ausgaben == {ich}


def test_der_gang_ist_fuer_alle_seeds_derselbe_nur_die_laeufe_unterscheiden_sich():
    paare = ev.gang_instanzen()
    assert len({id(inst) for _s, inst in paare}) == 1 and len(paare) == len(C.SWEEP_SEEDS)
