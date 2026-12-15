"""Orakel (ORACLE-PLAYBOOK): unabhängige Rechenwege für die Bausteine von DAgger.

* Der Datensatz wird einmal von `dagger.dagger` (mit Bewertung) und einmal von `dagger.datensatz` (ohne) aufgebaut: dieselben Zahlen.
* Jedes Paar trägt die Aktion des Experten; die Tabelle auf dem Datensatz widerspricht dem Experten nirgends.
* Die Besuche des Lerners (`lerner_lauf`) gegen die exakten Zustandsverteilungen (`bewertung.vor_dem_ziel`): Mittel über viele Läufe, Toleranz aus dem Standardfehler.
* Der Lauf des Lerners ist ein gültiger Weg (jeder Schritt hat Übergangswahrscheinlichkeit > 0)."""

import numpy as np
import pytest

import bewertung as B
import dag_constants as C
import dag_evaluation as ev
import dagger as D
from dag_rng import SplitMix64
from lerner import lerne

SEEDS = (100000, 100003, 100011, 100027)


@pytest.mark.parametrize("rutschen", (0, 10))
@pytest.mark.parametrize("art,tiefe", (("Tabelle", 0), ("1-NN", 0), ("Baum", 3), ("Baum", 5)))
def test_dagger_und_datensatz_zaehlen_gleich_und_jedes_paar_traegt_die_expertenaktion(rutschen, art, tiefe):
    for seed in SEEDS:
        inst = D.baue_labyrinth(10, 22, seed, rutschen)
        for je in (1, 3):
            rs = D.dagger(inst, seed, art, tiefe, 4, je)
            for r in rs:
                daten = D.datensatz(inst, seed, art, tiefe, r.k, je)
                assert len(daten) == r.n_etiketten and len({s for s, _a in daten}) == r.n_zustaende, (seed, je, r.k)
                assert all(a == int(inst.aktion[s]) for s, a in daten)


def test_datensaetze_sind_ineinander_enthalten_und_wachsen():
    inst = D.baue_labyrinth(10, 22, 100003, 10)
    sätze = [D.datensatz(inst, 100003, "Baum", 5, k) for k in range(6)]
    for kleiner, groesser in zip(sätze, sätze[1:]):
        assert groesser[: len(kleiner)] == kleiner and len(groesser) > len(kleiner)


def test_die_tabelle_auf_dem_datensatz_widerspricht_dem_experten_nirgends():
    for seed in SEEDS:
        inst = D.baue_labyrinth(10, 22, seed, 10)
        daten = D.datensatz(inst, seed, "Tabelle", 0, 5)
        politik = lerne(inst.lab, daten, "Tabelle", 0)
        for s in {s for s, _a in daten}:
            assert int(politik[s].argmax()) == int(inst.aktion[s])


def test_runde_0_von_dagger_ist_verhaltensklonen_mit_einem_lauf():
    for seed in SEEDS:
        inst = D.baue_labyrinth(10, 22, seed, 10)
        r0 = D.dagger(inst, seed, "Baum", 5, 2, 2)[0]
        assert r0.bew == r0.bc_bew and r0.bc_laeufe == 1 and r0.neue == tuple(sorted({s for s, _a in D.experten_laeufe(inst, seed, 1)[0]}))


def test_der_lauf_des_lerners_ist_ein_gueltiger_weg_ohne_das_ziel():
    inst = D.baue_labyrinth(10, 22, 100003, 20)
    politik = lerne(inst.lab, D.experten_laeufe(inst, 100003, 1)[0], "Baum", 3)
    for lauf in range(20):
        spur = D.lerner_lauf(inst, politik, SplitMix64(lauf))
        assert spur[0] == inst.lab.start and len(spur) <= inst.T and inst.lab.ziel not in spur
        for s, t in zip(spur, spur[1:]):
            assert any(inst.lab.P[s, a, t] > 0 and politik[s, a] > 0 for a in range(4)), (s, t)


def test_besuche_des_lerners_gegen_die_exakte_verteilung():
    """Mittlere Besuche je Zustand über 4000 Läufe gegen `vor_dem_ziel` (Summe der Zustandsverteilungen vor dem Ziel); Toleranz 5 Standardfehler plus 0,01."""
    inst = D.baue_labyrinth(6, 22, 100003, 20)
    politik = lerne(inst.lab, D.experten_laeufe(inst, 100003, 1)[0], "Baum", 3)
    exakt = B.vor_dem_ziel(inst.lab, politik, inst.T)
    n, S = 4000, inst.lab.n_zustaende
    zaehler = np.zeros((n, S))
    rng = SplitMix64(12345)
    for i in range(n):
        for s in D.lerner_lauf(inst, politik, rng):
            zaehler[i, s] += 1
    mittel, se = zaehler.mean(axis=0), zaehler.std(axis=0) / np.sqrt(n)
    assert np.all(np.abs(mittel - exakt) <= 5 * se + 0.01), np.abs(mittel - exakt).max()


def test_beschriftung_ist_die_aktion_des_experten_auch_im_gang():
    inst = D.baue_gang_instanz()
    for seed in SEEDS:
        for s, a in D.datensatz(inst, seed, "Tabelle", 0, 3):
            assert a == int(inst.aktion[s])


def test_der_experte_und_die_exakte_rueckgabe_stimmen_mit_der_aufzaehlung_im_kleinen_fall():
    """Die Rückgabe aus fortgeschriebenen Verteilungen gegen die Handrechnung des kleinen Falls (Experte 4, hängender Lerner -32)."""
    inst = D.baue_labyrinth(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 0)
    assert B.rueckgabe(inst.lab, inst.experte, inst.T) == pytest.approx(4.0)
    hängt = np.full((inst.lab.n_zustaende, 4), 0.0)
    hängt[:, 0] = 1.0                 # immer Norden: der Roboter läuft von Feld 6 über 5 nach 3 und steht an der Wand
    assert B.rueckgabe(inst.lab, hängt, inst.T) == pytest.approx(-32.0)
