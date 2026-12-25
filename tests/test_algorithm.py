"""Kern gegen Handrechnung (DEMO-PLAYBOOK §1b): der kleine Fall (Beispiel H) der App, Runde für Runde von Hand nachgerechnet.

Labyrinth 4 x 4, 25 % Regale, Zufalls-Seed 422, ohne Rutschen, T = 32, Baum der Tiefe 2. Regale (1) und freie Felder (0), Zeile 0 oben:
    1 0 0 0      erreichbare Felder (Zeile, Spalte) als Zustände 0 bis 6:
    0 0 1 1      0 = (0,1), 1 = (0,2), 2 = (0,3) Ziel, 3 = (1,0), 4 = (1,1), 5 = (2,0), 6 = (3,0) Start
    0 1 0 0      Experte: 6 N, 5 N, 3 O, 4 N, 0 O, 1 O (Norden 0, Osten 1): sechs Schritte, Rückgabe -5 + 9 = 4
    0 1 0 0
Runde 0: ein Lauf des Experten, D0 = [(6,N), (5,N), (3,O), (4,N), (0,O), (1,O)]. Erste Aufteilung des Baums (Gini, Merkmal Zeile vor Spalte, kleinere Schwelle zuerst):
Zeile <= 0 trennt {0, 1} (beide O) von {3, 4, 5, 6} (O, N, N, N): gewichtete Gini-Unreinheit 4/6 · (1 - (1/4)² - (3/4)²) = 4/6 · 6/16 = 1/4; Zeile <= 1 liefert ebenfalls 1/4, Zeile <= 2 liefert 2/5 (der Gleichstand
geht an die erste), Spalte <= 0 liefert 4/9, Spalte <= 1 liefert 2/5. Rechts davon trennt Zeile <= 1 die Zustände {3, 4} (O, N: Gleichstand, kleinerer Aktionsindex N) von {5, 6}: Feld 3 bekommt N statt O,
der Lerner steht an der Wand und bleibt 32 Schritte hängen: Rückgabe -32, Regret 4 - (-32) = 36."""

import numpy as np
import pytest

import bewertung as B
import dag_constants as C
import dag_evaluation as ev
import dagger as D
from labyrinth import AKTION_PFEILE

N, O = 0, 1


@pytest.fixture(scope="module")
def klein():
    return D.baue_labyrinth(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 0)


@pytest.fixture(scope="module")
def runden(klein):
    return D.dagger(klein, C.KLEIN_SEED, "Baum", 2, 3, 1)


def test_der_kleine_fall_hat_sieben_felder_und_den_handgerechneten_experten(klein):
    lab = klein.lab
    assert lab.wand.astype(int).tolist() == [[1, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 0], [0, 1, 0, 0]]
    assert lab.zellen == ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 0), (3, 0)) and (lab.start, lab.ziel, klein.T) == (6, 2, 32)
    assert klein.aktion.tolist()[:2] + klein.aktion.tolist()[3:] == [O, O, O, N, N, N] and klein.aktion.tolist() == [O, O, N, O, N, N, N]
    assert ev.experten_pfad(klein) == [6, 5, 3, 4, 0, 1, 2]
    assert B.rueckgabe(lab, klein.experte, klein.T) == pytest.approx(4.0)       # -1 · 5 + 9


def test_runde_0_der_lauf_des_experten_und_die_erste_aufteilung(klein, runden):
    lauf = D.experten_laeufe(klein, C.KLEIN_SEED, 1)[0]
    assert lauf == [(6, N), (5, N), (3, O), (4, N), (0, O), (1, O)]
    # Gini von Hand mit Brüchen: alle fünf Kandidaten (Zeile <= 0, 1, 2; Spalte <= 0, 1) auf den sechs Paaren
    zeile = {s: klein.lab.zellen[s][0] for s, _ in lauf}
    spalte = {s: klein.lab.zellen[s][1] for s, _ in lauf}
    aktion = dict(lauf)

    def gini(menge):
        if not menge:
            return 0.0
        return 1.0 - sum((sum(1 for s in menge if aktion[s] == a) / len(menge)) ** 2 for a in (N, O))

    def punkte(merkmal, schwelle):
        links = [s for s in aktion if merkmal[s] <= schwelle]
        rechts = [s for s in aktion if merkmal[s] > schwelle]
        return (len(links) * gini(links) + len(rechts) * gini(rechts)) / len(aktion)

    assert punkte(zeile, 0) == pytest.approx(0.25) and punkte(zeile, 1) == pytest.approx(0.25) and punkte(zeile, 2) == pytest.approx(2 / 5)
    assert punkte(spalte, 0) == pytest.approx(4 / 9) and punkte(spalte, 1) == pytest.approx(2 / 5)
    r0 = runden[0]
    assert r0.politik.argmax(axis=1).tolist() == [O, O, O, N, N, N, N]           # Feld 3 bekommt N statt O (Gleichstand O/N im Blatt {3, 4})
    assert r0.bew.rueckgabe_lerner == pytest.approx(-32.0) and r0.bew.regret == pytest.approx(36.0)
    assert r0.neue == (0, 1, 3, 4, 5, 6) and (r0.n_etiketten, r0.n_zustaende) == (6, 6)


def test_runde_1_der_lerner_haengt_auf_feld_3_der_experte_beschriftet_es_dreissig_mal(klein, runden):
    r0, r1 = runden[0], runden[1]
    assert r0.spur == (6, 5) + (3,) * 30 and len(r0.spur) == 32                  # π0: Feld 6 N, 5 N, dann an der Wand von Feld 3
    assert (r1.n_etiketten, r1.n_zustaende) == (6 + 32, 6) and r1.neue == ()    # alle Zustände kannte der Datensatz schon: nur die Zahl der Etiketten wächst
    assert r1.politik.argmax(axis=1).tolist() == [O, O, O, O, O, N, N]           # Feld 3 jetzt O, aber Feld 4 O statt N: der Lerner hängt an Feld 4
    assert r1.bew.regret == pytest.approx(36.0)


def test_runde_2_ist_der_lerner_fehlerfrei(klein, runden):
    r1, r2, r3 = runden[1], runden[2], runden[3]
    assert r1.spur == (6, 5, 3) + (4,) * 29 and len(r1.spur) == 32
    assert r2.n_etiketten == 38 + 32 and r2.politik.argmax(axis=1).tolist()[:2] + r2.politik.argmax(axis=1).tolist()[3:] == [O, O, O, N, N, N]
    assert r2.bew.regret == pytest.approx(0.0) and r2.bew.rueckgabe_lerner == pytest.approx(4.0)
    assert r2.spur == (6, 5, 3, 4, 0, 1) and r3.n_etiketten == 70 + 6 and r3.bew.regret == pytest.approx(0.0)
    assert [x.bew.regret for x in runden] == pytest.approx([36.0, 36.0, 0.0, 0.0])


def test_verhaltensklonen_mit_mehr_laeufen_aendert_hier_nichts(klein, runden):
    assert [x.bc_laeufe for x in runden] == [1, 2, 3, 4]
    assert [x.bc_bew.regret for x in runden] == pytest.approx([36.0] * 4)


def test_der_orange_lauf_ist_der_lauf_den_der_experte_als_naechstes_beschriftet(klein):
    """Der gezeigte Lauf einer Runde stammt aus demselben Zufallsstrom wie die Beschriftung der nächsten (hier mit Rutschen, wo die Läufe sich unterscheiden)."""
    inst = D.baue_labyrinth(10, 22, 100000, 10)
    rs = D.dagger(inst, 100000, "Baum", 5, 3, 1)
    for a, b in zip(rs, rs[1:]):
        neu_dabei = b.n_etiketten - a.n_etiketten
        assert neu_dabei == len(a.spur) and set(a.spur) <= {s for s, _a in D.datensatz(inst, 100000, "Baum", 5, b.k)}
    assert all(r.spur_ziel or len(r.spur) == inst.T for r in rs)           # kein Ziel erreicht heißt: alle T Schritte gelaufen


def test_der_gang_wird_gebaut_und_der_experte_ist_in_der_sackgasse_zurueckfindend():
    inst = D.baue_gang_instanz()
    assert inst.T == 6 * C.GANG_LAENGE and inst.lab.n_zustaende > C.GANG_LAENGE
    r = D.dagger(inst, 100000, "Tabelle", 0, 2, 1)
    assert len(r) == 3 and all(np.isfinite(x.bew.regret) for x in r)
