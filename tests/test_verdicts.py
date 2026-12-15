"""Verdikte sind reine Funktionen (Art, Text): jede Verzweigung mit einer Eingabe, deren Ausgang man von Hand kennt."""

import bewertung as B
import dag_evaluation as ev
import dagger as D
import numpy as np


def _runde(k, d, b, bc_laeufe=None):
    def bew(regret):
        return B.Bewertung(0.0, -regret, regret, 1.0, 0.0)
    return D.Runde(k, np.zeros((1, 4)), bew(d), bew(b), bc_laeufe if bc_laeufe else 1 + k, 10, 5, (), ())


def test_verdikt_runde_alle_zweige():
    assert ev.verdict_runde("Baum, Tiefe 5", _runde(0, 16.0, 16.0), 0, 1)[0] == "info"
    assert "derselbe" in ev.verdict_runde("Baum, Tiefe 5", _runde(0, 16.0, 16.0), 0, 1)[1]
    kind, text = ev.verdict_runde("Tabelle", _runde(2, 0.0, 0.0), 0, 1)
    assert kind == "success" and "nichts zu heilen" in text
    kind, text = ev.verdict_runde("Baum, Tiefe 5", _runde(2, 0.0, 16.2), 0, 1)
    assert kind == "success" and "fehlerfrei" in text and "16,20" in text and "3 Läufen" in text
    kind, text = ev.verdict_runde("Baum, Tiefe 5", _runde(1, 5.0, 8.0), 10, 1)
    assert kind == "success" and "vorn" in text and "2 Läufen" in text
    kind, text = ev.verdict_runde("Baum, Tiefe 3", _runde(1, 8.0, 8.0), 0, 1)
    assert kind == "info" and "Ohne Rutschen" in text
    kind, text = ev.verdict_runde("Baum, Tiefe 3", _runde(1, 8.0, 8.0), 10, 1)
    assert kind == "info" and "gleichauf" in text
    kind, text = ev.verdict_runde("Tabelle", _runde(1, 9.0, 6.0), 10, 1)
    assert kind == "warning" and "hinter" in text


def _zeilen(d_aus, b_aus, n=40):
    return [{"k": k, "n": n, "bc_laeufe": 1 + k, "dagger": 3.0, "bc": 5.0, "dagger_ausfall": d_aus, "bc_ausfall": b_aus} for k in range(3)]


def test_verdikt_streuung_alle_zweige():
    assert ev.verdict_streuung("Tabelle", 0, _zeilen(0, 0), 0)[0] == "info" and "derselbe" in ev.verdict_streuung("Tabelle", 0, _zeilen(0, 0), 0)[1]
    kind, text = ev.verdict_streuung("Tabelle", 0, _zeilen(0, 0), 2)
    assert kind == "info" and "nichts zu heilen" in text
    kind, text = ev.verdict_streuung("Baum, Tiefe 5", 0, _zeilen(2, 13), 2)
    assert kind == "success" and "seltener" in text and "2 gegen 13 von 40" in text and "3,00" in text and "5,00" in text
    kind, text = ev.verdict_streuung("Tabelle", 10, _zeilen(7, 1), 2)
    assert kind == "warning" and "öfter" in text
    kind, text = ev.verdict_streuung("Tabelle", 10, _zeilen(4, 4), 1)
    assert kind == "info" and "Gleich viele" in text and "nach 1 Runde " in text
