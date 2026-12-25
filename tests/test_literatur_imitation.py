"""Schicht Literatur (ORACLE-PLAYBOOK §5): Ross, Gordon und Bagnell (2011), Theorem 2.2 (Abschnitt 2.2) in jeder Runde von DAgger.

Theorem 2.2: J(π) <= J(π*) + u T ε, mit ε = mittlerem Fehler je Zeitschritt unter der **eigenen** Verteilung des Lerners und u = größtem Verlust an Rest-Ertrag durch eine einzige Abweichung.
Die Theoremnummern sind die der Druckfassung (AISTATS 2011, PMLR 15). Theorem 3.2 (verlangt einen No-Regret-Lerner) wird **nicht** getestet: für die Lerner dieser Demo ist diese Eigenschaft nicht gezeigt.
Die Prüfung zeigt, dass die Schranke an diesen Instanzen in jeder Runde hält, nicht, dass der Satz bewiesen ist; Fälle mit Regret 0 und ε = 0 sind Gleichheiten 0 <= 0 und werden mitgezählt."""

import bewertung as B
import dag_constants as C
import dag_evaluation as ev
import dagger as D

TABELLE, NN, BAUM3, BAUM5 = 0, 1, 4, 6


def _pruefe(inst, seed, lerner, je_runde, runden=10):
    s = ev.Settings(lerner=lerner)
    u = B.u_experte(inst.lab, inst.experte, inst.T)
    ergebnis = []
    for r in D.dagger(inst, seed, s.art, s.tiefe, runden, je_runde):
        eps = B.fehler_je_schritt(inst.lab, r.politik, inst.aktion, inst.T)
        assert r.bew.regret <= u * inst.T * eps + 1e-9, (seed, lerner, r.k, r.bew.regret, u * inst.T * eps)
        ergebnis.append((r.bew.regret, eps))
    return ergebnis


def test_theorem_2_2_im_labyrinth_in_jeder_runde_von_dagger():
    gezaehlt, mit_regret = 0, 0
    for rutschen in (0, 10):
        for seed, inst in ev.feste_instanzen(10, 22, rutschen)[:20]:
            for lerner in (TABELLE, NN, BAUM3, BAUM5):
                for regret, _eps in _pruefe(inst, seed, lerner, 1):
                    gezaehlt += 1
                    mit_regret += regret > 1e-9
    assert gezaehlt == 2 * 20 * 4 * 11 == 1760
    assert mit_regret == 1014        # die übrigen 746 sind Gleichheiten 0 <= 0 (Regret und ε exakt 0)


def test_theorem_2_2_mit_mehreren_laeufen_je_runde():
    for seed, inst in ev.feste_instanzen(10, 22, 10)[:10]:
        for lerner in (TABELLE, BAUM5):
            _pruefe(inst, seed, lerner, 3, runden=4)


def test_theorem_2_2_im_gang_fuer_gelernte_lerner_in_jeder_runde():
    gezaehlt, mit_regret = 0, 0
    for seed, inst in ev.gang_instanzen()[:20]:
        for lerner in (TABELLE, NN, BAUM5):
            for regret, _eps in _pruefe(inst, seed, lerner, 1):
                gezaehlt += 1
                mit_regret += regret > 1e-9
    assert (gezaehlt, mit_regret) == (660, 539)
