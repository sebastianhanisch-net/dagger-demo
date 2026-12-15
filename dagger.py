"""DAgger (Dataset Aggregation, Ross, Gordon und Bagnell 2011, Abschnitt 3) im Labyrinth und im Gang mit Stichgängen.

Ablauf (β = 1 nur im ersten Lauf, danach läuft der Lerner allein):
  Runde 0: Der Experte läuft **einmal**, die Paare (Zustand, Aktion) sind der Datensatz D₀; der Lerner lernt daraus die Regel π₀.
  Runde k+1: Der Lerner läuft mit π_k allein (`je_runde` Läufe). Der Experte beschriftet **jeden dabei besuchten Zustand** mit seiner Aktion. Die Paare kommen zum Datensatz
  (Aggregation), und der Lerner wird auf dem ganzen Datensatz neu trainiert: π_{k+1}.

Vergleichslinie ist Verhaltensklonen mit **derselben Zahl Läufe des Experten** (1 + `je_runde` · k): Der Datensatz besteht nur aus Läufen des Experten. Im Stillstand zählt derselbe Zustand
mehrfach, die Zahl der Etiketten ist daher keine Zahl verschiedener Zustände."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import dag_constants as C
from dag_rng import SplitMix64
from experte import einhot, experten_politik
from gang import baue_gang
from labyrinth import Labyrinth, lauf, neues_labyrinth
from lerner import lerne


@dataclass(frozen=True)
class Instanz:
    """Welt mit ihrem Experten: Labyrinth oder Gang mit Stichgängen (Sackgasse)."""
    lab: Labyrinth
    T: int
    aktion: np.ndarray       # a*(s)
    experte: np.ndarray      # einhot-Politik des Experten


def baue_labyrinth(groesse: int, regal: int, seed: int, rutschen: int) -> Instanz:
    lab = neues_labyrinth(groesse, groesse, seed, regal / 100.0, rutschen / 100.0)
    aktion = experten_politik(lab)
    return Instanz(lab, B.horizont(groesse, groesse), aktion, einhot(aktion))


def baue_gang_instanz(laenge: int = C.GANG_LAENGE) -> Instanz:
    lab = baue_gang(laenge, C.GANG_P, False)
    aktion = experten_politik(lab)
    return Instanz(lab, C.GANG_T_JE_LAENGE * laenge, aktion, einhot(aktion))


def experten_laeufe(inst: Instanz, seed: int, n: int) -> list:
    """`n` Läufe des Experten, je als Liste von Paaren (Zustand, Aktion); Zufalls-Seed = Seed + Versatz (derselbe Strom wie in den Stücken 1 und 2)."""
    rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
    return [lauf(inst.lab, inst.experte, inst.T, rng) for _ in range(n)]


def _lauf(inst: Instanz, politik: np.ndarray, rng: SplitMix64) -> tuple:
    """(Zustände, Ziel erreicht): die Zustände, die der Lerner allein auf einem Lauf besucht (ohne das Ziel), in der Reihenfolge der Besuche, höchstens T Schritte."""
    lab, s, zustaende = inst.lab, inst.lab.start, []
    for _ in range(inst.T):
        if s == lab.ziel:
            break
        zustaende.append(s)
        a = rng.choice(politik[s])
        s = rng.choice(lab.P[s, a])
    return zustaende, s == lab.ziel


def lerner_lauf(inst: Instanz, politik: np.ndarray, rng: SplitMix64) -> list:
    """Zustände, die der Lerner allein auf einem Lauf besucht (ohne das Ziel), in der Reihenfolge der Besuche, höchstens T."""
    return _lauf(inst, politik, rng)[0]


@dataclass(frozen=True)
class Runde:
    k: int
    politik: np.ndarray           # π_k, gelernt auf dem Datensatz D_k
    bew: B.Bewertung              # DAgger nach k Runden
    bc_bew: B.Bewertung           # Verhaltensklonen mit derselben Zahl Läufe des Experten
    bc_laeufe: int                # Läufe des Experten bei Verhaltensklonen (DAgger hat nur den ersten)
    n_etiketten: int              # Paare in D_k
    n_zustaende: int              # verschiedene Zustände in D_k
    neue: tuple                   # Zustände, die mit dieser Runde erstmals im Datensatz stehen (Runde 0: alle Zustände des Experten-Laufs)
    spur: tuple                   # Lauf von π_k allein: der erste der Läufe, deren Zustände der Experte für D_{k+1} beschriftet (in der letzten Runde ein Beispiellauf mit eigenem Zufallsstrom)
    spur_ziel: bool = False       # erreicht dieser Lauf die Packstation innerhalb von T Schritten?


def dagger(inst: Instanz, seed: int, art: str, tiefe: int, runden: int, je_runde: int = 1) -> list:
    """Runden 0 bis `runden` einschließlich; Rückgabe: Liste von `Runde`."""
    bc_alle = experten_laeufe(inst, seed, 1 + je_runde * runden)
    daten = list(bc_alle[0])
    rng = SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    bekannt = {s for s, _a in daten}
    neue = tuple(sorted(bekannt))
    ausgabe = []
    for k in range(runden + 1):
        politik = lerne(inst.lab, daten, art, tiefe)
        bew = B.bewerte(inst.lab, politik, inst.aktion, inst.experte, inst.T)
        n_bc = 1 + je_runde * k
        bc_daten = [paar for lauf_ in bc_alle[:n_bc] for paar in lauf_]
        bc_bew = B.bewerte(inst.lab, lerne(inst.lab, bc_daten, art, tiefe), inst.aktion, inst.experte, inst.T)
        n_daten, n_zust, neue_k = len(daten), len({s for s, _a in daten}), neue
        if k < runden:
            laeufe = [_lauf(inst, politik, rng) for _ in range(je_runde)]
            spur, spur_ziel = laeufe[0]
            neu = set()
            for zustaende, _ziel in laeufe:
                for s in zustaende:
                    daten.append((s, int(inst.aktion[s])))
                    if s not in bekannt:
                        neu.add(s)
            bekannt |= neu
            neue = tuple(sorted(neu))
        else:
            spur, spur_ziel = _lauf(inst, politik, SplitMix64(seed + C.LAUF_SEED_VERSATZ + 7_000_000))
        ausgabe.append(Runde(k, politik, bew, bc_bew, n_bc, n_daten, n_zust, neue_k, tuple(spur), spur_ziel))
    return ausgabe


def datensatz(inst: Instanz, seed: int, art: str, tiefe: int, runden: int, je_runde: int = 1) -> list:
    """Der Datensatz D_runden von DAgger als Liste von Paaren (für Tests der Invarianten); dieselbe Rechnung wie `dagger`, ohne Bewertung."""
    daten = list(experten_laeufe(inst, seed, 1)[0])
    rng = SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    for _ in range(runden):
        politik = lerne(inst.lab, daten, art, tiefe)
        for _ in range(je_runde):
            daten += [(s, int(inst.aktion[s])) for s in lerner_lauf(inst, politik, rng)]
    return daten
