"""Kennzahlen, Verdikt-Logik und Messreihen der Demo „DAgger“. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import dag_constants as C
import dagger as D


@dataclass(frozen=True)
class Settings:
    groesse: int = C.DEFAULT_GROESSE
    regal: int = C.DEFAULT_REGAL            # Prozent
    seed: int = C.DEFAULT_SEED
    rutschen: int = C.DEFAULT_RUTSCHEN      # Prozent
    je_runde: int = C.DEFAULT_JE_RUNDE
    lerner: int = C.DEFAULT_LERNER
    runde: int = C.DEFAULT_RUNDE

    @property
    def art(self) -> str:
        return "Tabelle" if self.lerner == 0 else "1-NN" if self.lerner == 1 else "Baum"

    @property
    def tiefe(self) -> int:
        return self.lerner - 1 if self.lerner >= 2 else 0

    @property
    def lerner_name(self) -> str:
        return C.LERNER_NAMEN[self.lerner]


@dataclass(frozen=True)
class Analyse:
    inst: D.Instanz
    runden: list                 # alle Runden 0 bis RUNDE_MAX
    gezeigt: D.Runde             # die Runde, die die Karte zeigt

    @property
    def pfad(self) -> list:
        return experten_pfad(self.inst)


def experten_pfad(inst: D.Instanz) -> list:
    """Zustände des Experten, wenn er nie rutscht (jeweils der wahrscheinlichste Nachfolger), bis zum Ziel oder höchstens T Schritte."""
    s, pfad = inst.lab.start, []
    for _ in range(inst.T):
        pfad.append(s)
        if s == inst.lab.ziel:
            break
        s = int(np.argmax(inst.lab.P[s, int(inst.aktion[s])]))
    return pfad


def analysiere(settings: Settings) -> Analyse:
    inst = D.baue_labyrinth(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    runden = D.dagger(inst, settings.seed, settings.art, settings.tiefe, C.RUNDE_MAX, settings.je_runde)
    return Analyse(inst, runden, runden[min(settings.runde, C.RUNDE_MAX)])


# --- Messreihen über feste Labyrinthe ---------------------------------------------------------------------------------------------------------

def feste_instanzen(groesse: int, regal: int, rutschen: int, seeds=C.SWEEP_SEEDS) -> list:
    return [(seed, D.baue_labyrinth(groesse, regal, seed, rutschen)) for seed in seeds]


def gang_instanzen(seeds=C.SWEEP_SEEDS) -> list:
    """Derselbe Gang für alle Seeds; es ändern sich die Läufe des Experten und des Lerners."""
    gang = D.baue_gang_instanz()
    return [(seed, gang) for seed in seeds]


def verlauf(paare: list, art: str, tiefe: int, je_runde: int = 1, runden: int = C.RUNDE_MAX) -> list:
    """Je Runde k: Mittel des Regrets von DAgger und von Verhaltensklonen mit gleich vielen Läufen des Experten, Zahl der Ausfälle (Regret über der Schwelle) und Zahl der Labyrinthe."""
    alle = [D.dagger(inst, seed, art, tiefe, runden, je_runde) for seed, inst in paare]
    zeilen = []
    for k in range(runden + 1):
        d = [rs[k].bew for rs in alle]
        b = [rs[k].bc_bew for rs in alle]
        zeilen.append({"k": k, "n": len(alle), "bc_laeufe": 1 + je_runde * k,
                       "dagger": float(np.mean([x.regret for x in d])), "bc": float(np.mean([x.regret for x in b])),
                       "dagger_ausfall": sum(x.ausfall for x in d), "bc_ausfall": sum(x.ausfall for x in b),
                       "dagger_median": float(np.median([x.regret for x in d])), "bc_median": float(np.median([x.regret for x in b]))})
    return zeilen


# Die Fälle der Tabelle „Wann hilft DAgger, wann nicht?“: (Name, Welt, Rutschen in %, Lerner-Index)
FAELLE = (
    ("Pfadfehler heilbar: Baum Tiefe 5, ohne Rutschen", "labyrinth", 0, 6),
    ("Kapazität: Baum Tiefe 3, ohne Rutschen", "labyrinth", 0, 4),
    ("Nichts zu heilen: Tabelle, ohne Rutschen", "labyrinth", 0, 0),
    ("Rauschen: Baum Tiefe 5, Rutschen 10 %", "labyrinth", 10, 6),
    ("Rauschen: Tabelle, Rutschen 10 %", "labyrinth", 10, 0),
    ("Billiger Fehler: Tabelle im Gang mit Stichgängen", "gang", 5, 0),
)


def faelle_verlauf(groesse: int = C.DEFAULT_GROESSE, regal: int = C.DEFAULT_REGAL, je_runde: int = 1, seeds=C.SWEEP_SEEDS) -> list:
    """Verlauf aller Fälle der Tabelle; jede Zeile {name, lerner, rutschen, verlauf}."""
    ausgabe = []
    for name, welt, rutschen, lerner in FAELLE:
        s = Settings(lerner=lerner)
        paare = gang_instanzen(seeds) if welt == "gang" else feste_instanzen(groesse, regal, rutschen, seeds)
        ausgabe.append({"name": name, "welt": welt, "rutschen": rutschen, "lerner": lerner, "verlauf": verlauf(paare, s.art, s.tiefe, je_runde)})
    return ausgabe


# --- Anzeige ----------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def reihe_text(zeilen: list, schluessel: str, runden=C.RUNDEN_ZEIGEN) -> str:
    """Regret-Mittel in den gezeigten Runden, z. B. „23,25 → 8,85 → 10,65 → 5,40 → 0,00“."""
    return " → ".join(zahl(zeilen[k][schluessel]) for k in runden if k < len(zeilen))


# --- Verdikte (reine Funktionen: (Art, Text)) -----------------------------------------------------------------------------------------------

def verdict_runde(lerner_name: str, runde: D.Runde, rutschen: int, je_runde: int) -> tuple:
    """Verdikt für ein Labyrinth: DAgger nach `runde.k` Runden gegen Verhaltensklonen mit gleich vielen Läufen des Experten."""
    d, b = runde.bew.regret, runde.bc_bew.regret
    kopf = (f"{lerner_name}, Runde {runde.k}: Regret von DAgger {zahl(d)}, von Verhaltensklonen mit {runde.bc_laeufe} "
            f"{'Lauf' if runde.bc_laeufe == 1 else 'Läufen'} des Experten {zahl(b)}. ")
    if runde.k == 0:
        return "info", kopf + "In Runde 0 ist der Datensatz derselbe (ein Lauf des Experten); beide Verfahren sind gleich."
    if d < 1e-9 and b < 1e-9:
        return "success", kopf + "Beide Verfahren sind fehlerfrei: Auf dem Weg des Experten gibt es nichts zu heilen."
    if d < 1e-9:
        return "success", kopf + "DAgger ist fehlerfrei: Der Experte hat die Felder beschriftet, auf denen der Lerner vom Weg abkam."
    if d < b - 1e-9:
        return "success", kopf + "DAgger liegt vorn: Hier tragen die vom Lerner besuchten Felder Beschriftungen, die die weiteren Läufe des Experten vermutlich nicht liefern."
    if abs(d - b) <= 1e-9:
        grund = ("Ohne Rutschen zeigt jeder Lauf des Experten denselben Weg, der Datensatz von Verhaltensklonen ändert sich nicht, und auch DAgger ändert hier nichts."
                 if rutschen == 0 else "Beide Verfahren liegen gleichauf.")
        return "info", kopf + grund
    return "warning", kopf + ("DAgger liegt hinter Verhaltensklonen: In diesem Labyrinth haben die zusätzlichen Läufe des Experten mehr geholfen als die Beschriftungen der Läufe des Lerners. "
                              "Mit Rutschen ist Rauschen eine mögliche Erklärung; ohne Rutschen kann auch eine neue Aufteilung des Baums den Regret erhöhen.")


def verdict_streuung(lerner_name: str, rutschen: int, zeilen: list, k: int) -> tuple:
    """Verdikt für die Streuung über feste Labyrinthe nach `k` Runden (Zeilen aus `verlauf`)."""
    z = zeilen[k]
    n = z["n"]
    text = (f"{lerner_name}, nach {k} {'Runde' if k == 1 else 'Runden'} in {n} Labyrinthen: Regret im Mittel {zahl(z['dagger'])} (DAgger) gegen {zahl(z['bc'])} "
            f"(Verhaltensklonen mit {z['bc_laeufe']} {'Lauf' if z['bc_laeufe'] == 1 else 'Läufen'} des Experten); Ausfälle {z['dagger_ausfall']} gegen {z['bc_ausfall']} von {n}. ")
    if k == 0:
        return "info", text + "In Runde 0 ist der Datensatz derselbe."
    if z["dagger_ausfall"] == 0 and z["bc_ausfall"] == 0:
        return "info", text + "Kein Ausfall bei beiden: Hier gibt es nichts zu heilen."
    if z["dagger_ausfall"] < z["bc_ausfall"]:
        return "success", text + "DAgger fällt seltener aus."
    if z["dagger_ausfall"] > z["bc_ausfall"]:
        return "warning", text + "DAgger fällt öfter aus als Verhaltensklonen mit gleich vielen Läufen des Experten."
    return "info", text + "Gleich viele Ausfälle."


def weg_fehlerfrei_gelernt(inst: D.Instanz, art: str, tiefe: int) -> bool:
    """Lernt der Lerner aus allen Zuständen des Experten-Wegs (ohne Rutschen), jeden einmal beschriftet, alle diese Zustände fehlerfrei? Bei Tabelle und 1-NN ist das immer so,
    bei einem flachen Baum hängt es von der Zahl der Blätter und von der gierigen Aufteilung ab. Ein Hinweis auf zu wenig Kapazität, kein Beweis: In DAgger sind die Zustände
    ungleich gewichtet, und auch ein „nein“ kann heilen (Seed 36, Baum Tiefe 5)."""
    from lerner import lerne
    pfad = [s for s in experten_pfad(inst) if s != inst.lab.ziel]
    politik = lerne(inst.lab, [(s, int(inst.aktion[s])) for s in pfad], art, tiefe)
    return all(int(politik[s].argmax()) == int(inst.aktion[s]) for s in pfad)


def weg_gelernt_zaehlung(paare: list, art: str, tiefe: int) -> int:
    return sum(weg_fehlerfrei_gelernt(inst, art, tiefe) for _seed, inst in paare)
