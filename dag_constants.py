"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

GROESSE_MIN, GROESSE_MAX, DEFAULT_GROESSE = 4, 12, 10        # Kantenlänge des quadratischen Rasters
REGAL_MIN, REGAL_MAX, DEFAULT_REGAL = 10, 35, 22              # Wahrscheinlichkeit je Feld, ein Regal zu sein, in Prozent
SEED_MAX, DEFAULT_SEED = 999999, 36                        # Seed 36: Baum Tiefe 5 fällt aus, DAgger heilt; Baum Tiefe 3 bleibt hängen (gesucht, tests/test_claims.py)
RUTSCHEN_MIN, RUTSCHEN_MAX, DEFAULT_RUTSCHEN = 0, 20, 0      # Rutschwahrscheinlichkeit p in Prozent
JE_RUNDE_MIN, JE_RUNDE_MAX, DEFAULT_JE_RUNDE = 1, 5, 1       # Läufe des Lerners je Runde (jeder wird vom Experten beschriftet)
RUNDE_MIN, RUNDE_MAX, DEFAULT_RUNDE = 0, 10, 2               # Runde, die die Karte zeigt (die Verläufe rechnen immer alle Runden)

# Lerner als Index (damit der Permalink eine Zahl ist): 0 Tabelle, 1 1-NN, 2 bis 9 Baum der Tiefe 1 bis 8
LERNER_MIN, LERNER_MAX, DEFAULT_LERNER = 0, 9, 6
LERNER_NAMEN = ("Tabelle", "1-NN") + tuple(f"Baum, Tiefe {d}" for d in range(1, 9))

SWEEP_SEEDS = tuple(range(100000, 100040))                    # feste Labyrinthe aller Messreihen: nie ein einzelner Seed als Befund
DEMO_SEED_VERSATZ = 1_000_000                                 # die Läufe des Experten ziehen aus Zufalls-Seed + Versatz
LAUF_SEED_VERSATZ = 2_000_000                                 # die Läufe des Lerners ziehen aus Zufalls-Seed + doppeltem Versatz
RUNDEN_ZEIGEN = (0, 1, 2, 5, 10)                              # Runden der Tabellen

GANG_LAENGE = 20                                              # Gang mit Stichgängen (Sackgasse), T = 6 · Länge
GANG_T_JE_LAENGE = 6
GANG_P = 0.05                                                 # Rutschen im Gang

COLOR_RICHTIG = "#2F6B65"
COLOR_FALSCH = "#C0392B"
COLOR_UNBEKANNT = "#8a8a8a"
COLOR_EXPERTE = "#1f3a5f"
COLOR_SPUR = "#E67E22"
COLOR_DAGGER = "#2F6B65"
COLOR_BC = "#4c78a8"
COLOR_LINE = "#4c78a8"
COLOR_REGAL = "#8d6e63"
COLOR_FREI = "#f4f1ea"
COLOR_UNERREICHBAR = "#cfcfcf"
COLOR_BESCHRIFTET = "#d6e6f5"                                 # Zustand steht im Datensatz
COLOR_NEU = "#f7c873"                                         # Zustand ist in dieser Runde neu im Datensatz

# Kleiner Fall (Beispiel H): 4 x 4, 7 erreichbare Zustände, Baum der Tiefe 2; der Seed ist beim Bau gesucht (tests/test_algorithm.py)
KLEIN_GROESSE, KLEIN_REGAL, KLEIN_SEED, KLEIN_LERNER = 4, 25, 422, 3

PRESETS = {
    "Standardfall: Baum Tiefe 5": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "je_runde": 1, "lerner": 6, "runde": 2,
    },
    "Kapazität: Baum Tiefe 3": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "je_runde": 1, "lerner": 4, "runde": 5,
    },
    "Rauschen: mit Rutschen (10 %)": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "je_runde": 1, "lerner": 6, "runde": 5,
    },
    "Kleiner Fall (7 Felder)": {
        "groesse": KLEIN_GROESSE, "regal": KLEIN_REGAL, "seed": KLEIN_SEED, "rutschen": 0, "je_runde": 1, "lerner": KLEIN_LERNER, "runde": 2,
    },
}
PRESET_HELP = {
    "Standardfall: Baum Tiefe 5": "Ein Baum der Tiefe 5 lernt aus einem Lauf des Experten, ohne Rutschen, und bleibt hängen. In der ersten Runde beschriftet der Experte die Felder, die der Lerner besucht.",
    "Kapazität: Baum Tiefe 3": "Derselbe Fall mit einem Baum der Tiefe 3: Er lernt den Weg des Experten auch aus allen Wegfeldern nicht fehlerfrei, und DAgger heilt hier nicht (in diesem Labyrinth; das Experiment zeigt den Mittelwert über 40).",
    "Rauschen: mit Rutschen (10 %)": "Mit Rutschen kommt auch der Experte allein auf Felder abseits des Wegs. Ein einzelnes Labyrinth schwankt stark; entscheidend ist das Experiment über 40 Labyrinthe weiter unten.",
    "Kleiner Fall (7 Felder)": "Ein 4 × 4-Labyrinth mit 7 erreichbaren Feldern und einem Baum der Tiefe 2: Jede Runde lässt sich von Hand nachvollziehen.",
}
