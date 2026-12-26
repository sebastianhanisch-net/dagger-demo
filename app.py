"""DAgger: Der Experte beschriftet, wo der Lerner hinkommt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Drittes Stück der Reihe „Imitation Learning“. Der Lerner läuft allein, der Experte beschriftet die Felder, die der Lerner dabei besucht, und der Lerner lernt auf allen Beschriftungen neu
(DAgger, Ross, Gordon und Bagnell 2011). Verglichen wird mit Verhaltensklonen mit gleich vielen Läufen des Experten; die Demo zeigt auch, wann DAgger nicht hilft.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bewertung as B
import dag_constants as C
import dag_evaluation as ev
from dag_layout import dunkles_design, kopf_css
from dag_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from dag_visualization import build_ausfaelle, build_karte, build_verlauf

st.set_page_config(page_title="DAgger – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=16)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_resource(show_spinner=False, max_entries=6)
def _instanzen(groesse, regal, rutschen):
    return ev.feste_instanzen(groesse, regal, rutschen)


@st.cache_data(show_spinner=False)
def _verlauf40(groesse, regal, rutschen, lerner, je_runde):
    s = ev.Settings(lerner=lerner)
    return ev.verlauf(_instanzen(groesse, regal, rutschen), s.art, s.tiefe, je_runde)


@st.cache_data(show_spinner=False)
def _faelle():
    return ev.faelle_verlauf()


@st.cache_data(show_spinner=False)
def _weg_gelernt(groesse, regal, rutschen, lerner):
    s = ev.Settings(lerner=lerner)
    return ev.weg_gelernt_zaehlung(_instanzen(groesse, regal, rutschen), s.art, s.tiefe)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in dag_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔁 DAgger: Der Experte beschriftet, wo der Lerner hinkommt")
st.markdown(
    """
Wer eine Regel aus den Vorführungen eines Experten lernt (**Verhaltensklonen**), sieht nur die Felder, auf denen der Experte war; macht der Lerner einen Fehler, steht er auf Feldern ohne Beschriftung.
**DAgger** (Dataset Aggregation) dreht das um: Der **Lerner läuft allein**, der **Experte beschriftet jedes Feld, das der Lerner dabei besucht**, die neuen Paare kommen zum Datensatz,
und der Lerner lernt auf **allem** neu. Die Kernfrage: **Wann heilt das den Fehler, und wann hilft es nicht?** Verglichen wird mit Verhaltensklonen, das **gleich viele Läufe des Experten** sieht.
Dies ist das dritte Stück einer Reihe zum **Lernen aus Demonstrationen** (Imitation Learning); es baut auf „Verhaltensklonen“ und „Verteilungsverschiebung“ auf.

Weiter unten: das **🔬 Experiment** über 40 feste Labyrinthe, die Tabelle **🧭 Wann hilft DAgger, wann nicht?**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/dagger-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter soll in einem Labyrinth aus Regalen zur **Packstation** finden. Der **Experte** kennt den kürzesten Weg und fährt ihn einmal vor; der Roboter lernt daraus eine Regel. Danach fährt der Roboter **allein**. Der Experte sagt für jedes Feld, auf dem der Roboter dabei stand, in welche Richtung es richtig weitergegangen wäre. Diese Paare aus Feld und Richtung kommen zum bisherigen Datensatz dazu, und der Roboter lernt auf **allem** neu. Das ist **DAgger**.

Zum Vergleich lernt das bloße Abschreiben (Verhaltensklonen) aus gleich vielen Läufen des Experten. Die Demo zählt, in wie vielen Labyrinthen die Regel scheitert, und fragt, wann die Beschriftung hilft und wann nicht.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/dagger-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert DAgger", expanded=True):
    st.markdown(
        """
1. **Runde 0:** Der Experte läuft **einmal**, seine Paare (Feld, Richtung) sind der Datensatz; der Lerner lernt daraus eine Regel, wie beim Verhaltensklonen.
2. **Jede weitere Runde:** Der **Lerner läuft allein** mit seiner aktuellen Regel. Der Experte beschriftet **alle Felder, die er dabei besucht**, die Paare **kommen zum Datensatz dazu** (Aggregation),
   und der Lerner wird auf dem **ganzen** Datensatz neu trainiert. Nur im ersten Lauf führt der Experte, danach der Lerner.
3. **Der Vergleich:** Verhaltensklonen bekommt dieselbe Zahl **Läufe des Experten** (1 + Läufe je Runde · Runde). Gemessen wird der **Regret**, was die Regel gegenüber dem Experten verschenkt.

*Abgrenzung:* DAgger fragt nach den Feldern, die der Lerner **tatsächlich besucht**, nicht nach den informativsten (das wäre aktives Lernen). Der Lerner sieht keine Belohnung (kein Reinforcement Learning).
Die Garantie aus Ross et al. (2011, Theorem 3.2) braucht einen No-Regret-Lerner, also einen, dessen mittlerer Rückstand auf die beste feste Regel im Rückblick über die Runden gegen null geht, und eine stark konvexe Verlustfunktion.
Für die Lerner dieser Demo ist das nicht gezeigt; die Garantie wird hier nicht behauptet.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Labyrinth")
    groesse = st.slider("Kantenlänge des Rasters", *bounds("groesse_slider"), key="groesse_slider", help="Das Labyrinth ist quadratisch; der Start liegt unten links, die Packstation oben rechts.")
    regal = st.slider("Regale in % der Felder", *bounds("regal_slider"), key="regal_slider", help="Wahrscheinlichkeit, mit der ein Feld ein Regal ist (der tatsächliche Anteil schwankt je Labyrinth). Ein Labyrinth wird so lange neu gezogen, bis die Packstation erreichbar ist.")
    rutschen = st.slider("Rutschen in % der Schritte", *bounds("rutschen_slider"), key="rutschen_slider", help="Mit dieser Wahrscheinlichkeit läuft der Roboter statt in die gewählte Richtung in eine der beiden Querrichtungen (je die Hälfte).")
    seed = st.number_input("Zufalls-Seed des Labyrinths", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🎓 Lerner und Runden")
    lerner = st.selectbox("Lerner", options=list(range(C.LERNER_MIN, C.LERNER_MAX + 1)), format_func=lambda i: C.LERNER_NAMEN[i], key="lerner_select",
                          help="Tabelle: merkt sich die Richtung je Feld. 1-NN: Richtung des nächsten beschrifteten Felds. Baum: Entscheidungsbaum der gewählten Tiefe auf Zeile und Spalte.")
    je_runde = st.slider("Läufe des Lerners je Runde", *bounds("je_runde_slider"), key="je_runde_slider",
                         help="Wie oft der Lerner je Runde allein läuft; der Experte beschriftet jeden dieser Läufe. Verhaltensklonen bekommt in Runde k ebenso viele Läufe des Experten (1 + Läufe je Runde · k).")
    runde = st.slider("Gezeigte Runde", *bounds("runde_slider"), key="runde_slider", help="Welche Runde die Karte zeigt. Die Verläufe darunter rechnen immer alle Runden bis 10.")

sync_query_params({"groesse_slider": int(groesse), "regal_slider": int(regal), "seed_input": int(seed), "rutschen_slider": int(rutschen),
                   "je_runde_slider": int(je_runde), "lerner_select": int(lerner), "runde_slider": int(runde)})

settings = ev.Settings(int(groesse), int(regal), int(seed), int(rutschen), int(je_runde), int(lerner), int(runde))
a = _analyse(settings)
lab = a.inst.lab
S = lab.n_zustaende
r = a.gezeigt

# --- 1. Runde für Runde ----------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Runde {r.k}: {settings.lerner_name}")
beschriftet_vorher = set()
for x in a.runden[: r.k]:
    beschriftet_vorher |= set(x.neue)
politik = r.politik
unbekannt = np.all(np.isclose(politik, 0.25), axis=1)
unbekannt[lab.ziel] = False
gewaehlt = politik.argmax(axis=1)
richtig = gewaehlt == a.inst.aktion
farben = [C.COLOR_UNBEKANNT if unbekannt[s] else (C.COLOR_RICHTIG if richtig[s] else C.COLOR_FALSCH) for s in range(S)]
st.plotly_chart(build_karte(lab, beschriftet_vorher, set(r.neue), gewaehlt, farben, unbekannt, r.spur), width="stretch", key="karte")
auf_pfad = [s for s in a.pfad if s != lab.ziel]
falsch_auf_pfad = [s for s in auf_pfad if not richtig[s] or unbekannt[s]]
spur_ende = r.spur[-1] if r.spur else lab.start
if r.spur_ziel:
    spur_text = f"Der orange Lauf erreicht die Packstation nach {len(r.spur)} Schritten."
else:
    spur_text = f"Der orange Lauf erreicht die Packstation in {a.inst.T} Schritten **nicht** und besucht {len(set(r.spur))} verschiedene Felder."
if r.k < C.RUNDE_MAX:
    spur_text += (" Er ist " + ("der erste der Läufe" if settings.je_runde > 1 else "der Lauf") + " des Lerners, dessen Felder der Experte in der nächsten Runde beschriftet"
                  + (" (er beschriftet alle Läufe der Runde)." if settings.je_runde > 1 else "."))
else:
    spur_text += " Nach dieser Runde folgt keine weitere; der Lauf ist ein Beispiellauf."
neu_text = (f"In dieser Runde neu beschriftet: {len(r.neue)} Felder (orange)." if r.k > 0 else f"Der Experte hat {len(r.neue)} Felder gezeigt (orange).")
st.caption(
    f"{neu_text} Hellblau: schon beschriftet. Pfeile: Regel des Lerners (**grün** wie der Experte, **rot** anders, graues „?“ nie beschriftet). "
    f"Auf den {len(auf_pfad)} Feldern des Weges des Experten weicht der Lerner auf {len(falsch_auf_pfad)} ab. " + spur_text
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Regret von DAgger", ev.zahl(r.bew.regret), delta=f"Runde {r.k}", delta_color="off")
m2.metric(f"Regret Verhaltensklonen", ev.zahl(r.bc_bew.regret), delta=f"{r.bc_laeufe} {'Lauf' if r.bc_laeufe == 1 else 'Läufe'} des Experten", delta_color="off")
m3.metric("Etiketten im Datensatz", f"{r.n_etiketten}", delta=f"{r.n_zustaende} verschiedene Felder", delta_color="off")
m4.metric("Pfadtrefferquote", ev.prozent(r.bew.pfadtreffer), delta="auf dem Weg des Experten", delta_color="off")
st.caption(
    "Im Stillstand zählt dasselbe Feld mehrfach: Ein Lerner, der an einer Wand hängt, liefert bis zum Horizont jedes Mal dieselbe Beschriftung. "
    "Die Zahl der Etiketten ist deshalb nicht die Zahl der verschiedenen Felder."
)
kind, text = ev.verdict_runde(settings.lerner_name, r, settings.rutschen, settings.je_runde)
getattr(st, kind)(text)

# --- 2. Verlauf in diesem Labyrinth ----------------------------------------------------------------------------------------------------------

st.markdown("## 2️⃣ Verlauf in diesem Labyrinth")
zeilen1 = [{"k": x.k, "dagger": x.bew.regret, "bc": x.bc_bew.regret} for x in a.runden]
st.plotly_chart(build_verlauf(zeilen1, markiere=r.k), width="stretch", key="verlauf1")
tabelle = [{"Runde": x.k, "Läufe des Experten (Verhaltensklonen)": x.bc_laeufe, "Etiketten": x.n_etiketten, "verschiedene Felder": x.n_zustaende,
            "Regret DAgger": ev.zahl(x.bew.regret), "Regret Verhaltensklonen": ev.zahl(x.bc_bew.regret)} for x in a.runden]
st.dataframe(tabelle, hide_index=True, width="stretch", height=min(35 * (len(tabelle) + 1) + 3, 420))

st.markdown("---")

# --- Experiment -------------------------------------------------------------------------------------------------------------------------------

inst40 = _instanzen(settings.groesse, settings.regal, settings.rutschen)
st.subheader("🔬 Experiment: Wie oft heilt DAgger, wie oft nicht?")
st.caption(
    f"{len(inst40)} feste Labyrinthe (Zufalls-Seeds {C.SWEEP_SEEDS[0]} bis {C.SWEEP_SEEDS[-1]}) mit der Kantenlänge, dem Regalanteil und dem Rutschen aus der Seitenleiste; in jedem lernt "
    f"{settings.lerner_name} nach den Runden 0 bis {C.RUNDE_MAX}, mit {settings.je_runde} {'Lauf' if settings.je_runde == 1 else 'Läufen'} des Lerners je Runde. Ein **Ausfall** ist ein Regret über {B.AUSFALL_SCHWELLE:.0f} "
    "(eine Messkonvention dieser Demo, keine Größe aus der Literatur)."
)
zeilen40 = _verlauf40(settings.groesse, settings.regal, settings.rutschen, settings.lerner, settings.je_runde)
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Regret im Mittel über die Labyrinthe**")
    st.plotly_chart(build_verlauf(zeilen40, titel_y="Regret im Mittel", markiere=r.k), width="stretch", key="verlauf40")
with c2:
    st.markdown("**Ausfälle**")
    st.plotly_chart(build_ausfaelle(zeilen40), width="stretch", key="ausfaelle40")
kind, text = ev.verdict_streuung(settings.lerner_name, settings.rutschen, zeilen40, min(settings.runde, C.RUNDE_MAX))
getattr(st, kind)(text)
n_dar = _weg_gelernt(settings.groesse, settings.regal, settings.rutschen, settings.lerner)
st.caption(
    f"Lernt {settings.lerner_name} aus allen Feldern des Weges des Experten (ohne Rutschen), je einmal beschriftet, jedes dieser Felder fehlerfrei? In {n_dar} von {len(inst40)} Labyrinthen ja. "
    "Ein „nein“ ist ein Hinweis auf zu wenig Kapazität, kein Beweis: In DAgger tragen die Felder ungleich viele Etiketten, und auch dann kann der Fehler verschwinden."
)

st.markdown("---")

# --- Wann hilft DAgger, wann nicht ------------------------------------------------------------------------------------------------------------

st.subheader("🧭 Wann hilft DAgger, wann nicht?")
st.caption(
    f"Sechs Fälle, je {len(inst40)} feste Labyrinthe (der Gang: ein fester Gang, {len(inst40)} Zufalls-Seeds), **fest** 10 × 10 mit 22 % Regalen und einem Lauf des Lerners je Runde, "
    f"unabhängig von der Seitenleiste. Mittlerer Regret nach den Runden {', '.join(str(k) for k in C.RUNDEN_ZEIGEN)}."
)
with st.spinner("Rechne die sechs Fälle …"):
    faelle = _faelle()
tabelle = []
for f in faelle:
    v = f["verlauf"]
    tabelle.append({"Fall": f["name"], "DAgger (Regret)": ev.reihe_text(v, "dagger"), "Verhaltensklonen, gleiche Läufe (Regret)": ev.reihe_text(v, "bc"),
                    f"Ausfälle nach Runde {C.RUNDE_MAX}": f"{v[-1]['dagger_ausfall']} gegen {v[-1]['bc_ausfall']} von {v[-1]['n']}"})
st.dataframe(tabelle, hide_index=True, width="stretch")
st.markdown(
    """
Wo DAgger nicht vorn liegt, liegen drei Erklärungen nahe; die Tabelle zeigt, dass der Befund zu ihnen **passt**, sie belegt sie nicht einzeln:
**Rauschen** (mit Rutschen kommt auch der Experte allein auf Felder abseits des Weges, mehr Läufe des Experten helfen dann ähnlich), **Kapazität** (der Lerner lernt den Weg selbst aus allen Beschriftungen nicht fehlerfrei,
siehe oben die Zählung zum Weg des Experten) und **billiger Fehler** (ein Fehler, der wenig kostet, lässt wenig zu heilen).
"""
)

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **DAgger ist besser als Verhaltensklonen** | Nicht immer: mit 10 % Rutschen liegt DAgger bei der Tabelle (ein Lauf des Lerners je Runde, siehe die Fälle-Tabelle oben) hinter Verhaltensklonen, im Gang gleichauf. Der Vorteil zeigt sich dort, wo der Lerner Fehler **auf dem Weg des Experten** macht und die Demonstrationen sonst immer dieselben bleiben (ohne Rutschen). | – |
| **Der Lerner lernt aus den neuen Beschriftungen** | Ein flacher Baum lernt den Weg oft nicht fehlerfrei (Zählung im Experiment); mit Tiefe 3 heilt DAgger nur einen Teil der Ausfälle (Tabelle oben). | – |
| **Der Experte ist jederzeit befragbar** | DAgger braucht den Experten **während des Lernens**, nicht nur vorab: In der Demo kostet jede Beschriftung nichts, in der Praxis ist das oft der teure Teil. | – |
| **Jede Runde wird besser** | Nicht zwingend: Der Regret kann zwischen Runden steigen (Mittelwerte im Experiment; im kleinen Fall von Hand nachgerechnet, weil die Beschriftungen die Aufteilung des Baums verschieben). Bei den Mittelwerten ist die Ursache nicht einzeln belegt. | – |
| **Die Garantie aus der Literatur gilt** | Ross et al. (2011) beweisen die Schranke für No-Regret-Lerner (der mittlere Rückstand auf die beste feste Regel im Rückblick geht gegen null) bei stark konvexem Verlust. Für die Lerner dieser Demo ist das nicht gezeigt; die Garantie wird hier nicht getestet oder behauptet. | – |
| **Ein Labyrinthtyp, ein Experte** | 10 × 10 mit 22 % Regalen (voreingestellt), deterministischer Experte; Aussagen über andere Welten sind nicht gedeckt. | Nachfolger: Vielgestaltiger Experte |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/dagger-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind das Labyrinth als Modell (Übergänge $P(t \mid s, a)$, Belohnung $r(s, a)$) und ein Experte $\pi^*$, den man für beliebige Felder befragen kann. Gesucht ist eine Regel $\hat\pi$, die möglichst wenig Rückgabe gegenüber dem Experten verschenkt.

| Symbol | Bedeutung |
|---|---|
| $s$, $a$ | Feld (Zustand) und Richtung (Aktion) |
| $\pi^*$, $\hat\pi_k$ | Experte und die gelernte Regel nach Runde $k$ |
| $\mathcal D_k$ | Datensatz aus Paaren (Feld, Richtung des Experten) nach Runde $k$ |
| $\text{lerne}(\cdot)$ | der gewählte Lerner (Tabelle, 1-NN oder flacher Baum), der aus einem Datensatz eine Regel macht |
| $\beta$ | Anteil, mit dem der Experte statt des Lerners führt: $1$ nur im ersten Lauf, danach $0$ |
| $m$ | Läufe des Lerners je Runde |
| $J_T(\pi)$, Regret | Rückgabe in $T$ Schritten; $\text{Regret} = J_T(\pi^*) - J_T(\hat\pi)$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/dagger-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind das Labyrinth als Modell (Übergänge $P(t \mid s, a)$, Belohnung $r(s, a)$) und der Experte $\pi^*$, den man **für beliebige Felder befragen** kann.
Gesucht ist eine Regel $\hat\pi$, die möglichst wenig Rückgabe verschenkt: $\text{Regret} = J_T(\pi^*) - J_T(\hat\pi)$ (Rückgabe, Regret und Zustandsverteilungen wie in „Verhaltensklonen“).

**DAgger (Ross, Gordon, Bagnell 2011, Abschnitt 3).** Mit $\mathcal D_0$ = Paare $(s, \pi^*(s))$ eines Laufs des Experten und $\hat\pi_0 = \text{lerne}(\mathcal D_0)$:

$$\mathcal D_{k+1} = \mathcal D_k \;\cup\; \{(s, \pi^*(s)) : s \text{ besucht von } \hat\pi_k \text{ auf seinen Läufen}\}, \qquad \hat\pi_{k+1} = \text{lerne}(\mathcal D_{k+1}).$$

$\beta$ ist 1 nur im ersten Lauf (dort führt der Experte), danach 0 (der Lerner führt). Anders als Algorithmus 3.1 der Arbeit, der am Ende die auf Prüfdaten beste Regel zurückgibt, wertet die Demo die Regel jeder Runde aus. **Verhaltensklonen** mit gleich vielen Läufen des Experten lernt aus $1 + m \cdot k$ Läufen des Experten
($m$ = Läufe des Lerners je Runde). Die Vergleichsgröße ist der Regret nach Runde $k$.

**Invarianten (getestet).** Jedes Paar $(s, a)$ im Datensatz hat $a = \pi^*(s)$; der Datensatz wächst mit jeder Runde; ohne Rutschen ist jeder Lauf des Experten derselbe Weg, mehr Läufe ändern den Datensatz von Verhaltensklonen nicht.

**Literatur.** Theorem 2.2 (Abschnitt 2.2): Regret $\le u\,T\,\epsilon$ mit $\epsilon$ unter der eigenen Verteilung des Lerners und $u$ dem größten Verlust an Rest-Ertrag durch eine einzige Abweichung vom Experten; gilt in jeder Runde.
Theorem 3.2 verlangt einen No-Regret-Lerner und wird hier nicht getestet. Die Theoremnummern sind die der Druckfassung (AISTATS 2011, PMLR 15).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
