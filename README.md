# DAgger: Der Experte beschriftet, wo der Lerner hinkommt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-dagger-demo.streamlit.app/)**

Drittes Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Vorgänger sind „Verhaltensklonen: Nachahmen aus Beispielen“ (Regret und Pfadtrefferquote einer aus Demonstrationen gelernten Regel) und „Verteilungsverschiebung: Wo der Lerner hinkommt“ (wo der Lerner sich aufhält und was das kostet).
Das Vehikel ist dasselbe **Lagerroboter-Labyrinth** mit demselben Experten (Value Iteration) und denselben drei Lernern (Tabelle, 1-NN, flacher Baum). **DAgger** (Dataset Aggregation) lässt den **Lerner allein laufen** und den
**Experten jedes dabei besuchte Feld beschriften**; die neuen Paare kommen zum Datensatz, und der Lerner wird auf allem neu trainiert. Die Demo vergleicht das Runde für Runde mit Verhaltensklonen, das **gleich viele Läufe des Experten** sieht,
und zeigt, **wann DAgger heilt und wann nicht**.

## Warum dieses Problem

Verhaltensklonen lernt nur aus den Feldern, auf denen der Experte war. Macht der Lerner einen Fehler auf dem Weg des Experten, steht er auf Feldern ohne Beschriftung, und mehr Läufe des Experten ändern daran ohne Rutschen nichts:
Jeder Lauf zeigt denselben Weg. Im Standardfall der App (Baum Tiefe 5, ein Lauf, ohne Rutschen, Zufalls-Seed 36) bleibt Verhaltensklonen bei einem Regret von 72,00 (der Lerner kommt innerhalb des Horizonts von 80 Schritten nie
ans Ziel, der Experte erzielt −8,00), egal wie oft der Experte läuft. DAgger hat nach einer Runde einen Regret von 0,00. Das ist ein Einzelfall; im Mittel über 40 Labyrinthe fällt der Baum Tiefe 5 ohne Rutschen in 13 Labyrinthen aus,
DAgger hat nach zehn Runden keinen Ausfall mehr (weitere Mengen: 1 und 0 Ausfälle gegen 8 und 9). Die Kernbotschaft der Demo ist aber die Einschränkung: **„DAgger ist besser“ stimmt hier nur unter Bedingungen.**

## Modell

* **Labyrinth, Experte, Lerner, Rückgabe, Regret:** wie in „Verhaltensklonen“ (Raster 4 bis 12, jedes Feld mit der Wahrscheinlichkeit 10 bis 35 % (Standard 22 %) ein Regal, der tatsächliche Anteil schwankt also von Labyrinth zu Labyrinth;
  Rutschen 0 bis 20 %; Belohnung −1 je Schritt, +9 beim Betreten der Packstation; Horizont *T* = 4 · (Kantenlänge + Kantenlänge)). Die Module `labyrinth.py`, `experte.py`, `lerner.py` und `bewertung.py` sind Kopien der gemeinsamen Vehikel-Module.
* **DAgger** (`dagger.py`): Runde 0: Der Experte läuft einmal, seine Paare (Feld, Richtung) sind der Datensatz, der Lerner lernt daraus die Regel π₀. Runde *k* + 1: Der Lerner läuft mit π_*k* allein (1 bis 5 Läufe je Runde), der Experte beschriftet
  **jedes dabei besuchte Feld** (ohne die Packstation) mit seiner Richtung, die Paare kommen zum Datensatz, der Lerner wird auf dem ganzen Datensatz neu trainiert. Der Experte führt nur im ersten Lauf (β = 1), danach der Lerner.
* **Verhaltensklonen als Vergleich:** derselbe Lerner, aber der Datensatz besteht aus 1 + (Läufe je Runde) · *k* Läufen des Experten (der erste davon ist derselbe wie bei DAgger). In Runde 0 sind beide Verfahren gleich.
* **Etiketten:** Jeder besuchte Schritt liefert ein Paar, auch wenn das Feld schon im Datensatz steht; ein Lerner, der an einer Wand hängt, liefert bis zum Horizont jedes Mal dieselbe Beschriftung. Die Zahl der Etiketten ist deshalb nicht die Zahl der verschiedenen Felder.
* **Gang mit Stichgängen** (`gang.py`, Sackgasse, Länge 20, Rutschen 5 %, Horizont 6 · Länge): wie in „Verteilungsverschiebung“; hier nur als Fall der Tabelle („billiger Fehler“), ohne Karte.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Rückgabe, Regret und Pfadtrefferquote, exakt** (`bewertung.py`): aus fortgeschriebenen Zustandsverteilungen. Zufällig sind nur Labyrinth und Läufe (Zufallsquelle SplitMix64, `dag_rng.py`): die Läufe des Experten ziehen aus Zufalls-Seed + 1 000 000, die des Lerners aus Zufalls-Seed + 2 000 000.
* **Ausfall:** Ein Regret über 5 (Messkonvention dieser Linie, keine Größe aus der Literatur; der Experte erzielt im 10 × 10-Labyrinth ohne Rutschen im Mittel −8,20, mit 10 % Rutschen −10,37).
* **Experiment und Tabelle „Wann hilft DAgger, wann nicht?“:** über 40 feste Labyrinthe (Zufalls-Seeds 100000 bis 100039); das Experiment folgt den Reglern der Seitenleiste, die Tabelle der sechs Fälle ist **fest** (10 × 10, 22 % Regale, ein Lauf des Lerners je Runde)
  und unabhängig von der Seitenleiste. Mittel des Regrets über die Labyrinthe, Zählung der Ausfälle.
* **Literatur:** Ross, Gordon und Bagnell (2011): der Algorithmus (Abschnitt 3), Theorem 2.2 (Regret ≤ *u* · *T* · ε mit ε unter der eigenen Verteilung des Lerners) in jeder Runde getestet. **Theorem 3.2** verlangt einen No-Regret-Lerner (mittlerer Rückstand auf die beste feste Regel im Rückblick geht gegen null) und eine stark konvexe Verlustfunktion; für die Lerner dieser Demo ist das nicht gezeigt,
  die Aussage wird nicht getestet und nicht behauptet. Die Theoremnummern sind die der Druckfassung (AISTATS 2011, PMLR 15, frei bei proceedings.mlr.press). Theorem 2.2 ist dort für Kosten in [0, 1] formuliert; hier ist *u* der größte Verlust an Rest-Ertrag durch eine einzige Abweichung vom Experten,
  und die Zerlegung des Regrets nach Zeitschritten braucht die Beschränkung nicht. Abweichung vom Original: Algorithmus 3.1 gibt am Ende die auf Prüfdaten beste Regel zurück; die Demo wertet die Regel jeder Runde aus und wählt keine aus.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), ein Lauf des Lerners je Runde, Mittel des Regrets über die Labyrinthe; „Ausfälle“ zählen einen Regret über 5.
Der Regret in den Runden 0, 1, 2, 5 und 10. „Weitere Mengen“ sind je 40 Labyrinthe mit den Seeds 200000 bis 200039 und 300000 bis 300039. Alle Zahlen stammen aus `tests/test_claims.py`, `tests/test_algorithm.py` bzw. den Literatur-Tests.

| Frage | Befund | Test |
|---|---|---|
| Standardfall der App (Baum Tiefe 5, ohne Rutschen, Seed 36, 68 Felder, Weg 18 Schritte)? | Regret von DAgger 72,00 in Runde 0, danach 0,00; Verhaltensklonen mit gleich vielen Läufen des Experten bleibt in allen zehn Runden bei 72,00. Etiketten in den Runden 0, 1, 2: 18, 98 und 116 bei immer 18 verschiedenen Feldern. | `test_standardfall_seed_36_dagger_heilt_in_einer_runde`, `test_etiketten_sind_nicht_gleich_felder` |
| Pfadfehler heilbar: Baum Tiefe 5, ohne Rutschen? | DAgger 23,25 → 8,85 → 10,65 → 5,40 → 0,00, Verhaltensklonen 23,25 in jeder Runde. Ausfälle von DAgger 13 → 5 → 6 → 3 → 0, von Verhaltensklonen durchgehend 13. **Nicht jede Runde ist besser** (8,85 → 10,65). Weitere Mengen: Ausfälle in Runde 10 1 gegen 8 und 0 gegen 9. | `test_heilbar_baum5_ohne_rutschen_dagger_heilt_verhaltensklonen_nicht` |
| Kapazität: Baum Tiefe 3, ohne Rutschen? | DAgger 55,60 → 53,80 → 44,80 → 41,35 → 39,50, Verhaltensklonen 55,60 durchgehend. Ausfälle von DAgger 31 → 30 → 25 → 23 → 22 gegen durchgehend 31. Weitere Mengen: Ausfälle in Runde 10 20 gegen 22 und 16 gegen 30. Im Standardlabyrinth (Seed 36) bleibt der Baum Tiefe 3 in allen zehn Runden bei 72,00. | `test_kapazitaet_baum3_ohne_rutschen_dagger_heilt_nur_zum_teil`, `test_kapazitaet_seed_36_baum3_bleibt_in_allen_runden_bei_72` |
| Lernt der Baum den Weg des Experten (ohne Rutschen, alle Wegfelder je einmal beschriftet) fehlerfrei? | Baum Tiefe 3 in 8 von 40 Labyrinthen, Tiefe 5 in 26 von 40 (weitere Mengen 13 und 32, 10 und 30); Tabelle und 1-NN in 40 von 40. Ein Hinweis auf zu wenig Kapazität, kein Beweis: Im Standardlabyrinth (Seed 36) lernt auch Tiefe 5 den Weg so nicht fehlerfrei, DAgger heilt trotzdem. | `test_der_weg_des_experten_wird_von_baum3_oft_nicht_fehlerfrei_gelernt_von_baum5_seltener` |
| Nichts zu heilen: Tabelle, ohne Rutschen? | Regret 0,00 in allen Runden, bei beiden Verfahren, in allen drei Mengen. | `test_tabelle_ohne_rutschen_hat_nichts_zu_heilen` |
| Rauschen: Tabelle, Rutschen 10 %? | DAgger 11,16 → 7,55 → 5,63 → 4,58 → 2,99, Verhaltensklonen 11,16 → 5,98 → 5,08 → 3,60 → 2,33: **DAgger liegt hinter Verhaltensklonen.** Ausfälle (DAgger gegen Verhaltensklonen) in den Runden 0, 1, 2, 5, 10: 38 gegen 38, 29 gegen 23, 23 gegen 16, 17 gegen 7, 7 gegen 1; in Runde 10 der weiteren Mengen 6 gegen 0 und 5 gegen 0. | `test_rauschen_mit_rutschen_tabelle_dagger_liegt_hinter_verhaltensklonen` |
| Rauschen: Baum Tiefe 5, Rutschen 10 %? | DAgger 16,63 → 12,17 → 11,70 → 11,28 → 12,67, Verhaltensklonen 16,63 → 17,50 → 17,17 → 15,07 → 12,92: uneinheitlich. Ausfälle in Runde 10 (DAgger gegen Verhaltensklonen) 12 gegen 24; in den weiteren Mengen 20 gegen 22 und 10 gegen 10. Im Standardlabyrinth (Seed 36, Rutschen 10 %) starten beide bei 19,46, und Verhaltensklonen springt von 19,33 auf 0,06 und zurück auf 19,39: ein einzelnes Labyrinth schwankt. | `test_rauschen_mit_rutschen_baum5_uneinheitlich`, `test_rauschen_seed_36_ein_einzelnes_labyrinth_schwankt` |
| Billiger Fehler: Tabelle im Gang mit Stichgängen (Sackgasse, Länge 20)? | DAgger 1,88 → 1,82 → 1,77 → 1,62 → 1,45, Verhaltensklonen 1,88 → 1,81 → 1,79 → 1,60 → 1,38: gleichauf. Kein Ausfall in keiner Runde und keiner der drei Mengen. | `test_billiger_fehler_im_gang_gleichauf_und_ohne_ausfall` |
| Kleiner Fall (4 × 4, 7 Felder, Baum Tiefe 2, Seed 422)? | Experte −5 + 9 = 4; Regret von DAgger 36 → 36 → 0 → 0 → 0 → 0 → 0 → 0 → 36 → 36 → 36, Verhaltensklonen 36 in allen Runden. Etiketten 6, 38, 70, 76 …, in Runde 8 106, danach 138 und 170. In Runde 8 kippt der Baum zurück: Die Felder 3 und 4, an denen der Lerner früher hing, tragen 38 und 36 Etiketten, die übrigen 7 bis 9, und Feld 0 bekommt Norden. | `test_runde_0_der_lauf_des_experten_und_die_erste_aufteilung` und weitere in `tests/test_algorithm.py`, `test_kleiner_fall_dagger_heilt_in_runde_2_und_faellt_in_runde_8_zurueck` |
| Hält Theorem 2.2 in jeder Runde? | Regret ≤ *u* · *T* · ε in 1760 von 1760 Fällen im Labyrinth (20 Labyrinthe × Rutschen 0 und 10 % × Tabelle, 1-NN, Baum Tiefe 3 und 5 × Runden 0 bis 10; davon 1014 mit Regret > 0, die übrigen 746 sind Gleichheiten 0 ≤ 0) und in 660 von 660 im Gang (20 Seeds × 3 Lerner × Runden 0 bis 10; davon 539 mit Regret > 0). | `test_theorem_2_2_im_labyrinth_in_jeder_runde_von_dagger`, `test_theorem_2_2_im_gang_fuer_gelernte_lerner_in_jeder_runde` |

## Ehrliche Grenzen

* **Ein Labyrinthtyp, ein Experte, drei Lerner.** Die Zahlen gelten für 10 × 10 mit 22 % Regalen, ein Lauf des Lerners je Runde und die genannten Zufalls-Seeds; die Mengen streuen stark (Ausfälle von Baum Tiefe 5 ohne Rutschen im ersten Lauf: 13, 8 und 9 von 40). Signifikanztests gibt es nicht.
* **DAgger ist nicht überall besser.** Mit 10 % Rutschen und einem Lauf des Lerners je Runde liegt DAgger bei der Tabelle hinter Verhaltensklonen, im Gang gleichauf, beim Baum Tiefe 5 uneinheitlich; für andere Rutschwerte oder mehr Läufe je Runde gibt die Tabelle keine Zahlen. Der Vorteil zeigt sich, wo der Lerner Fehler **auf dem Weg des Experten** macht und die Demonstrationen sonst immer dieselben bleiben (ohne Rutschen).
* **Die Erklärungen sind Hypothesen.** Rauschen (mit Rutschen kommt auch der Experte allein auf Felder abseits des Weges), Kapazität (zu wenige Blätter) und billiger Fehler passen zu den Befunden; keine der drei wird einzeln belegt. Das Maß „Weg fehlerfrei gelernt“ ist gierig und ungewichtet und kein Beweis für fehlende Kapazität.
* **Keine Garantie.** Theorem 3.2 gilt für No-Regret-Lerner bei stark konvexem Verlust; für die Lerner dieser Demo ist beides nicht gezeigt. Der Rückfall des kleinen Falls in Runde 8 zeigt von Hand nachgerechnet, dass ein flacher Baum bei ungleich gewichteten Beschriftungen auch wieder schlechter werden kann; bei den Mittelwerten über 40 Labyrinthe (zum Beispiel 8,85 → 10,65) ist die Ursache nicht einzeln belegt, auch die Streuung der Läufe spielt mit.
* **Der Experte ist jederzeit befragbar und kostenlos.** In der Praxis ist die Beschriftung oft der teure Teil; die Demo zählt Etiketten, bewertet sie aber nicht mit Kosten.
* **Verhaltensklonen hat hier immer genau die Läufe des Experten, die DAgger an Beschriftungsläufen bekommt.** Ein anderer Maßstab (gleiche Zahl Etiketten) würde die Vergleiche verschieben, weil im Stillstand dasselbe Feld mehrfach zählt.
* **Zufallsquelle SplitMix64** (eigene Implementierung statt `random` oder numpy-Zufall): ausgelegt darauf, dass ein Zufalls-Seed auf Windows und Linux dieselben Labyrinthe und Läufe liefert.

## Verifikation

Die Suite hat 105 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): der kleine Fall (4 × 4, Seed 422): die Gini-Werte aller fünf Kandidaten der ersten Aufteilung (Zeile bis 0, 1, 2: 1/4, 1/4, 2/5; Spalte bis 0, 1: 4/9, 2/5), der Lauf des Lerners (6, 5, dann 30-mal Feld 3), die Etikettenzahlen 6, 38, 70, 76 und der Regret 36, 36, 0, 0.
* **Orakel** (`tests/test_oracle_dagger.py`): Datensatz von `dagger` gegen den unabhängig aufgebauten Datensatz, jedes Paar trägt die Expertenaktion, die Tabelle widerspricht dem Experten nirgends, die Besuche des Lerners gegen die exakten Zustandsverteilungen (4000 Läufe, Toleranz aus dem Standardfehler), der Lauf ist ein gültiger Weg.
* **Literatur** (`tests/test_literatur_imitation.py`): Theorem 2.2 in den Runden 0 bis 10, im Labyrinth (1760 Fälle) und im Gang (660 Fälle), auch mit mehreren Läufen je Runde (Runden 0 bis 4).
* **Eigenschaften** (`tests/test_eigenschaften_dagger.py`), **Randfälle** (`tests/test_edge_cases.py`, die Ecken von Kantenlänge, Regalanteil, Rutschen und Läufen je Runde, jeweils mit Tabelle und Baum Tiefe 8), **Verdikte** (`tests/test_verdicts.py`), **Zahlen der README** (`tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jeder Lerner, alle Minima und alle Maxima zugleich), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bewertung.py` | Rückgabe, Regret, Pfadtrefferquote, Fehlerraten, *u* (exakt aus Zustandsverteilungen) |
| `dag_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `dag_evaluation.py` | Analyse eines Labyrinths, Messreihen über feste Labyrinthe, Fälle, Verdikte |
| `dag_layout.py` | Fester Kopf (Stylesheet) |
| `dag_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `dag_rng.py` | Zufallsquelle SplitMix64 |
| `dag_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `dagger.py` | DAgger und Verhaltensklonen mit gleich vielen Läufen des Experten: Runden, Datensatz, Läufe des Lerners |
| `experte.py` | Value Iteration, Experte, Bellman-Residuum |
| `gang.py` | Gang mit Stichgängen (Sackgasse, Einbahn) |
| `labyrinth.py` | Labyrinth, Übergangsmodell, Läufe |
| `lerner.py` | Tabelle, 1-NN, flacher Gini-Baum |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handrechnung, Orakel, Literatur, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Ein Regler für β** (Mischung aus Experte und Lerner): nur der erste Lauf führt der Experte (in der Quelle als häufig gute Wahl genannt); ein Regler brächte Vergleiche ohne Befund.
* **Aktives Lernen** (die informativsten Beschriftungen anfordern): verwandt, aber DAgger fragt nach den Feldern, die der Lerner **tatsächlich besucht**.
* **No-Regret-Lerner und die Garantie aus Theorem 3.2:** hier nicht umgesetzt und nicht getestet; die Lerner sind bewusst klein (Tabelle, 1-NN, flacher Baum).
* **Kosten der Beschriftung:** der Experte ist kostenlos befragbar.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
