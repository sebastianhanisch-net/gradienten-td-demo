# Richtige Gradienten – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-gradienten-td-demo.streamlit.app/)**

Demo der Reihe „Lernen mit Merkmalen“ aus den Konzepte-Demos auf der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Werden statt eines Fachs je Zustand nur wenige Gewichte über Merkmalen gelernt, kann Semi-Gradient-TD bei Daten, die anders verteilt sind als die Besuche der bewerteten Politik, davonlaufen. Die Demo stellt drei Verfahren daneben, die dagegen gebaut sind: Residual-Gradient, TDC (dazu GTD2) und Emphatic-TD.

Vorgänger in der Reihe sind „Drei Zutaten: wenn Werte davonlaufen“ (das Davonlaufen selbst) und „Wohin TD läuft“ (der TD-Fixpunkt ist nicht die beste Darstellung). Daneben steht „Gierig ins Abseits“ (was schiefgeht, wenn man aus genäherten Werten eine Politik macht). Die Beispiele sind Wege zur Packstation in kleinen Lagern und Bairds Gegenbeispiel.

## Kernfrage

Die drei Verfahren laufen mit passendem Schrittmaß in Erwartung nicht davon. **Aber wo landen sie, wie lange brauchen sie, und gilt das auch mit einzelnen Stichproben?**

## Modell

Gegeben sind die Merkmale `Φ` (eine Zeile je Zustand), die Übergänge `P` der bewerteten Politik, die Belohnungen `r`, der Diskontfaktor `γ` und die Datenverteilung `d`, aus der die Aktualisierungen kommen. Geschätzt wird `v̂ = Φw`; der wahre Wert ist `v = (I − γP)⁻¹r`. Mit `X = Φ − γPΦ` und `D = diag(d)`:

* **Semi-Gradient-TD:** `w += α Φ'D(r − Xw)`
* **Residual-Gradient:** `w += α X'D(r − Xw)`
* **TDC:** `w += α (Φ'D(r − Xw) − γ(PΦ)'DΦ v₂)`, `v₂ += β (Φ'D(r − Xw) − Φ'DΦ v₂)`
* **Emphatic-TD:** `w += α Φ' diag(m)(r − Xw)` mit der Betonung `m = (I − γP')⁻¹d`

Der Wertfehler ist die Wurzel des mittleren quadratischen Abstands zu den wahren Werten, im Lager gewichtet mit den Besuchen der bewerteten Politik, bei Baird gleich über alle 7 Zustände. Die Formeln stehen ausführlich im Ausklappfeld „📐 Mathematische Formulierung“ der App.

| Beispiel | Zustände, Gewichte | Daten | Wertfehler der Startgewichte |
|---|---|---|---|
| Lager 5 × 2 | 9 Plätze, 3 (Konstante, Gang, Platztiefe) | 90 % gezielt an drei Plätze, Rest gleich auf alle 9 (zusammen 93 % an den dreien) | 1,73 |
| Lager 3 × 2 | 5 Plätze, 5 (je Gang und je Platztiefe, Rang 4) | 90 % gezielt an drei Plätze, Rest gleich auf alle 5 (zusammen 96 %) | 1,70 |
| Baird, Belohnung 0 | 7 Zustände, 8, `γ = 0,99` | gleichmäßig aus allen 7 | 5,32 |
| Baird, Belohnung −1 | wie oben, wahre Werte −100 | wie oben | 104,33 |

Das Lager 5 × 2 ist ausgesucht: Es gehört zu den 9 von 84 Dreiermengen dieses Lagers, bei denen Semi-Gradient-TD davonläuft.

## Methodik

* **Lösungspunkt:** TD und TDC lösen `Φ'DXw = Φ'Dr`, der Residual-Gradient die kleinsten quadratischen Residuen `r − Xw`, Emphatic-TD dieselbe Gleichung wie TD mit `m` statt `d`.
* **Tempo:** Gezählt werden erwartete Aktualisierungen, bis der Abstand zum eigenen Lösungspunkt dauerhaft höchstens 1 % des Anfangsabstands ist. Eine erwartete Aktualisierung mittelt über alle Zustände und ist nicht mit einem Übergang vergleichbar.
* **Stichproben:** 100 Läufe zu 20.000 Übergängen je Verfahren, Schrittmaß (2⁻³, 2⁻⁶, 2⁻¹⁰) und Beispiel, Zufalls-Seed 1, Zufall aus SplitMix64. Im Lager wird der Platz aus `d` gezogen (Emphatic-TD: ganze Fahrten ab diesem Platz, also andere Daten), bei Baird läuft eine Bahn der Verhaltenspolitik mit Wichtung. TDC mit `β = α`.
* **Vorgerechnet** sind die Bänder, das beste Schrittmaß je Verfahren und eine Zählung über Lagerfälle (`tools/rechne_tabelle.py`, `gtd_tabelle.json`).

## Befunde (gemessen, keine Behauptungen)

| Frage | Befund | Test |
|---|---|---|
| Wo landen die Verfahren im Lager 5 × 2? | Wertfehler am Lösungspunkt: beste Darstellung 0,57, Emphatic-TD 0,86, Residual-Gradient 1,81, TDC (derselbe Punkt wie der TD-Fixpunkt) 2,62; gar nicht lernen: 1,73. | `test_loesungspunkte` |
| Und wenn die Werte darstellbar sind? | Im Lager 3 × 2 und in beiden Baird-Fassungen liegen TD-Fixpunkt, Residual-Gradient, TDC und Emphatic-TD bei Wertfehler 0. | `test_loesungspunkte` |
| Wie oft ist „stabil“ auch schlechter als nichts? | Von 111.224 Lagerfällen (2 bis 6 Gänge mal 2 bis 6 Plätze, höchstens 24 Plätze, Packstation in der linken Hälfte der Gänge samt Mittelgang, zwei Merkmalsarten, 90 % oder 99 % gezielt an drei Plätzen) läuft Semi-Gradient-TD in 1062 davon; in diesen ist der TD-/TDC-Punkt 265-mal schlechter als gar nicht lernen, der Residual-Gradient-Punkt 130-mal, der Emphatic-Punkt 5-mal. Alle drei Zahlen stammen aus den Fällen mit den Merkmalen Konstante, Gang, Platztiefe (437 kippende Fälle); mit je einem Gewicht je Gang und Platztiefe (625 kippende Fälle) ist kein Punkt schlechter. | `test_lagerfaelle` |
| Wie viele erwartete Aktualisierungen bei `α = 0,25`, `β/α = 1`? | Residual-Gradient, TDC, Emphatic-TD: Lager 5 × 2 1065, 2692, 77; Lager 3 × 2 1159, 1455, 61; Baird (0) 605.526, 604.973, 2; Baird (−1) 772.336, 771.584, 15. | `test_tempo_bei_gleichem_schrittmass` |
| Und mit dem besten Schrittmaß je Verfahren? | Gesucht über `α` von 2⁻¹³ bis 2 (`β/α` 0,25 bis 64): Lager 5 × 2 Residual-Gradient 132 (am Rand, `α = 2`), TDC 1356, GTD2 322, Emphatic-TD 19; Baird (0) Residual-Gradient 302.762, TDC 302.693 (`β/α = 4`), Emphatic-TD 2. | `test_bestes_schrittmass` |
| Ist TDC auf Baird sehr langsam? | Ja, auch mit dem besten geprüften Schrittmaß: Mit `α = 0,5`, `β/α = 4` ist der Punkt erst nach 302.693 erwarteten Aktualisierungen auf 1 % erreicht (Emphatic-TD: 2). Mit `α = 0,005`, `β = 0,05` liegt der Wertfehler nach einer Million noch bei 1,72; mit `α = 0,5`, `β/α = 1` läuft TDC davon. | `test_tdc_auf_baird_haengt_am_schrittmass`, `test_bestes_schrittmass` |
| Geht TDC direkt zu seinem Punkt? | Im Lager 5 × 2 mit `α = 0,5` liegt der Wertfehler nach 10 erwarteten Aktualisierungen bei 0,68 und endet bei 2,62: Es kommt an der guten Gegend vorbei und läuft zum schlechteren Punkt. | `test_tdc_kommt_an_der_guten_gegend_vorbei` |
| Gilt „stabil“ auch mit Stichproben? | Nicht für jedes Verfahren: Auf Baird (0) mit `α = 2⁻¹⁰` liegt der Median von Emphatic-TD nach 20.000 Übergängen bei 70 (Zufalls-Seed 1; über fünf Seeds zu je 100 Läufen 70 bis 100) und damit weit über dem Start 5,32; `α = 2⁻²⁰` endet bei 5,51, noch über dem Start. TDC und Residual-Gradient liegen bei `α = 2⁻¹⁰` und `2⁻⁶` unter dem Start, bei `2⁻³` laufen sie davon. | `test_emphatic_auf_baird`, `test_stichproben_baird` |
| Stichproben im Lager 5 × 2 (`α = 2⁻⁶`)? | Median nach 20.000 Übergängen: Residual-Gradient 1,81, TDC 2,38 (10 bis 90 %: 2,12 bis 2,72), Emphatic-TD 0,85 (andere Daten, siehe Methodik); Semi-Gradient-TD 5,1 Millionen. | `test_stichproben_lager` |
| Warum nicht einfach den Bellman-Fehler verkleinern? | A-presplit mit `q = 0,5`: Der Residual-Gradient lernt B = 0,75 statt 1 und C = 0,25 statt 0 (Wertfehler 0,40), TD lernt B = 1 und C = 0 (0,35, so gut wie die beste Darstellung). | `test_presplit` |
| Und mit nur einem Folgezustand? | Lager 3 × 2, Roboter bleibt mit `p = 0,2` stehen: Der Lösungspunkt mit einer Stichprobe (mittlerer quadratischer TD-Fehler) hat Wertfehler 0,42, der mit zwei Stichproben (Bellman-Fehler) 0,00. Im Lager 5 × 2 liegt der Punkt mit einer Stichprobe näher an der Wahrheit (2,13 gegen 2,26), ein Gegenfall. | `test_rutschen`, `test_rutschen_ueber_alle_p` |
| Hilft TDRC? | TDRC (`β_reg = 1`, zweiter Vektor mit `α`) ist auf Baird (0) mit 11.013 erwarteten Aktualisierungen schneller als TDC (302.693), läuft im Lager 5 × 2 aber in Erwartung bei jedem geprüften `α` (2⁻¹³ bis 2) davon; mit `β_reg` bis 0,03 konvergiert es dort, mit 0,1 bis 3 bei `α = 0,5` nicht. | `test_tdrc` |
| Zwei Zustände, ein Gewicht? | Bei `p = 0,9` Anteil in Zustand 1: Der TD-Fixpunkt −0,40 stößt ab, Residual-Gradient 0,15, Emphatic-TD 0,65, beste Darstellung 0,60. | `test_zwei_zustaende` |

## Ehrliche Grenzen

* „Läuft nicht davon“ gilt **in Erwartung** und nur für ein passendes Schrittmaß: Mit `α = 1` läuft TDC im Lager 5 × 2 davon, auf Baird auch Residual-Gradient und Emphatic-TD. Bei TDC muss auch `β/α` passen: Im Lager 5 × 2 läuft es mit `β/α = 0,25` bei jedem geprüften `α` (2⁻¹⁶ bis 2) davon.
* „Emphatic-TD liegt am nächsten an der Wahrheit“ gilt hier nur für die Lösungspunkte der vier Beispiele der Seitenleiste (im Zwei-Zustände-Regler liegt bei `p = 0,3` der TD-Punkt `w = 0,56` näher an der besten Darstellung 0,60 als der von Emphatic-TD mit 0,54), in Erwartung und mit bekanntem Modell oder ganzen Fahrten für die Betonung. Mit Stichproben scheitert es auf Baird bei allen drei geprüften Schrittmaßen.
* Die Lager sind sehr klein (5 und 9 Plätze), die Wege fest; Aktionen und Politikverbesserung kommen nicht vor.
* Die Bänder stammen aus 100 Läufen und 20.000 Übergängen; „unterwegs“ heißt nur, dass der Median nach dieser Zahl noch nicht am Punkt ist.
* TDC wird in den Stichproben nur mit `β = α` gerechnet.
* Ein Klick rechnet auf dem Entwicklungsrechner 0,6 bis 1,5 s (ohne den ersten Aufruf mit den Bibliotheksimporten; Messung dieser README, nicht im Test); die Cloud ist langsamer.
* **Literatur:** Baird (1995), *Residual Algorithms* (nur die Kurzfassung gelesen). Sutton und Barto, *Reinforcement Learning*, 2. Auflage, Abschnitte 11.2, 11.5, 11.7, 11.8 (Textfassung in Teilen gelesen). Sutton u. a. (2009), TDC und GTD2 (im Original nicht gelesen). Sutton, Mahmood und White (2016), Emphatic TD (Zusammenfassung gelesen). Ghiassian u. a. (2020), TDRC (Zusammenfassung gelesen).

## Befunde und Korrekturen gegenüber dem Plan

* **TDC auf Baird:** Die Vormessung nannte `α = 0,5` ohne `β/α`. Mit `β/α = 1` läuft TDC dort in Erwartung davon; nötig ist `β/α` nahe 4 (vom Regler nur der Wert 4). Der voreingestellte `α`-Wert der App ist deshalb 0,25.
* **Emphatic-TD auf Baird mit Stichproben:** Die Vormessung fand einen Median von 123, die Demo mit ihrem Zufallsstrom 70 (Zufalls-Seed 1) und 70 bis 100 über fünf Seeds. Die Aussage „scheitert“ bleibt.
* **TDRC** war ungemessen: Es läuft im Lager 5 × 2 in Erwartung davon (siehe Befunde), ist also kein Ersatz, der „alles stabil“ macht.
* **Bestätigt:** die vier Lösungspunkte im Lager 5 × 2, die Zählung 1062 / 265 / 130 / 5, 1,72 nach einer Million Aktualisierungen, 0,68 nach 10 und 0,42 gegen 0,00 beim Rutschen.

## Tests

230 Tests in `tests/`, seriell rund 4 bis 9 Minuten je nach Auslastung (Windows-Entwicklungsrechner; Messung dieser README, nicht im Test). Orakel: exakte Brüche mit Gauß-Elimination, Zustandsschleifen statt Matrizen, kleinste Quadrate auf den Residuen, schrittweises Zählen der Aktualisierungen und eine eigene SplitMix64- und Lernschleife in reinem Python.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `gtd_rng.py` | SplitMix64 (Kopie aus dem gemeinsamen Messkern der Reihe) |
| `gtd_welt.py` | Lager und Baird aus dem Messkern, dazu die Aufgaben dieser Demo |
| `gtd_verfahren.py` | Lösungspunkte, erwartete Aktualisierungen, Verlauf und Tempo |
| `gtd_stich.py` | Stichprobenläufe (vektorisiert und einzeln) |
| `gtd_messung.py`, `gtd_tabelle.py`, `gtd_tabelle.json` | vorgerechnete Bänder, beste Schrittmaße und Lagerfälle |
| `gtd_evaluation.py` | Kennzahlen und Verdikte |
| `gtd_constants.py`, `gtd_presets.py` | Regler, Presets, Permalink |
| `gtd_visualization.py`, `gtd_layout.py`, `gtd_pdf_export.py` | Abbildungen, fester Kopf, PDF-Kurzbericht |
| `modul_frisch.py` | lädt geänderte Module nach einem Update neu |
| `tools/rechne_tabelle.py` | erzeugt `gtd_tabelle.json`; `--check` vergleicht |
| `tests/` | Handrechnung, Orakel, Ränder, Verdikte, Presets, Layout, AppTest, Tabelle, Aussagen |

## Bewusst nicht enthalten

* Steuern mit Maximum über Aktionen, Netze als Näherung, Eligibility Traces.
* Weitere Gradientenverfahren über Residual-Gradient, TDC, GTD2 und TDRC hinaus, und ein Regler für `β_reg` von TDRC.
* Stichprobenläufe mit zwei unabhängigen Folgezuständen für den Residual-Gradient.
* Die Theorie zur Konvergenz mit Stichproben; die Demo misst nur.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 9714
```

Tests: `pip install -r requirements-dev.txt`, dann `pytest tests -q`.

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
