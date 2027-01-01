# P2-Test: Chartanalyse als Informationsquelle

Zeitraum 2022-12-21 bis 2026-10-06 · Lern-/Testgrenze 2025-07-02 · 47607 Fälle (Titel × Tag) · Horizont 40 Handelstage

**Urteil: weder Prognosequelle noch belegter Filter**

## Test 1 – Zusatzinformation (nicht bestanden)
Vorsprung je Fall erklärt durch oberstes Analysten-Fünftel (F5) und Technik-Prognose (je 1 Standardabweichung).

| | Fälle | Blöcke | F5 | t | Technik je σ | t |
|---|---|---|---|---|---|---|
| Lernzeitraum | 30113 | 17 | +1,72 % | +3,96 | +0,74 % | +3,76 |
| Testzeitraum | 17494 | 9 | +0,97 % | +1,12 | +0,44 % | +1,10 |

## Test 2 – Praxis, Testzeitraum (nicht bestanden)
Bestes Fünftel je Tag gegenüber dem Rest. Fusion mit gleich definiertem Messrauschen (σ_vA +7,01 %, σ_vT +3,40 %, Analystengewicht 13%).

| Auswahl nach | Vorsprung bestes Fünftel | Rest | Spreizung |
|---|---|---|---|
| nur Analysten | +0,62 % | -0,06 % | +0,69 % |
| korrigierte Fusion | +0,37 % | +0,00 % | +0,37 % |
| nur Technik | +0,50 % | -0,03 % | +0,53 % |

Spreizung Fusion minus Analysten, Mittel über Zeitblöcke: +0,05 %, t = +0,04

## Test 3 – Trendfilter innerhalb F5 (nicht bestanden)

| | Fälle | Vorsprung | Schwankung | Ø größter Rückschlag | Anteil Rückschlag > 10 % |
|---|---|---|---|---|---|
| Aufwärtstrend | 3636 | +1,93 % | +15,06 % | -7,22 % | 26% |
| übrige | 4384 | +0,98 % | +15,14 % | -7,34 % | 28% |

Differenz Vorsprung: +1,42 % (t = +1,25) · Differenz Rückschlag: -0,31 % (t = -0,60)
