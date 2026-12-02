# Etap A — 2 pary (Qwen2.5 14B→32B, Qwen3 14B→32B) — 2026-11-18

Źródło liczb: `stageA_2pairs.json` (skrypt `stageA_2pairs.py`, tylko odczyt JSON; wejścia w `analysis/atlas/heavy_1110/I/` i `I_qwen3/`).
„Atlas” = przesiew 52 kandydatów (DLA/con, K=4) na 8 zadaniach held-out, potwierdzanych ablacją na wierszach TEST
(reguła `atlas/stream_atlas.py` l.201: |eff|≥0,25 i ≥10×max|kontrola| i zgodność znaku ≥80%, albo efekt klasy ≥max(0,25;10×kontrola)).
Nie wszystkie funkcje modelu. Jednostka: (zadanie, neuron dziecka).

## Tabela (P = prognozy główne, slot „old”)
| para | |P| | |C| | |P∩C| | precyzja vs C | recall C przez P | znak na P∩C | P w liście kandydatów C | P z regułą wielkości w Teście I |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5 14B→32B | 15 | 12 | 3 | 0,20 | 0,25 (3/12) | 3/3 | 4/15 | 5/15 |
| Qwen3 14B→32B | 18 | 15 | 13 | 0,72 | 0,87 (13/15) | 13/13 | 14/18 | 14/18 |

Wrażliwość P+bliźniaki (slot twin): Qwen2.5 |P|=30, |P∩C|=5, recall 5/12=0,42, precyzja 0,17; Qwen3 |P|=23, |P∩C|=14, recall 14/15=0,93, precyzja 0,61. Znak 5/5, 14/14.

## C∖P (efekt ogólny z atlasu dziecka)
- Qwen2.5: 9 wpisów; najsilniejszy wpis C w ogóle jest pominięty: emotion L62N16794 (+0,69); dalej emotion L54N18284 (−0,21), color L62N3839 (+0,21), tense L62N18229 (−0,18), sva_has L63N12529 (+0,17), oraz 4 o |eff|<0,1 (potwierdzone gałęzią klasową).
- Qwen3: 2 wpisy: tense L63N24073 (−0,27), gender L57N5762 (−0,11).
- L63N4829 (wspomniany w briefie) pochodzi z wcześniejszego atlasu na zadaniach eksponowanych (`analysis/atlas/stream_atlas/Qwen2.5-32B*.json`), nie z atlasI na zadaniach held-out — nie wchodzi do tej tabeli.

## Per zadanie (P/C/P∩C)
Qwen2.5: color 4/3/1, emotion 3/3/0, gender 2/1/1, language 1/2/0, sva_has 3/2/1, tense 2/1/0, antonym 0/0/0, plural 0/0/0.
Qwen3: color 4/4/4, emotion 4/3/3, gender 3/3/2, language 2/1/1, sva_has 2/1/1, tense 3/3/2, antonym 0/0/0, plural 0/0/0.

## Porównywalność P i C
Zgodne: te same 8 zadań, te same wiersze (split hash, battery 3, per_task 48, identyczne `split_info`), ta sama reguła potwierdzenia i parametry (K=4, n_ctrl=5) w atlasie rodzica i dziecka.
Niezgodne / ograniczenia:
1. Wpisy P nie były oceniane przez przesiew dziecka, jeśli neuron dziecka nie trafił na jego listę 52 kandydatów (Qwen2.5: 11/15 P poza listą; Qwen3: 4/18). „Precyzja vs C” liczy je jako fałszywe, choć C nic o nich nie mówi — to dolna granica, nie odsetek fałszywych.
2. Weryfikacja P na dziecku (Test I) używa innej reguły: bootstrap blokowy vs 10 losowych kontroli, eff w klasie `eval_cls`, bez warunku zgodności znaku 80%. Przybliżenie reguły atlasu (|eff|≥0,25 i ≥10×ctrl_max) na tych pomiarach: 5/15 i 14/18 (`summary.predictions_atlas_rule`). Hit wg reguły Testu I: 15/15 i 17/18.
3. Znak na P∩C porównuje znak prognozy z efektem ogólnym atlasu dziecka.
4. C to też ograniczony ekran: recall względem C ≠ kompletność funkcji dziecka.
5. Mapa obejmuje tylko slot „old” (prognozy główne); zakres warstw dziecka L54–63 (Qwen2.5) / L56–63 (Qwen3).

## Koszt
Niezmierzony porównywalnie. Zapisane liczniki (`summary.cost`): atlas14 12 031 s / 29 881 s, atlas32 1 077 s / 40 434 s, ablacja Testu I 10 070 s / 9 884 s — licznik atlas32 może obejmować tylko ostatnie wznowienie, w danych Qwen3 jest uśpienie 22 790 s (errata). Bez parsowania dzienników wywołań (Etap C) brak twierdzenia o oszczędności.

## Reguła odczytu z briefu — stan częściowy (2/3 par)
Recall ≥0,8 w każdej parze: Qwen2.5 0,25 — NIE spełnione (Qwen3 0,87 spełnione). Znak ≥0,9: spełnione w obu (3/3, 13/13; małe n w Qwen2.5). Braki poza P∪C: niezmierzone (Etap B). Koszt: niezmierzony.
Już teraz warunek „recall ≥0,8 w każdej parze” pada na Qwen2.5, więc teza „atlas rodzica zastępuje przesiew dziecka” nie może zostać przyjęta wg zamrożonej reguły, niezależnie od pary 3 i Etapów B/C (przy obecnej definicji P = slot old; z bliźniakami 0,42 — też nie).

## Uzupełnienie POST HOC: warianty mapy z bliźniakiem (`stageA_twin_variants.py` → `stageA_twin_variants.json`)
Bliźniak = indeks + szerokość MLP rodzica (Qwen2.5: +13824, 13824→27648; Qwen3: +17408 tylko dla n<8192, 17408→25600; `atlas/heavy_I_common.py` l.41, `heavy_I3_common.py` l.50). Sloty bliźniacze potwierdzonych wpisów rodzica były zamrożone w `prediction.json` jako secondary (`slot: twin`; frozen_at 2026-11-11 / 2026-11-15, przed testem), więc wariant (b) jest częściowo prospektywny; ujęcie jako recall względem C jest post hoc. Wariant (a) tu obejmuje wszystkie warstwy dziecka z mapy (wynik równy prognozom głównym).

| para | (a) stary slot | (b) stary+bliźniak | (c) + kandydaci niepotwierdzeni (stary+bliźniak) |
|---|---|---|---|
| Qwen2.5 | 3/12 = 0,25 (15 wpisów) | 5/12 = 0,42 (30) | 6/12 = 0,50 (128) |
| Qwen3 | 13/15 = 0,87 (18) | 14/15 = 0,93 (23) | 14/15 = 0,93 (83) |

- (b) odzyskuje w Qwen2.5 emotion L54N18284 (bliźniak L38N4460; Test I eff −0,556) i emotion L62N16794 (bliźniak L46N2970; Test I eff +1,845, najsilniejszy efekt całego testu; `I/result.json`, `secondary`); w Qwen3 tense L63N24073 (bliźniak L39N6665).
- (c) dokłada w Qwen2.5 tense L62N18229 (bliźniak kandydata rodzica L46N4405, niepotwierdzonego).
- Pozostałe pominięcia po (b), klasyfikacja: Qwen2.5 — 1 „kandydat rodzica niepotwierdzony” (L62N18229), 6 „indeksu nie było wśród kandydatów rodzica” (L62N3839 +0,21, L63N12529 +0,17, L63N1423 +0,10, L62N22045 +0,09, L55N9568 −0,07, L59N10465 −0,05); Qwen3 — 1 „indeks poza kandydatami rodzica” (gender L57N5762 −0,11). Kategoria „inne” pusta.
- Kontekst: `docs/KOLEJKA_ARCHIWUM.md` 13.11 — twin_vs_old v2 post hoc: bliźniaki „niosą” 9/10 komórek vs fałszywe 6/100.
- Reguła odczytu (recall ≥0,8 w każdej parze) nadal nie spełniona w Qwen2.5 w żadnym wariancie (maks. 0,50). Pozostałe braki to głównie neurony, których rodzic w ogóle nie miał na liście kandydatów — ograniczenie przesiewu rodzica, nie mapy.

## Korekta 18.11 (przegląd Fable `docs/audyty_2026-11-18/FABLE_BLEDY_CALOSCI.md`, K1): znak na wielkości klasowej i niestabilność zbiorów
- `stageA_2pairs.py` l.38–40 porównywał znak prognozy z efektem OGÓLNYM dziecka (komentarz obiecywał efekt klasy). Przeliczone nowym skryptem `stageA_sign_class.py` → `stageA_sign_class.json` (stary `stageA_2pairs.json` bez zmian): znak klasy dominującej 3/3 i 13/13; klasy oceny rodzica (`eval_cls`, gdy jest w `by_class` dziecka) 2/2 i 11/11. Wniosek o znaku bez zmian.
- Gałąź reguły: C potwierdzone wyłącznie gałęzią klasową 12/12 (Qwen2.5) i 12/15 (Qwen3; 3 obiema); potwierdzone wpisy rodzica 11/15 i 16/18 tylko klasową; gałąź „tylko ogólna” 0 razy.
- Ograniczenie: w color/language/antonym klasa = jedno słowo, 4–5 wierszy TEST z jednego bloku, więc przynależność do P i C zależy od średniej 4–5 wierszy względem progu 0,25; recall/precyzja porównują zbiory niestabilne przy progu. Dopisane do `papers/ATLAS_TRANSFER_v0_20261118/main.tex` (Limitations). Poprawione też −0,12 → −0,11 (gender L57N5762, JSON −0,1146) i status I35 opatrzony datą stanu.
