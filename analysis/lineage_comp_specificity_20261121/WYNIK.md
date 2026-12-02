# WYNIK — swoistość prognozy kompensacji (EKSPLORACYJNE, 21.11.2026)

Definicje zapisane przed liczeniem: `DEFINICJE.md`. Skrypt: `spec.py` → `result.json`. 0 forwardów, 0 wag; tylko
`analysis/atlas/heavy_1110/A3/result.json` i `A3_qwen3/result.json`. Recenzja niezależna: brak.

Błąd prognozy r kopii: e = |prognoza − r_copy|. D = e(linia bazowa) − e(właściwy rodzic); D > 0 = właściwy rodzic lepszy.
CI 95% z bootstrapu klastrowego po neuronach rodzica (10 000).

## Wariant główny (partner w warstwie ±1, to samo zadanie i klasa, ten sam znak a, najbliższe |a|)
| para | linia bazowa | komórki / neurony | mediana e własny rodzic | mediana e linia | mediana D [CI] | średnia D [CI] | komórki D>0 | neurony D>0 (test znaków) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5 | inny dopasowany neuron rodzica | 17 / 13 | 0,023 | 0,584 | 0,56 [0,18; 1,05] | 0,61 [0,34; 0,89] | 14/17 | 11/13 (p = 0,02) |
| Qwen2.5 | inna kopia u dziecka | 14 / 11 | 0,025 | 0,902 | 0,82 [0,15; 1,20] | 0,75 [0,40; 1,06] | 12/14 | 9/11 (p = 0,07) |
| Qwen3 | inny dopasowany neuron rodzica | 8 / 7 | 0,013 | 0,250 | 0,16 [0,01; 0,98] | 0,44 [0,15; 0,75] | 8/8 | 7/7 (p = 0,02) |
| Qwen3 | inna kopia u dziecka | 8 / 7 | 0,049 | 0,248 | 0,20 [0,00; 0,99] | 0,44 [0,16; 0,73] | 8/8 | 7/7 (p = 0,02) |

Pokrycie: partnera w warstwie ±1 ma 17 i 14 z 27 komórek (Qwen2.5) oraz 8 z 11 (Qwen3).

## Wrażliwość
- Bez limitu warstw (pokrycie 23/27 i 10/11): Qwen2.5 mediana D 0,34 [0,04; 0,64] (rodzic) i 0,42 [0,19; 0,90] (dziecko), neurony 15/18 i 14/17;
  Qwen3 0,16 [0,04; 1,07] i 0,16 [0,00; 0,96], neurony 9/9 i 9/9.
- Bez ostatniej warstwy dziecka: Qwen2.5 0,54 [0,15; 1,05] i 0,75 [0,15; 1,39] (16 i 13 komórek); Qwen3 0,28 i 0,62 (5 i 6 komórek).

## Odczyt wg reguły zapisanej z góry
- Qwen2.5: **swoistość WSPARTA (eksploracyjnie)** — dolna granica CI mediany D > 0 w obu porównaniach przy pokryciu ≥ 12 komórek.
  Właściwy rodzic przewiduje r kopii z błędem ok. 0,02; inny neuron rodzica o podobnej warstwie i |a| albo inna kopia u dziecka — z błędem 0,6–0,9.
- Qwen3: ten sam kierunek we wszystkich 8 komórkach, ale pokrycie 8 < 12 → **opis bez werdyktu**.

## Czego to NIE pokazuje
1. Brak podziału FIT/TEST: dopasowanie partnerów i błąd liczone na tych samych 60 wierszach na klasę.
2. Kierunek zapisu nie był dopasowany (wymaga wag); zastąpiony znakiem wkładu bezpośredniego. Partner o podobnym kierunku zapisu
   mógłby przewidywać lepiej — to jest właściwy test z planu v2 (E3), tu niewykonalny.
3. „Samo dziecko” = kopie innych wybranych rodziców, nie losowe neurony dziecka.
4. Mało jednostek: 13 i 7 neuronów; Qwen3 to niemal jedno zadanie (pronoun_so). Neurony wybrane przez DLA/atlas, tylko górny blok.
5. Wynik mówi o swoistości prognozy, nie o mechanizmie (ten sam zapis podany innemu blokowi odbiorczemu — osobna interwencja).

## Uzupełnienie po recenzji Astry (21.11.2026, `docs/audyty_2026-11-21/RECENZJA_ASTRA_LINEAGE_v2_2026-11-21.md`)
Astra odtworzyła dobór i liczby niezależnie (własny bootstrap, ziarno 42): zgodne w granicach zmienności bootstrapu. Jej ustalenia, które ograniczają wniosek (potwierdziłem przeliczeniem z `result.json`):
- **Jakość dopasowania partnera jest słaba.** W tolerancji ±30% wielkości wkładu bezpośredniego mieści się tylko **2/17** partnerów rodzicielskich w Qwen2.5 i 1/8 w Qwen3 (ilorazy |a| partnera do celu od 0,12 do 8,1); dla partnerów-kopii u dziecka 6/14 i 3/8. Algorytm minimalizował różnicę, ale nie miał górnej granicy. Kierunku zapisu nie dopasowano w ogóle (tylko znak wkładu).
- **Pokrycie:** Qwen2.5: 90 komórek → 33 ponad progiem u rodzica → 27 także u dziecka → 14 z obiema kontrolami (11 neuronów). Qwen3: 30 → 13 → 11 → 7 (6 neuronów). Dwa wiersze „po 8 komórek” dla Qwen3 to nie te same komórki. Na wspólnej puli mediany D: 0,605 i 0,823 (Qwen2.5), 0,044 i 0,128 (Qwen3).
- Partnerzy się powtarzają (11 i 9 różnych partnerów obsługuje 17 i 14 celów), a bootstrap traktuje ich jako ustalonych — przedziały są zbyt optymistyczne.
- Wariant „bez ostatniej warstwy” usuwał cele, ale dopuszczał partnerów z tej warstwy. Liczby 0,34 i 0,42 podane w planie v2 to wariant bez limitu warstw Z ostatnią warstwą; przy obu ograniczeniach naraz jest 0,34 i 0,39.
- Dla kontroli „inna kopia dziecka” w Qwen2.5 test znaków po neuronach daje 9/11, p = 0,065 (reguła zapisana z góry opierała się na przedziale mediany komórek i jest spełniona; to inna statystyka).

**Status wyniku:** EKSPLORACYJNY. Wolno go streszczać wyłącznie z tą etykietą i w brzmieniu: „właściwy rodzic dawał medianę błędu 0,023 wobec 0,584 dla innego neuronu dobranego według zadania, klasy, znaku wkładu i bliskości warstwy (17 komórek, 13 neuronów, Qwen2.5)”. Sformułowanie „o podobnej wielkości wkładu” jest nieuprawnione. **Teza o swoistości ponad dopasowany kierunek zapisu i wielkość wkładu — dopiero po pełnym E3** (`analysis/lineage_v5_20261121/PREREG_E3_Yi.md`).
