# Swoistość prognozy kompensacji — definicje (zapisane PRZED liczeniem, 21.11.2026) — EKSPLORACYJNE

Pytanie (recenzja Astry, pkt 2): o ile lepiej przewidujemy r kopii u dziecka, gdy znamy r jej WŁAŚCIWEGO rodzica,
niż gdy znamy r innego, dopasowanego neuronu rodzica albo r innych neuronów samego dziecka?

Dane (tylko istniejące pliki, 0 forwardów, 0 wag): `analysis/atlas/heavy_1110/A3/result.json` (Qwen2.5 14B→32B, 90 komórek)
i `analysis/atlas/heavy_1110/A3_qwen3/result.json` (Qwen3 14B→32B, 30 komórek). Pola: a_parent, a_copy, r_parent, r_copy,
task, cls, layer (warstwa kopii), pair (neuron rodzica), copy. Nie używam żadnych plików trwającego testu starych par.

Komórki oceniane: `included == true` (|a| ≥ 0,3 po obu stronach; 27 i 11).

Trzy prognozy r_copy(i):
- OWN: r_parent(i).
- MP (dopasowany inny neuron rodzica): r_parent(j), j ≠ i (inny neuron rodzica), to samo zadanie i klasa, |a_parent(j)| ≥ 0,3,
  ten sam znak a_parent; wybór: najmniejsza |różnica warstw|, przy remisie najmniejsze |ln(|a_parent(j)|/|a_parent(i)|)|.
  Wariant główny: różnica warstw ≤ 1. Wariant szeroki: bez limitu warstw (raport osobno). Brak partnera → komórka poza porównaniem (pokrycie raportowane).
- CH (samo dziecko): r_copy(j), j ≠ i (kopia innego neuronu), to samo zadanie i klasa, |a_copy(j)| ≥ 0,3, ten sam znak a_copy;
  wybór jak wyżej na warstwie dziecka i a_copy. Te same warianty limitu warstw.
Pula partnerów: wszystkie komórki pliku (nie tylko included) spełniające warunek |a| po właściwej stronie.

Miara: błąd e_X(i) = |prognoza_X − r_copy(i)|. Wynik: sparowane różnice D_MP = e_MP − e_OWN i D_CH = e_CH − e_OWN
(dodatnie = właściwy rodzic lepszy); mediana i średnia z 95% CI z bootstrapu klastrowego po neuronach rodzica (10 000, seed 0);
liczba komórek z D > 0; test znaków dwustronny na poziomie neuronów (średnia D na neuron).
Wrażliwość: bez ostatniej warstwy dziecka (L63).
Odczyt zapisany z góry: „swoistość WSPARTA (eksploracyjnie)”, gdy dolna granica CI mediany D > 0 dla obu porównań w wariancie głównym
przy pokryciu ≥ 12 komórek; inaczej opis bez werdyktu.

Odstępstwa od propozycji Astry (dane ich nie umożliwiają): (1) brak podziału FIT/TEST — dopasowanie i błąd na tych samych wierszach;
(2) kierunek zapisu niedostępny bez wag — przybliżony znakiem a (znak wkładu bezpośredniego); (3) „inne neurony dziecka” to kopie innych
wybranych rodziców, nie losowe neurony dziecka (kontrole losowe prawie nigdy nie mają |a| ≥ 0,3); (4) neurony były wybrane przez DLA/atlas.
