# B0 — losowe neurony kontrolne pod regułą atlasu (bez biegu modelu), 2026-11-18

Skrypt: `b0_random.py` (tylko tokenizer dziecka do odtworzenia wierszy TEST i klas; digest zgodny z prediction.json). Dane: `analysis/atlas/heavy_1110/{I,I_qwen3}/test_ckpt.json`.
Reguła `confirmed()` = stream_atlas.py w.196–201: (|eff|≥0,25 i ≥10·ctrl_max i sign_agree≥0,8) LUB max po klasach |średni efekt klasy| ≥ max(0,25; 10·ctrl_max).
ctrl_max (główny) = pole ctrl_max z `<dziecko>_atlasI.json` dla zadania. Czułość: ctrl_max = max |średni efekt| pozostałych rand w zadaniu (LOO), w komórce zadanie|warstwa (LOO), oraz ctrl_max=0.

| para | rand confirmed | CI 95% (C–P) | LOO zadanie | LOO komórka | ctrl_max=0 | max |eff| rand |
|---|---|---|---|---|---|---|
| Qwen2.5 14B→32B (Test I) | 0/140 | 0–2,6% | 0/140 | 0/140 | 0/140 | 0,0019 |
| Qwen3 14B→32B (I3) | 0/120 | 0–3,0% | 0/120 | 0/120 | 0/120 | 0,0061 |

Per warstwa (Test I): L54 0/20, L56 0/10, L57 0/20, L58 0/10, L60 0/10, L62 0/30, L63 0/40.
Per warstwa (I3): L56 0/10, L57 0/10, L58 0/30, L59 0/10, L62 0/20, L63 0/40.
Per zadanie: wszystkie 0/n (antonym i plural_after_num nie mają komórek rand). Szczegóły w `b0_random.json`.

Porównanie (ta sama reguła, ctrl_max atlasu): pred| 7/15 (Test I), 14/18 (I3); sec| 3/19, 2/8; match| 0/60, 0/72; pos| 0/25, 0/29.
Wariantów `cp|` w tych checkpointach nie ma — porównaniem przeniesionych prognoz są `pred|` (primary) i `sec|`.

Uwaga o mianownikach: zamrożone `random_cells` mają 140 (Test I) i 120 (I3) neuronów, nie 150/180 jak w briefie/recenzji. I35 nie liczone (brak pełnego checkpointu w zakresie zadania).

Interpretacja: w warstwach testu (warstwy slotów kopii, indeksy < szerokość rodzica — nie cały model) tło losowych wpisów spełniających regułę atlasu wynosi 0, z górną granicą 2,6% / 3,0%. Wynik jest odporny na wybór ctrl_max (nawet ctrl_max=0), bo efekty losowe są ~100× poniżej progu 0,25. To granica częstości, nie pokrycie: nie mówi, ile istotnych neuronów leży poza listami w pozostałych warstwach.
