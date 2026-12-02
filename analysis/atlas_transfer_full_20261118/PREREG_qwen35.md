# PREREG — przeniesienie atlasu, para Qwen3.5 9B-post → 27B

Zamrożone 18.11.2026 przed powstaniem `analysis/atlas/heavy_1116/I35/result.json` i `Qwen3.5-27B_atlasI35.json`
(sha w FROZEN_qwen35.json). Pary Qwen2.5/Qwen3 znane — tylko opisowo. Werdykt per para.

Definicje: P = potwierdzone wpisy atlasu 9B (17) przeniesione mapą I35 (`prediction.json`), warianty (a) slot główny,
(b) wszystkie zmapowane kopie. C = wpisy 27B potwierdzone funkcją `confirmed()` (stream_atlas w. 196–201) w niezależnym
atlasie 27B, te same zadania i wiersze TEST (asercja równości `split_info`).

Miary (wariant (a) główny, (b) wtórny): recall = |P∩C|/|C|; precyzja = odsetek P spełniających `confirmed()` w ablacjach
`cp|` I35 na dziecku; zgodność znaku na wszystkich P zmierzonych w dziecku; CI 95% Clopper–Pearson.

Werdykt dla pary:
- TRANSFER_REPRODUCES_SCREEN: recall ≥ 0,8 ORAZ precyzja ≥ 0,6 ORAZ znak ≥ 0,9, przy |C| ≥ 8.
- PARTIAL: recall ∈ [0,5; 0,8) albo precyzja ∈ [0,3; 0,6), pozostałe jak wyżej.
- NOT_REPRODUCED: recall < 0,5 albo znak < 0,9.
- UNDETERMINED: |C| < 8 albo brak atlasu 27B.
Progi ustalone bez znajomości wyników trzeciej pary; nie zmieniać po wyniku. Nie twierdzić oszczędności kosztu (Etap C osobno).
