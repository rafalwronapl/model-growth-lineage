# A3 / A3Q3 — ramię losowych kontroli bez bliźniaków (2026-11-18, 0 forwardów)
Plik: `null_no_twins.json` (ten katalog). Skrypt jednorazowy liczący wyłącznie z decomp_*.json i result.json.

**Bliźniaki wśród „losowych” kontroli (j ≡ n mod szerokość rodzica):** A3 (Qwen2.5, 13824): 3 — L57N17822 (kopia L57N3998),
L59N23898 (L59N10074), L61N15951 (L61N2127); wszystkie w plikach decomp_copy (kontrole dopasowane |akt| i ‖w_down‖ w
decomp_pron, który nie wyklucza bliźniaka). A3Q3 (Qwen3, 17408): 0.

**Testy A3/A3Q3 bez zmian.** T-corr, T-layer i T-equiv nie używają kontroli (null = permutacje par w obrębie zadania /
warstwy ±1), więc corr 0,956/0,97, null p95 0,60/0,73, p = 0,0001 i werdykty SUPPORTED zostają.

**Zmienia się opisowa linia bazowa „ta sama warstwa, dowolny kierunek”** (recenzja Fable 18.11, tabela):
Qwen2.5 z bliźniakami 9 komórek / 5 par z |a| ≥ 0,3, corr(r_rodzic, r_ctrl) = 0,54; **bez bliźniaków 6 komórek / 3 pary,
corr = −0,82**, mediana |r_ctrl − r_rodzic| 0,24 (kopia na tych komórkach ~0,09). Wszystkie 3 bliźniaki przechodziły |a| ≥ 0,3,
czyli dodatnia „linia bazowa” 0,54 była niesiona przez bliźniaki (rodowód), nie przez warstwę. Qwen3: 0 komórek w obu wariantach.
n = 6 / 3 pary — wyłącznie opis.

**LINEAGE v3:** tekst nie cytuje ani kontroli losowych A3, ani wartości 0,54 (sprawdzone grep w main.tex/supplement.tex) —
zdań do podmiany brak. Liczby kontroli w Test I / I3 („matched 8/60, 5/72”) pochodzą z innego kodu (heavy I) i nie były
tu sprawdzane pod kątem bliźniaków — osobny punkt do kolejki.
