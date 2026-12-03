# PREREG — prospektywny test „stara kopia vs bliźniak” (Qwen2.5-14B → Qwen2.5-32B), 18.11.2026

Status: PREREJESTRACJA, bez biegu. Zero forwardów. Predykcja zamrażana skryptem `predict.py --weights --rows --freeze`
(dopiero po recenzji tego pliku; bieg >2 h obliczeń → bramka biegu wg AGENTS.md). Źródła wymagań:
`docs/audyty_2026-11-18/UNIKALNOSC_FABLE_ATLAS_TRANSFER.md` (sekcja „Dla bliźniaka”), `docs/audyty_2026-11-18/FABLE_POMINIETE_TROPY.md` (T1, T2).

## 0. Lekcje z poprzednich prób
- **Aneks I3 (Qwen3, `docs/ANEKS_I3_2026-11-14.md`, wynik `analysis/atlas/heavy_1110/I_qwen3/annex/RESULT.md`): INCONCLUSIVE, n_eval=4**
  (stara>bliźniak 3, bliźniak>stara 1; fałszywe 0/8). Przyczyny: bliźniaki istnieją tylko dla indeksów <8192, część komórek miała
  <5 bloków, kandydaci ograniczeni do potwierdzeń jednego atlasu (8 zadań). Recenzja predykcji I3 (L1) przewidziała to „z konstrukcji”.
  Wniosek: n trzeba policzyć PRZED biegiem z listy kandydatów i reguły ≥5 bloków; tu para Qwen2.5 (pełne podwojenie, każdy wpis ma bliźniaka).
- **twin_vs_old v2 (13.11, `docs/KOLEJKA_ARCHIWUM.md`):** zablokowany, bo te same wiersze co Test I i prognoza po obejrzeniu marginesów.
  Wynik post hoc (`posthoc_v2_reach.py`, kopia skryptu z scratchpadu): OLD>TWIN 6/10, TWIN>OLD 3/10, bliźniaki „niosą” 9/10 vs fałszywe 6/100.
  Wniosek: świeże wiersze, rozłączne tekstowo; grupa A z bliźniakami nigdy nieablowanymi.
- **T1/T2 (Fable 18.11):** udział bliźniaka rośnie z różnicą cos BRAMKI (Spearman 0,89 Test I n=15; 1,00 I3 n=5); cos `down` dał fałszywie
  ujemne E3v2. Zależność cos→zachowanie jest pomieszana z obecnością bliźniaka; HAMULCE A2/B2 bez korelacji (+0,41/−0,07).
  Wniosek: predyktor główny = Δcos bramki; `down` wtórny; addytywność jako osobny test.

## 1. Kandydaci (n)
Wszystkie wpisy POTWIERDZONE regułą atlasu w ekranach rodzica Qwen2.5-14B: `stream_atlas/Qwen2.5-14B.json` (v2, 18), `Qwen2.5-14B_v3.json` (15),
`heavy_1110/I/Qwen2.5-14B_atlasI.json` (15); po deduplikacji (zadanie, neuron): **34 pary** (wszystkie L38–47 → dziecko L54–63, stara = ten sam
indeks w l+16, bliźniak = indeks+13824).
- **Grupa A (prospektywna, główna): 19 par** na zadaniach stream (attractor, pronoun_so, yesno, reflexive, sva_was, capital); bliźniaki nie były ablowane
  w Teście I. **Nieprawdziwe dla 8/19 par — patrz Runda 2, H1 (obowiązuje warstwa „clean”).** Wyjątek: `reflexive|L56N18761`, `yesno|L59N23898` — bliźniak był kandydatem atlasu 32B (flaga w `candidates.json`; analiza A raportowana z nimi i bez nich).
- **Grupa B (wtórna): 15 par** z Testu I (bliźniaki ablowane w Teście I → wynik na świeżych wierszach to replikacja post hoc wzorca, nie prospektywny test).
- Ocenialna para: komórka ze świeżymi wierszami ≥5 bloków i ≥24 wiersze. Wymóg: **n_eval(A) ≥ 10**, inaczej werdykt UNDERPOWERED (bez wniosku).

## 2. Świeże wiersze
Bateria v3 (`atlas/tasks.py`, `generate_v3`). Sprawdzone: we wszystkich zadaniach kandydatów bloki v3 są już zużyte przez atlasy 14B/32B,
OPRÓCZ pronoun_so i reflexive (po 30 nieużytych bloków, 1 wiersz/blok). Definicja: wiersz świeży = tekst nieobecny w (a) całej baterii v2,
(b) wierszach FIT/TEST Testu I, (c) wierszach FIT/TEST atlasów v3 14B/32B (rekonstrukcja z tokenizerem, sprawdzana skrótami/licznościami).
Dla pronoun_so/reflexive używane są wyłącznie nowe bloki; dla pozostałych — nowe wiersze w znanych blokach (nowe kombinacje leksykalne;
ograniczenie: nie jest to rozłączność bloków). Do 64 wierszy na zadanie, zrównoważone po blokach, seed 20261118 → `fresh_rows.json` (sha w predykcji).
Zadania jednowierszowe na blok z <5 blokami świeżymi → para nieocenialna.

## 3. Warianty (ablacja zerowa wejścia `down_proj`, ostatni token; margines log p(pos)−log p(neg))
Na parę: stara, bliźniak, **obie naraz**, 3 fałszywe bliźniaki. Na zadanie: baseline. Po stronie 14B: ablacja rodzica na tych samych świeżych wierszach.
**Fałszywe bliźniaki:** losowe indeksy w nowej połowie [13824, 27648) tej samej warstwy dziecka, z |cos_down(rodzic, fałszywy) − cos_down(rodzic, bliźniak)| ≤ 0,05
(brak 3 w puli → najbliższe), z wyłączeniem prawdziwych bliźniaków kandydatów; wybór z wag przed pomiarem.

## 4. Zamrożony predyktor
- **Główny:** przewidywany nośnik = BLIŹNIAK, gdy Δg = cos_gate(rodzic, bliźniak) − cos_gate(rodzic, stara) > 0, inaczej STARA; oraz Spearman(Δg, udział bliźniaka).
- **Wtórny:** to samo z Δd (cos `down`).
- Z plików (Test I) dla grupy B Δg>0 tylko u 2/15 (emotion L46N2970, tense L47N557); grupę A wypełnia `--weights`.

## 5. Miary i reguły odczytu (progi z góry)
e(x) = średnia zmiana marginesu, s = znak efektu rodzica, CI = bootstrap bloków 95% (B=2000). Udział bliźniaka u = s·e_tw / (s·e_old + s·e_tw) (gdy mianownik >0).
1. **Kto niesie:** D = s·(e_tw − e_old); CI>0 → TWIN, CI<0 → OLD, inaczej TIE.
2. **Predyktor (A):** trafność = trafienia/(TWIN+OLD). PREDICTOR_SUPPORTED, gdy rozstrzygniętych ≥10, trafność ≥0,7 i dwumian jednostronny p<0,05,
   ORAZ Spearman(Δg, u) ≥0,5 z p<0,05; PREDICTOR_NOT_SUPPORTED, gdy trafność ≤ odsetek większościowej klasy lub Spearman ≤0; inaczej WEAK.
   Uwaga: przy przewadze OLD sama klasa większościowa daje wysoką trafność — dlatego warunek Spearmana jest obowiązkowy.
3. **Częstość przejęć:** nośnik „niesie”, gdy CI(s·e) >0 i |e| > max|e| jego 3 fałszywych. TAKEOVER_COMMON, gdy TWIN ≥1/3 rozstrzygniętych i odsetek
   niosących bliźniaków > odsetek niosących fałszywych (Fisher jednostronny p<0,05); OLD_DOMINATES, gdy OLD ≥2/3 i TWIN ≤1/5; inaczej MIXED.
   Prognoza (na bazie post hoc 6/10 vs 3/10): MIXED.
4. **Addytywność (dziecko):** R = s·e_both / (s·e_old + s·e_tw). ADDITIVE, gdy mediana R ∈ [0,8; 1,25] i CI mediany (bootstrap par) ⊂ [0,67; 1,5];
   SUPERADDITIVE (mediana >1,25: kopie się kompensują — ablacja jednej zaniża jej rolę); SUBADDITIVE (<0,8: nasycenie).
5. **Suma vs rodzic:** Q = s·(e_old + e_tw) / s·e_parent(14B, te same wiersze). „Podział z konstrukcji” = ADDITIVE i mediana Q ∈ [0,67; 1,5];
   „przejęcie” = TWIN niesie przy Q w tym przedziale i u >0,5. Także Q_both = s·e_both / s·e_parent. Post hoc: mediana sum/rodzic 0,71 (Qwen2.5), 1,03 (Qwen3).
6. Grupa B i wariant A bez dwóch flagowanych par: opisowo, te same reguły. Żadnej zmiany progów po pierwszym forwardzie 32B.

## 6. Koszt (z `predict.py`, `candidates.json`)
34 pary × 6 wariantów + 9 baseline'ów = **216 wariantów 32B**. t0 = 4,5–6 min/wariant od warstwy 0 (dzienniki); z buforem rezydualnym w warstwie ablacji
t(L) = t0·(64−L)/64 — warstwy 54–63 to 1/64–10/64 kosztu → **24,7 wariantu-ekwiwalentu ≈ 1,9–2,5 h**; bez bufora 16–22 h (wtedy tylko grupa A: ~9–12 h).
Plus 14B: 46 wariantów (warstwy 38–47 z 48, tanie; ≤1 h). Bieg tylko sam na maszynie, niski priorytet, po zakończeniu I35/B1.

## 7. Ograniczenia
Jedna para (Qwen2.5); nowe bloki tylko w 2 zadaniach; ablacja zerowa; 3 fałszywe na parę; procedura rozrostu Qwen nieujawniona (bliźniak wnioskowany z wag).
Wynik dotyczy ekranu 52 kandydatów, nie wszystkich funkcji modelu.


## Runda 2 (18.11, po recenzji `docs/audyty_2026-11-18/RECENZJA_FABLE_TWIN_PREREG.md`: CHANGES_REQUESTED) — OBOWIĄZUJE ZAMIAST §4–§6 tam, gdzie się różni

Sucha próba `--rows` (sam tokenizer 32B, wyjście `TWIN_OUT=<scratchpad>`, zero forwardów) po poprawkach: obie kontrole rekonstrukcji (Test I — skróty; stream v3 — liczności + listy bloków) przechodzą.
Wynik: **34 pary, ocenialnych 19, w tym „clean” (bliźniak nigdy nieablowany w 32B) 8** (attractor 2, sva_was 4, yesno 2). Nie istnieją dalsze potwierdzone wpisy Qwen2.5-14B (wszystkie trzy ekrany stream v2/v3 + atlas I są już w puli), więc pulę da się poszerzyć tylko obniżając progi.

| Uwaga | Wdrożenie |
|---|---|
| B1 `--rows` (IC.rows podmienia SA.CONTRAST) | `predict.py`: zapis/przywrócenie `SA.CONTRAST` (try/finally); kontrola stream v3 porównuje też `fit_blocks`/`test_blocks`. Sucha próba przechodzi. |
| B2 n_eval(A)=11 | Próg dla zadań jednowierszowych na blok obniżony do ≥15 wierszy i ≥10 bloków (uzasadnienie: jednostką bootstrapu jest blok, a 10 bloków = minimum TEST baterii v3); dodaje tylko reflexive L46N3194. Ocena klasowa (H2) zabiera pronoun_so (10 wierszy female). **Warstwa clean n=8 < 10 → test potwierdzający na clean = UNDERPOWERED, raport opisowy.** Analiza główna na wszystkich 19 ocenialnych (opcja b recenzji), z warstwami clean / twin_seen; nazywana „częściowo prospektywną” (11/19 bliźniaków był już ablowany gdzieś w programie, ale nie na tych wierszach). |
| B3 sprzeczna reguła | Jedno kryterium główne: **Spearman ρ(Δg, u), jednostronny (ρ>0), p permutacyjne (10 000 permutacji Δg, seed 20261118)**. Kolejność werdyktów: (1) n_u < 10 → UNDERPOWERED; (2) ρ ≥ 0,40 i p < 0,05 na 19 parach ORAZ ρ ≥ 0,40 w samej grupie A (n_u ≥ 8) → GATE_PREDICTS_SHARE; 19 par przechodzi, a grupa A nie → REPLICATES_TEST_I_ONLY; grupa A n_u < 8 → A_UNDERPOWERED (Runda 3; ρ w clean nadal raportowane); (3) ρ ≤ 0 → NOT_SUPPORTED; (4) inaczej WEAK. Trafność znaku (Δg>0, oraz próg −0,07 z Testu I), AUC i porównanie z klasą większościową — wyłącznie opisowo; odniesienie: Test I 11/15 (0,73) przy klasie większościowej 0,60. Stare reguły 2–3 §5 tylko opisowo. |
| H1 bliźniaki już ablowane | Flaga `twin_prior_ablation` (8 par A z tabeli recenzji + wszystkie 15 z grupy B) i `stratum` clean/twin_seen w `candidates.json`; clean raportowana obok wyniku głównego. |
| H2 efekty klasowe o przeciwnych znakach | `eval_cls` zamrożone z `by_class` rodzica: przeciwne znaki klas lub |dominująca| ≥ 2×|druga| → ocena tylko na wierszach klasy dominującej, znak s z tej klasy; inaczej wszystkie wiersze ze średnią zrównoważoną klasowo. Ocenialność liczona na wierszach klasy oceny. |
| H3 attractor v2 | Teksty `SA.attractor_rows(sh, 2)` dodane do `used`. |
| H4 progi i INCONCLUSIVE | u liczone tylko, gdy |e_old|+|e_tw| ≥ 0,10 i CI bootstrapu bloków dla s·(e_old+e_tw) wyklucza 0; R tylko dla par z u i gdy |e_both| ≥ 0,05; Q tylko, gdy |e_parent| ≥ 0,10 i CI e_parent (14B, te same wiersze) wyklucza 0. Addytywność: mediana R ∈ [0,8; 1,25] i CI ⊂ [0,67; 1,5] → ADDITIVE; mediana poza [0,8; 1,25] i CI rozłączny z [0,8; 1,25] → SUPER/SUBADDITIVE; inaczej INCONCLUSIVE. To samo dla Q; <6 par z Q/R → UNDERPOWERED. |
| M1 koszt | Model kosztu jak w kodzie biegu: wszystkie warianty od L0 = 54 (10/64 pełnego przebiegu) + 1 baza na zadanie. Uruchamiane tylko 19 ocenialnych par: 114 wariantów + 7 baz ≈ 25 ekwiwalentów → **~2–2,5 h przy t0 = 4,5–6 min** (recenzja szacuje ~3 h z innego przeskalowania; przyjmujemy ≤3 h jako górę) + 14B ≤1 h. Przekracza 2 h → bramka biegu obowiązuje. |
| M2 fałszywe bliźniaki | Dopasowanie po **cos bramki** (miara predyktora): |cos_gate(rodzic,fałszywy) − cos_gate(rodzic,bliźniak)| ≤ 0,05, z wyłączeniem prawdziwych bliźniaków, kandydatów atlasu 32B dla zadania i starej kopii; pula < 3 → 3 najbliższe, etykieta `nearest_similar` („najbardziej podobne neurony nowej połowy”, nie „dopasowane”); zapis `fake_pool_size`, `gate_gap`, cos down. Fałszywy „niesie” wg tej samej reguły co bliźniak (CI s·e > 0 i |e| ≥ 0,05). Jednostką testu jest PARA: porównanie „bliźniak niesie” vs „odsetek niosących fałszywych w parze” testem znaków par (jednostronny), nie Fisherem po wszystkich fałszywych. |
| M3 zależności | p Spearmana permutacyjne; dodatkowo raport „jeden wpis na neuron rodzica” (L47N6875, L40N1814, L47N8413 występują w 2 zadaniach — zostaje wpis z większym |efektem rodzica|) i z zablokowaną permutacją w obrębie zadania. |

## Runda 3 (18.11, uwaga R2-H1 recenzji Fable)
- Reguła B3 zmieniona (wariant 1): GATE_PREDICTS_SHARE wymaga dodatkowo ρ ≥ 0,40 w grupie A (ocenialne pary A: 11; n_u ≥ 8); inaczej REPLICATES_TEST_I_ONLY lub A_UNDERPOWERED. To samo w `RULES` w `predict.py`.
- Niskie: `cost()` liczy tylko pary ocenialne (19 par, 114 wariantów + 7 baz); `candidates.json` odświeżony przez `--rows` (sam tokenizer).
- `--weights` (2,5–3 GB RAM) uruchamiany dopiero w pauzie I35; `--freeze` po nim.
