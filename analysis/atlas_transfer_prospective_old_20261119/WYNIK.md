# WYNIK — prospektywny test starych par Qwen2.5-14B → Qwen2.5-32B (ramię N, FULL 8 zadań)

Data: 2026-11-23. Bieg dziecka zakończony 23.11 02:47 (rc=0, 8/8 zadań, decyzja wykonawcza FULL: prognoza 13,4 h < limit 43,5 h).
Etykiety: H-N1, H-N2, L1–L3 = **TEST** (zamrożony PREREG §7, FROZEN.json 19.11 11:53); aneks DUP = **TEST** prerejestrowany (osobna rodzina, wynik UNDETERMINED).
L4/L5 i A1–A3 = **EKSPLORACYJNE**. Wyniki SUPPORTED czytać jako „WSPARTE (małe n, jedna para)”. Wszystkie liczby wyprodukowane skryptami (bez ręcznego przepisywania):
- `python analyze.py Qwen2.5 N` → `result_Qwen2.5_N.json` (sha analyze.py = FROZEN 9383bb4d…; sha prognoz zgodne z FROZEN_pred — inaczej assert)
- `python analyze_dup.py pred_Qwen2.5_N.json pred_Qwen2.5_Ndup.json child_Qwen2.5_N.json` → `result_dup_Qwen2.5.json`
- `python ../old_pairs_annex_explo_20261121/annex_explo.py Qwen2.5` → `../old_pairs_annex_explo_20261121/WYNIK_annex_Qwen2.5.json` (sha annex_explo.py = FREEZE ace00ba5…)
- `python check_resume.py` → `resume_check_Qwen2.5.json` (test zgodności wznowień; skrypt dopisany po biegu, niezamrożony)
Pliki analizy (analyze.py, analyze_dup.py, annex_explo.py) nie były zmieniane; run.py zmienił się w trakcie biegu dziecka (b248817b → df2c3d41, ANEKS_KOLEJNOSC — ujawnione, otagowane, recenzja Fable uznała za nieszkodliwe). CI = Clopper–Pearson 95% (A1–A3: Wilson), chyba że zaznaczono.

## 1. Werdykty TEST
| Hipoteza | Liczby | CI 95% | Werdykt |
|---|---|---|---|
| H-N1(a) główna: atlas rodzica zastępuje przesiew dziecka | recall 7/17 = 0,41; precyzja 12/21 = 0,57; znak 21/21 = 1,00 | recall [0,18; 0,67]; prec. [0,34; 0,78]; znak [0,84; 1] | **NOT_REPRODUCED** (recall < 0,5) |
| H-N1(b) (+twin) | recall 11/17 = 0,65; precyzja 0,43 (n=42); znak 0,88 | recall [0,38; 0,86]; prec. [0,28; 0,59]; znak [0,74; 0,96] | NOT_REPRODUCED (znak < 0,9) |
| H-N1r (odporna) | recall 6/15 = 0,40; precyzja 0,47 (n=19); znak 1,00 | [0,16; 0,68]; [0,24; 0,71] | NOT_REPRODUCED |
| H-N2 precyzja > tło losowe | P(a) 12/21 vs losowe 0/80 | losowe [0; 0,045]; Fisher p = 2,5·10⁻¹⁰ | **SUPPORTED** |
| L1 znak u potwierdzonych rodzica | 23/24 = 0,96 | [0,79; 1,00] | **WSPARTE** (praktycznie tylko blok przesunięty: 22/24; poza nim znak 0,62) |
| L2 status (PPV) | 12/24 = 0,50 (kopia 0: 0,50); nowe u dziecka w R1: 0/45 | [0,29; 0,71]; [0; 0,079] | **NOT_SUPPORTED** (PPV < 0,6) |
| L3 stopniowanie w zadaniu | ρ = 0,68, n = 62 jednostki | bootstrap klastrowy [0,41; 0,84] | **WSPARTE** (dolna CI > 0,3; 62 z 81 jednostek — tylko zgodny znak) |

Raporty M5: NEAR (6/13 recall, prec. 0,64) vs FAR (1/4, UNDETERMINED |C|=4); „nigdy niemierzone” recall 2/17. Stabilność progu:
precyzja 0,57 (0,25) → 0,43 (0,35–0,55). Per zadanie: add1 0 potwierdzonych u rodzica i dziecka; copy_seq 2 → 0; sva_that 3 → 1; pronoun_his 4 → 4.
Teza łączna (§7) wymaga TRANSFER w obu parach — przy NOT_REPRODUCED w Qwen2.5 jest **nieosiągalna** niezależnie od Qwen3.

## 2. EKSPLORACYJNE
- L4 bliźniak: UNDETERMINED z konstrukcji (0 neuronów bez bliźniaka; 26 z bliźniakiem, mediana ratio 0,31).
- L5 joint: UNDETERMINED (n = 1).
- Aneks DUP (TEST, prerejestrowany): D-L2 i D-L1 **UNDETERMINED** (w grupie dup tylko 1 potwierdzony u rodzica; 0/1 potwierdzony u dziecka). Shifted: L1 22/22,
  PPV 12/22 = 0,55 [0,32; 0,76]; dup vs shifted Fisher p = 0,48 (opisowo). Bloku zduplikowanego ten bieg nie rozstrzyga.
- A1 (znak z linią bazową): linia rodzica 23/24 (0,96 [0,80; 0,99]) vs DLA dziecka 19/24 (0,79 [0,60; 0,91]); McNemar b=5, c=1,
  p jednostronny 0,11 → NIEROZSTRZYGNIĘTE. Na wszystkich jednostkach (n=205) 0,62 vs 0,60 (p=0,37). Na potwierdzonych u dziecka 12/13 vs 12/13.
- A2 (blok dup względem szumu, K=5): 17 jednostek; zgodność znaku najlepszej kopii 11/17 = 0,65 [0,41; 0,83] → NIEROZSTRZYGNIĘTE.
  K=3: 15/23 = 0,65. Mediana ilorazu ze znakiem e_c/e_p przy K=5: 0,114 (best), kopia 0 −0,0019 (populacja A2: 17 jednostek bloku dup o małych efektach rodzica, mediana |e_p| 0,019 — nie ta sama co L2).
- A3 (licznik): L4 bez bliźniaka i L5 niewykonalne (n=0 / n=1), reszta ramion wykonalna — zgodnie z wynikiem.

## 3. Test zgodności wznowień (wymóg Astry, pkt 7) — PASS
Granice wznowień: 21.11 02:33 (crash po screen rodzica; screen dziecka wznowiony po warstwie 22), 21.11 09:00 (crash tuż po zapisie
raw add1 09:00:14), 22.11 13:24–14:00 (4× rc=1, błąd „raw: inna lista wariantów” → ANEKS_KOLEJNOSC), 20:48 (rc=1; pronoun_his
„sygnatura inna — od zera”), 21:33 (rc=3221225477; pronoun_his wznowiony po warstwie 55). `check_resume.py` dla 16 plików raw:
- wszystkie tablice per wiersz równej długości, nazwy wariantów unikalne, brak pozostawionych ck_*.pt, child_N.partial.json ≡ child_Qwen2.5_N.json;
- licznik `_rl` (wiersz×warstwa, przenoszony w checkpoincie) = oczekiwany przy dokładnie jednym przejściu każdej warstwy we wszystkich
  16 plikach (np. pronoun_his 88 434 = 88 434) → brak podwójnie liczonych warstw i luk po wznowieniu;
- klucze `measured` i baseline w child_Qwen2.5_N.json = nazwy slot/joint i średnia `base` z raw (8/8 zadań).
- 5/48 wierszy animal_sound to duplikaty (ten sam prompt, pos i neg) — identyczny wzór indeksów u rodzica (bez wznowień) → własność zbioru
  zadań, nie wznowienia; efektywnie 43 unikalne wiersze w tym zadaniu.
Ograniczenie testu: check_resume.py nie testuje przesiewów (scores_parentN wznowiony po warstwie 1 20.11 22:38; scores_childN po warstwie 22
21.11 05:00) — brak licznika `_rl`. Dowód pośredni (recenzja): każda warstwa w logu raz, −DLA zgodne z ablacją w warstwach ≥56 (znak 10/10
w sva_that i pronoun_his, r = 0,99 w L63 sva_that). Nie liczono modelu ponownie.
Uwaga przed Qwen3: kolejność kandydatów atlasu w run.py zależy od losowego haszowania przy starcie (przyczyna ANEKS_KOLEJNOSC i restartów „od zera”) — poprawka wymaga jawnego aneksu.

## 4. Interpretacja dla LINEAGE (ostrożnie)
- Rodzic dobrze wskazuje **kierunek** (L1 23/24) i **względną siłę w obrębie zadania** (L3 ρ≈0,68) neuronów-kopii u dziecka, ale
  tylko połowa potwierdzonych u rodzica przekracza próg potwierdzenia u dziecka (L2 0,50), a atlas rodzica odnajduje mniej niż
  połowę neuronów, które potwierdza przesiew dziecka (recall 0,41). Wśród 24 potwierdzonych u rodzica mediana e_c/e_p = 0,33
  (potwierdzeni u dziecka 0,57, niepotwierdzeni 0,08; przeliczenie recenzji) — przy stałym progu 0,25 logita część spada pod próg, zachowując znak
  i porządek. Dane twin wskazują raczej na **podział efektu między starą kopię a bliźniaka** (mediana (old+twin)/e_p = 0,67; 4 z 10 pominiętych
  neuronów C to bliźniaki) niż na kompensację; oba to hipotezy mechanizmu, nie wykazany mechanizm.
- „Rodzic wskazuje, który neuron”: tak w sensie precyzji ponad tło (H-N2: 12/21 vs 0/80 losowych), nie w sensie zastąpienia
  przesiewu dziecka (H-N1). Rodzic nie przewiduje nowych potwierdzeń u dziecka (0/45 w R1).
- Znak z linią bazową (A1): przewaga linii nad samym DLA dziecka (0,96 vs 0,79) jest kierunkowo dodatnia, ale nieistotna (p=0,11,
  6 par rozbieżnych). Nie wolno raportować L1 jako przewagi nad DLA.

## 5. Ograniczenia
Jedna para (Qwen2.5 14B→32B), 8 zadań, |C|=17; FAR |C|=4; blok dup nietestowalny (n=1); L4 z konstrukcji niewykonalne; animal_sound 43
unikalnych wierszy z 48; bieg miał 7 przerw (crash/RAM) i aneks kolejności wariantów — test wznowień PASS, ale skrypt testu napisany
po biegu; progi i reguły zamrożone, wielokrotność: 4 hipotezy główne na parę (2 pary × 4) bez korekty, werdykty progowe na CI 95%. Recenzja niezależna: zob. §6.

## 6. Recenzja niezależna
Fable, przeliczenie (23.11): CHANGES_REQUESTED wąsko (0 blocker, 1 high, 6 medium, 6 low); wszystkie liczby TEST odtworzone niezależnie, werdykty
bez zmian; high (populacja A2 w §4) i medium wprowadzone w tej wersji. `REVIEW_FABLE_WYNIK.md`.
