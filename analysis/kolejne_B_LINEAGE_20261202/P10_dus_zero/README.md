# P10 — punkt zerowy tuż po DUS (Qwen2.5-0.5B 24 -> 36)

Protokół: `../PLAN.md`, sekcja P10. Recenzja przed biegiem: `RECENZJA_FABLE_P10.md` (APPROVE_WITH_FIXES).
Status: **kod + selftest po poprawkach H1/H2/H3/M2–M6 i N1/M7/L8 (re-recenzja); `--freeze`, etap 0 i 1 NIEURUCHOMIONE**.
Zmiany bramki względem pierwotnego PLAN: `../PLAN.md`, P10, Aneks A1 (2026-12-02).

## Kolejność
1. `python run_p10.py --selftest` — mini-Qwen2 FP32, ~1,5 min przy 2 wątkach: DUS bitowo, sham = 0, parytet KV vs pełny forward
   (także równa dawka), sprawdzenie ostatniej warstwy, aktywacja clone_1 = rodzic, atrybucja (porcje = całość, vs różnica skończona),
   wybór + kontrola dopasowana, bramka (min n, etykieta odwrócona), wznowienie + STOP, limit pauzy RAM, krok treningu + stan wznowienia,
   integracja etapu 0 + checkpoint 0.
2. `python run_p10.py --freeze` — tylko rodzic (blokada budowy dziecka; odmowa, gdy tag już istnieje), ~15–20 min -> `FROZEN_P10.json` (+ `units_freeze/`).
3. `git commit` FROZEN_P10.json + run_p10.py + PLAN.md + README.md, `git tag freeze/p10-dus-zero/20261202`.
   Bez tagu zgodnego z FROZEN (porównanie `pairs_sha256` przez `git show TAG:...`) wynik etapu 0 dostaje etykietę EKSPLORACYJNE.
4. `python run_p10.py run --stage 0` — ~35–45 min (≈ 760 wariantów dziecka: 8 na parę + 3 × 10 losowych par na (zadanie, L), po ~1,4–2 s; ≈ 240 wariantów rodzica po ~1 s; przygotowanie prefiksów ~3 min; strata LM ~5 min; ładowanie/sprawdzenia ~3 min; sprawdzić ETA w logu po pierwszych 20 jednostkach); wymaga ≥ 3,5 GiB wolnego RAM na starcie (inaczej kod 5)
   -> `units_stage0/`, `checks_stage0.json`, `WYNIK_P10_stage0.json`.
5. (warunkowo) `python run_p10.py run --stage 1 --pilot-steps 5` -> `eta_stage1.json`; pełny `run --stage 1` tylko przy verdict=OK
   i werdykcie etapu 0 ∈ {ASYMETRIA_NIEOBECNA_W_KROKU_0, ASYMETRIA_ODWROTNA_CLONE1} (inaczej `--force-stage1` po decyzji C).

Operacyjnie: 3 wątki (`P10_THREADS`), BelowNormal, jedna jednostka = jeden plik JSON zapisany atomowo (wariant ablacji / baza zadania /
batch LM), log `i/N, %, ETA` w `p10.log`, plik `STOP` = czyste zatrzymanie (kod 4), wznowienie z zapisanych jednostek,
pauza przy wolnym RAM < 1 GiB najwyżej 30 min, potem kod 5 z wpisem w logu.

## Twarda bramka (etap 0)
Wśród par aktywnych w dziecku (`classify_pair` z midblock):
- < 10 aktywnych -> NIEROZSTRZYGNIĘTE (za mało aktywnych par);
- ≥ 70% jednostronnych: < 5 jednostronnych -> NIEROZSTRZYGNIĘTE; ≥ 80% z nich clone_2 -> ASYMETRIA_OBECNA_PRZY_INICJALIZACJI;
  ≥ 80% z nich clone_1 -> ASYMETRIA_ODWROTNA_CLONE1; inaczej NIEROZSTRZYGNIĘTE (kierunek mieszany);
- ≤ 30% jednostronnych -> ASYMETRIA_NIEOBECNA_W_KROKU_0; pomiędzy -> NIEROZSTRZYGNIĘTE.
Etykiety zawierają zakres „w tym modelu (Qwen2.5-0.5B 24->36)”.

Progi tau dokładnie jak midblock `analyze()`: na parę 4 kontrole pojedyncze {dopasowana w clone_1, losowa w clone_1, dopasowana w clone_2,
losowa w clone_2} i 1 łączna (dopasowana w obu), tau = max(0,02; p95|d|) w klasie docelowej.
Kontrola dopasowana (N1; zamrożona w `--freeze`, tylko dane rodzica, bez efektów ablacji): reguła midblock (`run_midblock_yi.py:706-748`)
— ten sam L, argmin |log(|a|_j/|a|_n)| + |log(‖w_down_j‖/‖w_down_n‖)|, |a| = średnie |a| ostatniej pozycji na PRED rodzica (przebieg
bazowy), ‖w_down_j‖ = norma kolumny. Wykluczeni: kandydaci top-20 wszystkich zadań, cele, losowe neurony weryfikacji, wcześniej wybrane
kontrole tej warstwy. Różnica wobec midblock: tam dobór w dziecku w trakcie biegu (na TEST), tu w rodzicu na PRED, z góry.
Kontrola losowa pary = k-ty z 10 losowych indeksów (zadanie, L); ta sama wartość r w obu klonach.

## Zapis w jednostkach i sprawdzenia
- Każda jednostka: d na wiersz, marginesy bazowe, aktywacja edytowanych neuronów w przebiegu bazowym (`act_base`) i tuż przed edycją
  w wariancie (`act_pre`, np. clone_2 po ablacji clone_1 w joint). Osobne jednostki `base|{parent,grown}|zadanie`.
- Twarde: aktywacja clone_1 w dziecku = aktywacja rodzica (|Δ| ≤ 1e-6 × max(1, |a_rodzic|)) dla celów i kontroli, sprawdzane po każdej jednostce clone_1 (pierwsza błędna zatrzymuje bieg) i ponownie na końcu; na prawdziwym modelu, przed pomiarem,
  parytet Engine (KV) vs pełny forward HF (4 wiersze, baza + ablacja; tol 1e-4 × skala) i dowód, że wykonała się ostatnia warstwa
  (24. w rodzicu, 36. w dziecku) -> `checks_stage0.json`.

## Analizy doradcze (poza bramką)
- **Równa dawka:** w clone_1 i clone_2 odejmujemy tę samą wartość a_rodzic (na wiersz) od współrzędnej SwiGLU, czyli ten sam wektor
  δ = a·w_down w kroku 0; d_dose_c2 − d_dose_c1 = różnica samej drogi w dół. Do tego a_clone2/a_clone1 i wzmocnienia g = d/a.
- **Ważność dziecka:** dokładność zadań (m > 0) i znak średniego marginesu w klasie, rodzic vs dziecko, strata LM; zadanie z dokładnością
  dziecka ≤ 0,55 = rozpad, bramka podana też bez takich zadań.
- **Szum:** |d| losowych par klonów w clone_2 vs clone_1 (czy późniejsza pozycja jest ogólnie silniejsza).
- **Wrażliwość:** werdykt przy tau = 0,05 i 0,075.

## Pozostałe decyzje wypełniające luki PLAN.md
- Ablacja i atrybucja na ostatniej pozycji (jak LINEAGE/midblock); neuron = współrzędna iloczynu SwiGLU na wejściu down_proj.
- FIT = zbiór `SEL` z `e3_tasks.build_rows` (SEL/PRED/TEST po blokach, cap = 48 jak midblock). Atrybucja w porcjach ≤ 16 wierszy.
- Wynik kandydata = max po klasach |średnia_FIT(a·∂m/∂a)|; klasa docelowa = argmax; zweryfikowane wg |d_PRED|; (L, n) celów i kontroli
  dopasowanych unikalne między zadaniami. Cache atrybucji kluczowany sumą parametrów wyboru.
- Rodzic mierzony też na TEST (cel, kontrola dopasowana, losowe) — opisowo.
- Strata LM: wikitext-103 *test* z `data/b2/corpus.jsonl`, kolejność sha256(id), konkatenacja z EOS, 32 okna × 256 tok.
- Etap 1, dane: brak lokalnego wikitext-103 *train*; domyślnie pula = corpus.jsonl bez wikitext/test (wikitext val + C4 val + Pile-10k,
  ~1,7 mln tok., ≈ 1 epoka na 400 kroków); `--train-sources wikitext` = sama walidacja wikitext. Rozłączność id sprawdzana assertem.
- Etap 1, krok 0 = jednostki dziecka z etapu 0. Stan wznowienia (jeden nadpisywany `stage1/resume_state.pt`, ~2,2 GB, gdy > 8 GiB dysku)
  co 25 kroków albo co 15 min; przy wznowieniu `train_loss.jsonl` przycinany do kroku stanu. Adafactor(scale_parameter=False,
  relative_step=False), bez dodatkowego clip_grad_norm. W etapie 1 równa dawka to ta sama wartość skalarna (w_down klonów się rozchodzą).
- FP32; dziecko budowane w miejscu z rodzica po pomiarach rodzica; deepcopy kopii, `layer_idx`, `config.num_hidden_layers`, `config.layer_types`.
- `--smoke` 06:19 uruchomił dziecko na TEST num_close (tylko czasy i średni margines bazowy; odnotowane w wyniku). Smoke teraz na SEL.
- Nie wdrożone z recenzji (niskie): L6 — brak tagu daje etykietę EKSPLORACYJNE zamiast odmowy startu; pole `commit` w FROZEN uzupełnia się następnym commitem.
