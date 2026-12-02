# PREREG v2 — prospektywny test przeniesienia atlasu i reguł rodowodu na 2 starych parach Qwen (19.11.2026)

Status: v2.1 po 2 rundach recenzji Fable (`REVIEW_FABLE.md`; runda 1: 8 high → zamknięte; runda 2: N1–N3 wdrożone z testami w selfteście, N4–N6 w tekście; dyspozycja §10).
Zamrożenie = `FROZEN.json` (sha tego pliku, `analyze.py`, `select.py`, `tasks_new.py`, `inventory.json`, czas) po ponownej recenzji
i **przed** powstaniem `analysis/atlas/heavy_1116/I35/result.json` oraz `Qwen3.5-27B_atlasI35.json` (H1); FROZEN zapisuje sha i mtime
plików I35, które już istnieją. Biegi: PO atlasie Qwen3.5-27B (docs/KOLEJKA.md). Skrypt biegu (`run.py`) powstaje później i musi być
zamrożony (sha w `FROZEN_run.json`, jedna recenzja) przed pierwszym przebiegiem rodzica; jego kontrakt jest w §4 i §8.

## 1. Cel i różnica względem atlas transfer v0
v0 (`analysis/atlas_transfer_full_20261118/`, `papers/ATLAS_TRANSFER_v0_20261118`): 2 pary, 8 zadań, |C| = 12/15, reguły odczytu
ustalone, gdy C były znane. Tu: (i) zadania nieużyte przez żaden artefakt 14B/32B tych par, (ii) prognozy zamrożone przed pierwszym
przebiegiem dziecka, (iii) cały przesiew rodzica + losowanie warstwowe, (iv) osobne hipotezy LINEAGE na tych samych neuronach.
Pary: Qwen2.5-14B → Qwen2.5-32B, Qwen3-14B → Qwen3-32B (wagi obecne 19.11: `models/Qwen2.5-*`, `models/Qwen3-14B` →
`interpretability-lab-models-c`, `models/Qwen3-32B` → `D:/interpretability-lab-models`).
Co wynik rozstrzyga poza tezą łączną: czy recall Qwen3 (0,87 w v0) powtarza się na nowych zadaniach; czy niski recall Qwen2.5 (0,25)
powtarza się (spodziewane przy K=4, por. ancestors/RESULT.md); oraz — na A∪S — czy zachowanie znaku/wielkości zależy od rodowodu.
Uwaga (H1): 6 z 8 zadań (sva_that, pronoun_his, truefalse, animal_sound, ioi, copy_seq) to zadania held-out I35 na parze
Qwen3.5 9B→27B (`plans/I35_tasks_2026-11-16.json`); neurony 14B/32B nietknięte. Po wyniku I35 te same 6 zadań będą miały 3 pary.

## 2. Inwentarz skażenia (`inventory.py` v2 → `inventory.json`, sha256 51dd39e4…c34f2567f; v1 w `inventory_v1.json`)
Skan 125 plików JSON (ścieżka nazywa model pary w analysis/ i data/, albo nazwa modelu gdziekolwiek w treści w `analysis/atlas/`,
`atlas_transfer_full_20261118/`, `data/paper_L/`). Wynik surowy (`task_use_raw`) ma 3 fałszywe trafienia rozstrzygnięte ręcznie
(`manual_false_positives`: HYGIENE.json = flagi baterii małych modeli; `heavy_1116/I35/prediction*.json` = para Qwen3.5); recenzent
niezależnie potwierdził skanem plików tekstowych, że żaden nie łączy modelu pary z nowym zadaniem.
Użyte zadania v3 (obie pary): pronoun_so, reflexive, yesno, capital, sva_was, gender_analogy, sentiment + 8 held-out testu I.
Nieużyte w obu parach: sva_that, sva_probably, sva_simple, pronoun_his, pronoun_said, truefalse, animal_sound, ioi, copy_seq,
letters, numbers, days, months, addition, greater_than. Neurony (tylko współrzędne ważne dla modelu: l < L, n < ff — M2):
Qwen2.5-14B 1365, -32B 2977, Qwen3-14B 785, -32B 991; zbiór per plik (współrzędne dziecka mieszczące się w kształcie rodzica mogą
zawyżać flagę `previously_measured` — kierunek bezpieczny). Ograniczenia: tylko JSON; nie .npz/.pt/.out/.txt/dzienniki.

## 3. Zadania (ramię N) — `tasks_new.py`, sucha próba `tasks_new_dry.json` (tokenizery 4 modeli, identyczne wiersze TEST)
| zadanie | typ | NEAR/FAR | kontrast | FIT/TEST | bloki TEST | klasy z ≥2 blokami i ≥8 wierszami |
|---|---|---|---|---|---|---|
| sva_that | składnia/zgodność | NEAR (sva_was) | sg/pl | 48/48 | 18 | 2/2 |
| pronoun_his | zgodność rodzaju | NEAR (pronoun_so) | female/male | 48/34 | 34 | 2/2 |
| truefalse | tak/nie, inna forma | NEAR (yesno) | true/false | 48/48 | 15 | 2/2 |
| cmp_num | tak/nie, liczby | NEAR (yesno: te same tokeny Yes/No — M3) | yes/no | 48/48 | 20 | 2/2 |
| animal_sound | fakty | FAR | brak | 48/48 | 12 | 2/10 |
| add1 | arytmetyka jednocyfrowa | FAR | lo/hi | 48/48 | 10 | 2/2 (lo 13 wierszy) |
| ioi | rozumowanie/IOI | FAR | brak | 48/48 | 10 | 0/10 |
| copy_seq | kopiowanie/indukcja | FAR | p3/p2 | 48/48 | 10 | 2/2 |
add1 v2 (H8): blok = nieuporządkowana para {a,b} (obie kolejności i 4 prefiksy w jednym bloku), 10 bloków TEST, lo 13 / hi 35.
addition/greater_than z v3 odpadają (' 7' = 2 tokeny w Qwen; `task_check.json`); days/months/numbers/letters: <48 wierszy FIT lub 3 bloki.
animal_sound: 4 wiersze bloku = ten sam prompt z różnymi neg; ioi: klasa = jedno imię — dlatego reguła wtórna (§7 H-N1r).
Okrojony wariant (4): sva_that, animal_sound, add1, copy_seq (1 NEAR + 3 FAR, 4 typy).
Wiersze: procedura `heavy_I_common.rows` (select_rows hash, battery 3, rng 11, PER_TASK 48), CONTRAST=`NEW_CONTRAST`; run.py
asertuje równość digestów TEST z `tasks_new_dry.json` w rodzicu i dziecku. Raport (M10, nie filtr): średni margines bazowy i
trafność (pos>neg) per zadanie i model; zadania z trafnością <0,6 u rodzica lub dziecka raportowane osobno, nie usuwane.

## 4. Protokół ramienia N (na parę; operator = zerowanie wejścia down_proj na ostatnim tokenie, `confirmed()` jak stream_atlas)
N1 rodzic: przebieg 1 (DLA + CON na FIT) dla wszystkich neuronów MLP; zapis `scores_parent_<pair>.npz` (pełne macierze).
N2 dobór: `select.py` (zamrożony; selftest OK) — A = top-4 |DLA| + top-4 CON (bez CON: tylko top-4 |DLA|), identycznie z
stream_atlas.py w.148–152; S = 4 kwartyle głębokości (q = ⌊4l/L⌋) × pasma rang przesiewu R1 s∈[5,64], R2 s∈[65,2048] × 2 neurony,
losowanie random.Random(sha256(f'{pair}|{task}|20261119')), pair dosłownie 'Qwen2.5' albo 'Qwen3' (Python 3.13, random.sample), puste komórki bez uzupełniania (liczności raportowane; „16/zadanie” to
maksimum — R1 w płytkich kwartylach może być puste); kontrole rodzica: 5 losowych na kwartyl (20/zadanie; N4: tyle co natywnie w atlasie, ale per kwartyl — różnica wobec wzoru: ctrl_max A z kontroli kwartyla, nie z warstwy-mediany), poza s ≤ 2048, z by_class.
Neurony z `inventory.json` NIE są wykluczane (zadania nowe); flaga `previously_measured`, raport podzbioru „nigdy niemierzone”.
N3 ablacja rodzica (TEST) A∪S∪kontrole → e_p, by_class, sign_agree. ctrl_max jednostki = max |efekt ogólny| kontroli jej kwartyla;
parent_noise = ta sama statystyka co eff_main liczona na kontrolach kwartyla (max po klasach |efekt klasy| gdy eval_cls istnieje,
inaczej |efekt ogólny|) — H5. eval_cls = klasa o maks. |efekcie| u rodzica; dla zadań bez kontrastu (animal_sound, ioi) eval_cls = None
(efekt ogólny).
N4 ZAMROŻENIE `pred_<pair>_N.json` + `FROZEN_pred_<pair>_N.json` (sha) przed pierwszym forwardem dziecka na nowych zadaniach.
Mapa (bez strojenia, jak Test I/I3; recenzja potwierdziła z config.json): Qwen2.5 l<16 → l; 16–31 → l i l+16 (dup); ≥32 → l+16;
bliźniak n+13824 (każdy n). Qwen3 l<8 → l; 8–31 → l i l+24 (dup); ≥32 → l+24; bliźniak n+17408 tylko dla n<8192.
Sloty: old (wszystkie kopie warstwy), twin (wtórny; w warstwie dup — tylko przy kopii 0, L3 recenzji). Prognoza dla każdej jednostki
A∪S: status dziecka = status rodzica; znak = znak e_p w eval_cls.
N5 dziecko: (a) niezależny atlas dziecka K=4 (stream_atlas, ctrl_max natywny) na tych samych wierszach → C (i C_robust wg reguły
wtórnej); (b) ablacja slotów old A∪S, twin dla A, oraz `joint` = łączne zerowanie obu kopii dla jednostek w warstwach dup (L5);
(c) 10 losowych neuronów/zadanie w warstwach slotów (poza A∪S) → tło H-N2 i ctrl_max pomiarów (b): ctrl_max = max |efekt ogólny|
losowych tego zadania (jak B0); dla samych neuronów tła ctrl_max LOO (bez siebie) — wariant główny.
Kontrakt run.py (warunki recenzji R2.3): (1) importuje `select.select` i `analyze.confirmed` (bez kopii reguł); (2) `FROZEN_run.json`
przed przebiegiem 1 rodzica obejmuje też budowę `pred` (eval_cls, eff_main, parent_noise, parent_confirmed_robust, sloty, joint) i
`select_r()` ramienia R (N6); (3) test równoważności poniżej zapisany jako plik wyniku z sha. M11/M12: wariant dołącza w warstwie swojego neuronu (nie od najwcześniejszego kandydata) — test na Qwen2.5-0.5B
(zgodność efektów z wersją „od najwcześniejszej warstwy” do 1e-4) przed zamrożeniem run.py; checkpoint po każdej warstwie; BelowNormal.

## 5. Ramię R (neurony z rang przodków; tylko Qwen2.5, stare zadania held-out testu I)
Tekst reguły zapisany 19.11 przed `ancestor_ranks/result.json` (czekacz aktywny od 06:38; sha tej sekcji v2 w `PRE_RANKS_R_RULE.json`
z czasem zapisu — M6; ostateczne zamrożenie w FROZEN.json).
- Warunek: result.json istnieje, `control_ok == true`; inaczej ramię R NIEWYKONANE.
- Z `scores.npz`: na każde z 8 zadań s = min(ranga |DLA|, ranga CON) (CON brak dla color/language/antonym → tylko DLA).
- Wybór: s ∈ [5, 32], kolejno po s, potem |DLA| malejąco; wyklucz (i) 52 kandydatów atlasu 14B, (ii) 7 przodków, (iii) neurony,
  których slot old lub twin w 32B jest w `inventory.json` dla Qwen2.5-32B; maks. 12/zadanie (w praktyce s ≈ 5–11 — L4).
- Rodzic: ablacja na wierszach TEST testu I (wiersze znane, neurony nowe), kontrole jak N3; zamrożenie `pred_Qwen2.5_R.json`;
  dziecko: sloty old + twin + joint (dup).
- H-R3 USUNIĘTE (H2: wykluczenie (iii) usuwa przodków wszystkich 9 pominięć — zero z konstrukcji). Opisowo (bez ablacji): ile z 9
  pominięć ma przodka (old/twin) z s ≤ 32 — to pytanie ancestor_ranks, raportowane tam.
- Qwen3: brak rang; R3 tylko po osobnej decyzji C.

## 6. Formaty (`analyze.py` waliduje schemat i sha — L6)
pred: {pair, arm, sha256, units:[{task, parent_neuron, stratum A|S|R, rank_band A|R1|R2|R, eff, eff_main, by_class, eval_cls,
parent_ctrl_max, parent_noise, parent_confirmed, has_twin, dup_layer, previously_measured, near_far, child_slots:[{neuron, slot, dup_index}]}]};
child: {measured:{'task|LxNy': rec, 'task|joint|<parent_neuron>': rec}, atlas_C, atlas_C_robust, random:[rec], baseline}.
Brak pomiaru któregokolwiek slotu/joint → werdykt INCOMPLETE (H7). child.task_set = FULL|REDUCED (z logu decyzji); przy REDUCED
analyze.py zawęża units i C do REDUCED przed walidacją (N1). Sha prognoz = sha256(json.dumps(units, sort_keys=True, ensure_ascii=False))
liczone przez analyze.py i porównywane z FROZEN_pred (N3). Pole parent_confirmed_robust = confirmed_robust u rodzica (N2).

## 7. Hipotezy, progi, werdykty (`analyze.py` v2; progi stałe)
ATLAS, ramię N, per para:
- H-N1 (główna). Te same miary i progi co PREREG_qwen35, z jawnymi różnicami (M4): (a) = wszystkie kopie warstwy slotu old
  (jak v0 tych par), (b) = (a) + twin; ctrl_max dziecka zdefiniowany w N5. recall = |P∩C|/|C|; precyzja = odsetek P z confirmed();
  znak (eval_cls) na zmierzonych P; CI Clopper–Pearson. TRANSFER_REPRODUCES_SCREEN: recall ≥0,8 i precyzja ≥0,6 i znak ≥0,9,
  |C| ≥8; NOT_REPRODUCED: recall <0,5 lub znak <0,9 lub precyzja <0,3 (domknięcie luki wzoru — H7); PARTIAL: pozostałe; UNDETERMINED: |C|<8.
  Wtórnie: znak na P potwierdzonych u dziecka (odróżnia odwrócenie znaku od zaniku).
- H-N1r (wtórna, H8): to samo z regułą odporną (gałąź klasowa tylko dla klas z ≥2 blokami i ≥8 wierszami TEST) dla P (parent_confirmed_robust),
  pomiaru dziecka i C (atlas_C_robust, wymagane).
- H-N2: precyzja P(a) > tło losowe (Fisher jednostronny p<0,01).
- Raporty (M5, zakodowane): NEAR vs FAR, „nigdy niemierzone”, stabilność progu 0,25/0,35/0,45/0,55, per zadanie.
- Teza łączna „atlas rodzica zastępuje przesiew dziecka na nowych zadaniach” tylko gdy H-N1 = TRANSFER w OBU parach.
LINEAGE, A∪S, jedna wartość na (zadanie, neuron rodzica): kopia old o większym |e_c| (M8); status dziecka = którakolwiek kopia (M7):
- L1 znak: zgodność znaku w eval_cls wśród potwierdzonych rodzica ≥0,9 (n ≥10).
- L2 status (M7): PPV = odsetek potwierdzonych rodzica potwierdzonych u dziecka; SUPPORTED: PPV ≥0,6 i dolna CI >0,3 (n ≥8);
  opisowo: PPV dla kopii 0 i odsetek nowych potwierdzeń u dziecka wśród niepotwierdzonych rodzica w paśmie R1 (CI). (κ/NPV usunięte.)
- L3 stopniowanie (H4, H5): jednostki z |eff_main| ≥3·parent_noise i zgodnym znakiem; Spearman |e_p| vs |e_c| W OBRĘBIE zadania
  (zadania z ≥4 jednostkami), średnia ważona n; CI bootstrap klastrowy po neuronach rodzica (2000). SUPPORTED: dolna CI >0,3
  (n ≥20); NOT_SUPPORTED: górna <0,5 lub ρ<0,3; inaczej INCONCLUSIVE. Selftest: przy samym znaku bez stopniowania SUPPORTED 0/10.
- L4 bliźniak (EKSPLORACYJNE, M8/M9): tylko warstwy pojedyncze; ratio = e_c/e_p (|e_p| ≥0,1 i ≥3·parent_noise); mediana bez bliźniaka
  > z bliźniakiem, MW jednostronny p<0,05, ≥10/grupę; w Qwen2.5 każdy n ma bliźniaka → UNDETERMINED z konstrukcji.
- L5 duplikacja (EKSPLORACYJNE, H6): w obrębie jednostki, warstwy dup: |efekt joint| > max |efekt pojedynczej kopii|; test znaków
  jednostronny p<0,05 (≥10 par niezerowych). Porównanie między grupami (pojedyncze vs dup, średnia kopii) tylko opisowo.
R (Qwen2.5): H-R1 = PPV w R ≥0,6 (n ≥5); H-R2 = L1 na R.
Wielokrotność: H-N1 i L1–L3 to hipotezy główne (2 pary × 4); L4/L5 eksploracyjne niezależnie od wyniku.

## 8. Moc i koszt
Kalibracja (recenzja przeliczyła): 0,031 s na wiersz×warstwę (14B, ancestors), 0,068 (32B, Test I; przyjmujemy 0,10 ostrożnie);
Qwen3 ×1,5. Wariant dołącza w swojej warstwie (kontrakt run.py); średnia liczba pozostałych warstw ≈ połowa modelu dla S, mniej dla A.
| wariant | rodzic (warianty) | dziecko (warianty) | Qwen2.5 | Qwen3 |
|---|---|---|---|---|
| pełny 8 zadań | ≤8×(8+16+20)=352 | ≈104 atlas + ≈250 old + ≈60 twin + ≈60 joint + 80 tło ≈550 | ≈5 h + ≈21 h ≈26 h | ≈39 h |
| okrojony 4 | ≤176 | ≈275 | ≈13 h | ≈19 h |
| R (Qwen2.5) | ≤96+40 | ≤220 | ≈7 h | — |
Gdyby run.py nie spełnił kontraktu (warianty od najwcześniejszej warstwy): dziecko ≈43 h (Qwen2.5) / ≈64 h (Qwen3) — wtedy tylko okrojony.
Czas ścienny dłuższy (BelowNormal, czekanie na RAM, równoległe biegi).
Reguła wykonawcza (M12): po 8 warstwach dziecka prognoza = zmierzony czas na wiersz×warstwę × znana liczba pozostałych wiersz×warstw; jeśli >1,5× tabeli → przed kolejną
warstwą przejście na zestaw REDUCED (decyzja w logu); wyniki zadań usuniętych nie są analizowane.
Moc (`power.json`): H-N1 P(recall_obs ≥0,8): prawdziwy 0,9 → 0,81 (|C|=8), 0,90 (12), 0,93 (16); prawdziwy 0,8 → 0,50–0,59;
0,7 → 0,24–0,26. Okrojony (|C| ≈6–8) — realne ryzyko UNDETERMINED. L3 v2 (symulacja recenzenta na lineage(), 8 zadań): ρ=0,7 → SUPPORTED 10% / 35% / 93% przy 4 / 6 / 10 jednostkach na zadanie;
ρ=0,5 → 3% / 10% (6 / 10). Jednostek ponad szumem ze zgodnym znakiem będzie realnie kilka na zadanie → L3 najpewniej INCONCLUSIVE;
INCONCLUSIVE NIE oznacza braku stopniowania. power.json dotyczy starej statystyki L3 i starego testu L4/L5 (MW p<0,10) — nieaktualny
dla L4/L5 v2 (eksploracyjne). Rodzic +60 wariantów kontroli (N4) ≈ +1–1,5 h na 14B.

## 9. Czego nie twierdzimy
Ekran K=4 ≠ wszystkie funkcje; dwie pary jednej rodziny; operator = zerowanie na ostatnim tokenie; brak twierdzeń o koszcie;
ramię R nie jest prospektywne względem C; zadania NEAR słabiej prospektywne (kandydaci mogą być znanymi neuronami wyjścia).

## 10. Dyspozycja uwag recenzji (REVIEW_FABLE.md)
H1 §1/§2 + warunek zamrożenia przed I35/27B; H2 §5 (H-R3 usunięte); H3 `select.py` + selftest, kontrakt run.py, FROZEN_run; H4/H5 L3
w obrębie zadania + parent_noise; H6 L5 wewnątrzjednostkowy (joint); H7 INCOMPLETE + precyzja<0,3; H8 add1 v2 + H-N1r.
M1/M2 inventory v2; M3 cmp_num NEAR; M4 różnice nazwane; M5 raporty w analyze.py; M6 PRE_RANKS_R_RULE.json; M7 L2 → PPV; M8 jedna
wartość na neuron, L4/L5 eksploracyjne; M9 L4 tylko warstwy pojedyncze; M10 margines bazowy raportowany; M11/M12 §8; M13 §9.
Runda 2: N1 task_set/REDUCED, N2 parent_confirmed_robust + atlas_C_robust, N3 sha z units (wszystkie z testami w selftest);
N4 5 kontroli/kwartyl; N5 moc L3 v2; N6 select_r w FROZEN_run; drobne: branch_class_only usunięte, LOO tła, etykiety par, reguła czasu.
L1–L7: dzienniki tekstowe w ograniczeniach §2; L2 assert eval_cls; L3 twin przy kopii 0; L4 §5; L5 przyjęte; L6/L7 w analyze.py.
