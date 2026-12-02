# ANEKS E0 — trzy analizy EKSPLORACYJNE do biegu starych par Qwen2.5-14B→32B (21.11.2026)

Etykieta: **EKSPLORACYJNE** (bez prerejestracji przed rodzicem; definicje zapisane po obejrzeniu danych rodzica
i struktury plików, ŚLEPO na wyniki ablacji dziecka). Źródło zadania: `docs/audyty_2026-11-21/FABLE_LINEAGE_STAN_I_PLAN_2026-11-21.md` (E0),
linia bazowa: `analysis/lineage_sign_baseline_20261121/` (B1 = proxy na innych neuronach; tu wersja bezpośrednia na kopiach).
Nie zmienia PREREG.md, PREREG_ANEKS_DUP.md, analyze.py, analyze_dup.py, run.py ani żadnego werdyktu zamrożonego.

Ślepota: autor NIE otwierał `run_Qwen2.5/raw_childN_*.npz`, `child_N.partial.json`, `child_atlas_candidates.json` ani wyników ablacji dziecka.
Czytane: `pred_Qwen2.5_N.json`, `pred_Qwen2.5_Ndup.json` (+ FROZEN_pred), `decision_N.json` (task_set=FULL), kształty kluczy
`scores_parentN.npz` i `scores_childN.npz` (tylko nazwy/kształty; wartości DLA dziecka NIE liczone). `scores_childN.npz` = przesiew DLA/CON
dziecka (pass 1, wiersze FIT) — dane wejściowe do atlasu dziecka, nie wynik ablacji; użycie go w A1 nie odsłania wyniku testu.

Konwencje: e_p = `eff_main` rodzica (efekt w eval_cls; bez kontrastu — ogólny); e_c = ten sam efekt kopii old u dziecka (`main_eff`);
DLA = średnia a·(w_down·(u_pos−u_neg)) po wierszach FIT (wszystkie klasy), więc predyktor znaku ablacji = **−sign(DLA)**.
Kopia „best” = kopia old o większym |e_c| (M8, jak L1). Jednostki: A∪S z `pred_N` + D z `pred_Ndup`; przy task_set=REDUCED tylko zadania REDUCED.
Brak pomiaru dowolnej kopii old (A1) lub kopii/joint (A2) → INCOMPLETE. Zera znaku (e_c = 0) pomijane.

## A1. Bezpośrednia linia bazowa znaku na samych kopiach
Predyktory znaku e_c kopii: (L) rodowód sign(e_p); (Dc) −sign(DLA dziecka) tej kopii; (Dp, opisowo) −sign(DLA rodzica).
Populacje: **P1 (główna)** = potwierdzeni u rodzica (`parent_confirmed`), A∪S∪D, kopia best, jedna wartość na jednostkę;
P1_A_S = P1 bez D (porównywalne z L1); P2 = kopia best potwierdzona u dziecka (`confirmed`, opisowo, podzbiór wybrany wynikiem);
P3 = wszystkie jednostki; per_copy = P1, każda kopia old osobno (kopie zależne, opisowo); zgodność Dp vs Dc (opisowo).
Miary: trafność każdego predyktora (k/n, Wilson 95%); McNemar dokładny na parach niezgodnych P1 (b: L trafia, Dc nie; c: odwrotnie).
Reguła (z góry): n_niezgodnych < 10 → NIEROZSTRZYGNIĘTE; b>c i p_jednostronne<0,05 → WSPARTE (EKSPL.) „rodowód lepszy od DLA dziecka”;
c>b i p<0,05 → WSPARTE (EKSPL.) „DLA dziecka lepsze”; inaczej NIEROZSTRZYGNIĘTE. Jeśli NIEROZSTRZYGNIĘTE i trafność Dc ≥ 0,9 —
nota: zgodność znaku rodzic→dziecko nie odróżnia dziedziczenia od własnego przesiewu dziecka (wtedy nagłówek LINEAGE nie może opierać się na znaku).
Ograniczenie: DLA bez podziału na klasy, e_c w eval_cls; DLA z FIT, ablacja na TEST.

## A2. Blok zduplikowany względem szumu (zamiast progu 0,25 logita)
Jednostki z warstw dup (A∪S z `dup_layer` + wszystkie D). Dobór po rodzicu: |e_p| ≥ K·parent_noise, **K=5 (główny)**, K=3 (wtórny).
Dla kopii 0, kopii 1, best i joint: zgodność znaku z e_p (Wilson); mediana e_c/e_p (wielkość ze znakiem);
odsetek |e_c| ≥ K·szum_dziecka, gdzie szum_dziecka = max po losowych neuronach tła tego zadania |efekt w eval_cls| (ta sama statystyka co parent_noise);
dla „any” = którakolwiek kopia; dodatkowo −sign(DLA dziecka) na kopii best (linia bazowa A1 w bloku dup).
Reguła (z góry, na zgodności znaku kopii best przy K=5): n<15 → NIEROZSTRZYGNIĘTE; trafność ≥0,8 i dolna Wilson >0,5 → WSPARTE (EKSPL.)
„znak w bloku dup przechodzi”; górna Wilson <0,8 → OBALONE (EKSPL.); inaczej NIEROZSTRZYGNIĘTE. K=3 raportowane tą samą regułą, bez werdyktu nadrzędnego.
Wybór best po |e_c| zawyża wielkość, nie znak; kopia 0 = wariant bez wyboru po wyniku.

## A3. Licznik wykonalności (tylko dane rodzica; policzone przed końcem biegu → `A3_feasibility_Qwen2.5.json`)
| ramię | n dostępne | wymagane | wykonalne |
|---|---|---|---|
| H-N1 |C| (atlas dziecka) | nieznane z rodzica | 8 | ? |
| L1 znak | 24 (górna granica) | 10 | tak |
| L2 PPV | 24 | 8 | tak |
| L3 stopniowanie | 81 (górna granica przed filtrem znaku) | 20 | tak |
| L4 bliźniak (z / bez) | 26 / 0 | 10 / 10 | NIE (z konstrukcji) |
| L5 joint | 1 | 10 | NIE |
| D-L2 / D-L1 | 1 / 1 | 8 / 10 | NIE (UNDETERMINED z góry) |
| ramię R (H-R1/H-R2) | brak pred_R | 5 | NIE (niewykonane) |
| A1 P1 | 24 jednostki | ≥10 par niezgodnych | jednostki tak; werdykt zależy od liczby niezgodnych |
| A2 K=5 / K=3 | 17 / 23 (górna granica) | 15 | tak (na granicy przy K=5) |

## Uruchomienie (PO zakończeniu biegu, gdy istnieje `child_Qwen2.5_N.json`)
`python analysis/old_pairs_annex_explo_20261121/annex_explo.py Qwen2.5` → `WYNIK_annex_Qwen2.5.json` (sha wejść w pliku; sprawdza sha prognoz z FROZEN_pred).
`--selftest` (syntetyczne: rodowód lepszy / oba idealne / DLA lepsze / dup przechodzi / dup odwrócony / n<15 / próg szumu K5 vs K3 / INCOMPLETE / REDUCED / Wilson / McNemar) — OK.
Następnie jedna niezależna recenzja z przeliczeniem (inna rodzina modeli niż autor).
