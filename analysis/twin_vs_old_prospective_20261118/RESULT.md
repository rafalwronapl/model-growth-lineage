# Twin vs old — result

Primary: **REPLICATES_TEST_I_ONLY** {"n_u": 19, "rho_all": 0.7140350877192982, "p_all": 0.00039996000399960006, "n_u_A": 11, "rho_A": 0.3272727272727273, "verdict": "REPLICATES_TEST_I_ONLY", "rho_clean": 0.1666666666666667, "n_u_clean": 8, "rho_within_task": 0.7140350877192982, "p_within_task": 0.0301969803019698, "rho_one_per_neuron": 0.7234262125902993, "n_one_per_neuron": 18, "rho_down_secondary": 0.6561403508771929}

Descriptive: {"n_decided": 19, "twin": 3, "old": 16, "ties": 0, "majority_rate": 0.8421052631578947, "acc_dgate0": 16, "acc_dgate_m007": 17, "auc": 0.9583333333333334, "reference": "Test I: 11/15 at majority 0.60", "fake_sign_test": {"twin_better": 7, "twin_worse": 0, "p_one_sided": 0.0078125}, "additivity_R": {"verdict": "ADDITIVE", "n": 19, "median": 0.9999960013921929, "ci": [0.9999571927329596, 1.0068182870199274]}, "sum_vs_parent_Q": {"verdict": "INCONCLUSIVE", "n": 19, "median": 0.6606210541490769, "ci": [0.5059214623483439, 0.8194409092668915]}}


---

## Uzupełnienie po recenzji Fable (18.11, docs/audyty_2026-11-18/RECENZJA_FABLE_WYNIKI_BLIZNIAK_PRZODKOWIE.md)

Obliczenia i zgodność z PREREG: APPROVED. Interpretacja: CHANGES_REQUESTED — wdrożone poniżej.

**Werdykt główny (bez zmian): REPLICATES_TEST_I_ONLY.** Wzór z Testu I jest stabilny względem wierszy dla tych samych neuronów (grupa B: ρ_B = 0,95, n = 8); na nowych neuronach niepotwierdzony. Prognoza z wag bramki **nie została potwierdzona na nowych parach; test w grupie A nie rozstrzyga** (ρ_A = 0,32, p perm. jednostronne 0,17, CI 95% około −0,4 do 0,8; w grupie A 0/11 przejęć, w 8/11 |e_twin| < 0,025 — zawężony zakres). Jedyna nietrywialna prognoza TWIN w A (yesno L43N10074, Δg = +0,047) nie sprawdziła się (OLD, u = 0,12). **Grupa A bez pary flagowanej: ρ = 0,19 (n = 10).** Po usunięciu 3 par z przejęciem ρ(16) = 0,55.

**Spearman z obsługą remisów** (analyze.py nie obsługiwał remisów; attractor|L47N6875 i sva_was|L47N6875 mają ten sam Δg): ρ = **0,712 / 0,319 / 0,156** (wszystkie 19 / grupa A / clean) zamiast 0,714 / 0,327 / 0,167. **Werdykt bez zmian.** Predyktor wtórny (cos `down`): ρ = 0,65 na 19, 0,30 w A — wynik nie wyróżnia bramki względem `down`.

**Reguła opisowa częstości (PREREG):** OLD 16/19 ≥ 2/3 i TWIN 3/19 ≤ 1/5 → **OLD_DOMINATES**, wobec zamrożonej prognozy **MIXED — prognoza chybiona**.

**Częstość, nie trafność:** stara kopia niesie więcej w 16/19, w tym 11/11 nowych par. 16/19 = odsetek klasy większościowej (reguła „zawsze STARA” daje to samo), więc nie jest miarą trafności predyktora. AUC 0,958 pochodzi wyłącznie z 3 par TWIN, wszystkie z grupy B (emotion L38N4460, emotion L46N2970, sva_has L44N4140) — replikacja w próbie odkrycia; w grupie A AUC nieokreślone.

**Etykieta „przejęcie”** (§5 pkt 5: bliźniak niesie, u > 0,5, Q w przedziale): **2 pary, obie emotion z grupy B**; sva_has L44N4140 nie (Q = 0,50). Przejęcia A 0/11 vs B 3/8 (Fisher p = 0,058) — możliwa zależność od zadania, nie od grupy.

**Addytywność (R):** werdykt ADDITIVE poprawny, ale CI 0,99996–1,0068 pozornie ciasne: w 12/19 parach bliźniak ma efekt ≈ 0, więc R = 1 trywialnie (6 par w L63). Informacyjne 7 par (|e_old| i |e_twin| ≥ 0,05): R = 0,995; 0,999; 1,000; 1,007; 1,057; 1,19; 1,24 — **mediana 1,007**; obie pary yesno nadaddytywne o ~20%. Zakres: ta sama warstwa, ostatnie 10 warstw, ablacja zerowa.

**Fałszywe bliźniaki są niedopasowane** (fake_pool_size = 0 we wszystkich parach; odstęp cos bramki 0,07–0,65). Wolno: „bliźniak niesie efekt, którego nie mają najbliższe dostępne neurony nowej połowy (7 par vs 0/57, p = 0,008)”. Część w pełni prospektywna (clean): bliźniak niesie w 2/8 par, fałszywe 0/24.

**Q (suma kopii / rodzic):** wg reguły INCONCLUSIVE. Opisowo: **mediana 0,66 (0,51–0,82), suma kopii mniejsza od efektu rodzica w 14/19 par**; rozkład dwugarbny (5 par Q = 1,00–1,19, 14 par 0,26–0,82); porównanie międzymodelowe.

Ograniczenie: repozytorium bez commitów — zamrożenie opiera się na skrócie prediction.sha256 i czasach plików (predykcja 08:54:06, start 08:54:26).

### Tabela 19 par (grupa A = nowe, B = z Testu I)

| para | grupa | warstwa (stratum) | Δg | e_old | e_twin | cmp | prognoza | u | R | Q |
|---|---|---|---|---|---|---|---|---|---|---|
| attractor|L44N12747 | A | clean | -0.208 | -0.179 | -0.020 | OLD | OLD | 0.10 | 1.000 | 0.40 |
| attractor|L47N6875 | A | clean | -0.576 | +0.446 | -0.001 | OLD | OLD | -0.00 | 1.000 | 0.82 |
| emotion|L38N4460 | B | twin_seen | -0.105 | -0.187 | -0.643 | TWIN | OLD | 0.77 | 1.057 | 1.00 |
| emotion|L46N2970 | B | twin_seen | +0.050 | +0.092 | +1.967 | TWIN | TWIN | 0.96 | 0.999 | 1.19 |
| emotion|L47N8437 | B | twin_seen | -0.139 | +0.941 | +0.189 | OLD | OLD | 0.17 | 1.000 | 0.68 |
| gender_noun_pronoun|L40N1814 | B | twin_seen | -0.182 | -0.241 | -0.017 | OLD | OLD | 0.07 | 1.009 | 0.53 |
| gender_noun_pronoun|L47N8413 | B | twin_seen | -0.335 | +0.925 | +0.011 | OLD | OLD | 0.01 | 1.000 | 1.03 |
| reflexive|L46N3194 | A | twin_seen | -0.449 | +0.344 | -0.005 | OLD | OLD | -0.02 | 0.995 | 0.66 |
| sva_has|L44N4140 | B | twin_seen | -0.065 | -0.096 | -0.195 | TWIN | OLD | 0.67 | 1.007 | 0.50 |
| sva_has|L46N4580 | B | twin_seen | -0.171 | -0.122 | -0.016 | OLD | OLD | 0.11 | 1.006 | 0.51 |
| sva_has|L47N6806 | B | twin_seen | -0.370 | +0.285 | +0.017 | OLD | OLD | 0.06 | 1.000 | 0.69 |
| sva_was|L39N4757 | A | clean | -0.195 | -0.170 | +0.006 | OLD | OLD | -0.04 | 0.999 | 0.47 |
| sva_was|L44N11620 | A | twin_seen | -0.337 | +0.421 | +0.001 | OLD | OLD | 0.00 | 1.002 | 1.05 |
| sva_was|L45N2115 | A | clean | -0.119 | -0.394 | -0.186 | OLD | OLD | 0.32 | 0.995 | 0.61 |
| sva_was|L47N2456 | A | clean | -0.283 | +0.320 | -0.002 | OLD | OLD | -0.01 | 1.000 | 0.44 |
| sva_was|L47N6875 | A | clean | -0.576 | +0.473 | +0.011 | OLD | OLD | 0.02 | 1.000 | 1.01 |
| yesno|L43N10074 | A | twin_seen | +0.047 | -0.694 | -0.097 | OLD | TWIN | 0.12 | 1.243 | 0.53 |
| yesno|L43N7386 | A | clean | -0.298 | +0.393 | +0.024 | OLD | OLD | 0.06 | 1.034 | 0.74 |
| yesno|L46N8225 | A | clean | -0.420 | -0.527 | -0.084 | OLD | OLD | 0.14 | 1.194 | 0.26 |
