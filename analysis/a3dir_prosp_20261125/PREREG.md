# PREREG A3-DIR — czy kopia zachowuje współczynnik kompensacji lepiej niż neurony spoza rodowodu dopasowane kierunkiem zapisu? (25.11.2026)

Status: projekt do zamrożenia. Obowiązuje dopiero po recenzji i po zapisaniu `FROZEN.json` (sha tego pliku i kodu `a3dir.py`).

## Pytanie
W LINEAGE v5 (rozdz. 5) r = 1 − d/a kopii zgadza się z r rodzica: A3 dla Qwen2.5, prerejestrowane A3Q3 dla Qwen3.
Wskazane w kompendium ryzyko (Ograniczenia, pkt 6): podobne r może wynikać z **kierunku zapisu i dalszej sieci**, a nie z rodowodu.
Na danych istniejących test był niewykonalny (`analysis/atlas/heavy_1110/A3_dirctrl_explore/WYNIK.md`): tamtejsze kontrole mają |cos| ≈ 0,01, a dopasowane pod względem DLA były tylko 4 komórki.

## Hipotezy
- H_rodowód: |r_kopia − r_rodzic| < |r_partner − r_rodzic|, czyli Δ > 0.
- H_kierunek: partnerzy dopasowani kierunkiem zapisu, normą, a i znakiem są równie blisko r rodzica, czyli Δ ≈ 0 lub Δ < 0.

## Dane i komórki (nowe pomiary)
- Pary pochodzą z zamrożonych list, sprawdzanych sha. Nie ma doboru po wyniku A3.
  - Qwen2.5-14B→32B: `analysis/atlas/lineage/COMP_PAIRS_FROZEN.json`, 51 par.
  - Qwen3-14B→32B: 15 par z `A3_qwen3/result.json['pairs']`.
- **Nowe komórki:** świeże zestawy promptów paper_gen z seed = 23 (A3 używało seed = 11), 60 na klasę.
  Komórka to para × klasa. Włączenie: |a_rodzic| ≥ 0,3 i |a_kopia| ≥ 0,3 na świeżych promptach, jak w A3.
  Wariant wtórny: włączenie tylko po rodzicu.
  - Pula szablonów jest skończona: w smoke'u (capital) 38% tekstów seed 23 występuje też w seed 11. Wynik raportuje nakładanie się dla każdego zadania.
  - Zastrzeżenie: neurony w dużej mierze pokrywają się z A3. Nowe są prompty i pomiar, nie neurony.
    Test sprawdza kontrolę, a nie nową populację neuronów.
- Pomiar korzysta z niezmienionej maszynerii `atlas.decomp_pron` (base pass, dokładna ablacja ostatniego tokenu).
  d = d_full, a = człon bezpośredni z zamrożonym mianownikiem. Wagi czytane są bez mmap (`atlas.nommap_e3.install(force=True)`).

## Partnerzy (zamrożona reguła, wybór PRZED jakąkolwiek ablacją w dziecku)
- Pula: wszystkie neurony warstwy kopii w dziecku. Wyłączone są:
  - sama kopia;
  - jej bliźniak (Qwen2.5: z listy, n + 13824; Qwen3: mapa bliźniaków nie jest deterministyczna, np. L38N8481→L62N20961, więc wyłączony jest **cały nowy blok 17408–25599**);
  - każda kopia lub bliźniak dowolnej zamrożonej pary w tej warstwie.
- Najpierw kierunek: dopuszczalny partner należy do **64 neuronów puli o najwyższym cos(w_j, w_kopia)**. To stała projektowa, nie próg decyzji. W smoke'u bez tego kroku dopasowanie po a zdominowało i cos wyszedł ≈ 0,05.
- Dopuszczalny partner ma ponadto znak a_j zgodny ze znakiem a_kopii dla danej klasy.
  a_j liczone jest dokładnie z cache base passu, bez forwardu: −act_j · (w_j · (g ⊙ Δu)) / √(var + ε).
- Odległość: |ln(|a_j|/|a_kopia|)| + |ln(‖w_j‖/‖w_kopia‖)| + (1 − cos(w_j, w_kopia)). Na komórkę bierze się **K = 3 najbliższych**.
- d partnerów mierzy się tak samo jak d kopii: ta sama grupa warstwy, te same prompty.
- Raportowana jest uzyskana równowaga: mediana cos, |ln a-ratio| i ilorazu norm oraz liczba komórek bez partnera.
  Jeśli w warstwie nie ma neuronu o wysokim cos, wynik dotyczy partnerów „najbliższych możliwych”. To zostanie powiedziane wprost.

## Wykonalność dopasowania kierunku (sprawdzone na wagach, 0 forwardów: `cos_feasibility.py`, `cos_feasibility.json`)
- W warstwie kopii, po wyłączeniu rodowodu, najwyższy cos(w_j, w_kopia) ma medianę po kopiach: top1 = 0,19 (Qwen2.5) i 0,25 (Qwen3), top3 = 0,12 / 0,12, a 64. neuron 0,04.
- Dla porównania cos(kopia, rodzic) wynosi 0,73 / 0,84.
- **Partner o kierunku tak bliskim jak kopia w tej samej warstwie nie istnieje.** Test porównuje kopię z najbliższymi dostępnymi kierunkami.
- Dlatego dochodzi analiza wtórna „dawka”: Spearman |r_k − r_rodzic| względem cos_k wśród partnerów.
  Jeśli bliższy kierunek daje bliższe r, H_kierunek zyskuje, nawet przy COPY_CLOSER.
  Przy COPY_CLOSER wniosek brzmi: „kopia bije neurony o cos ≤ ~0,25, dopasowane pod względem normy, DLA i znaku”, a nie „kopia bije kierunek”.

## Statystyka i rozstrzygnięcie (zasada C: bez arbitralnych progów)
- Na każdą włączoną komórkę: Δ = średnia_k |r_k − r_rodzic| − |r_kopia − r_rodzic|.
- Analiza główna łączy obie rodziny. Liczy się średnią Δ z 95% CI z bootstrapu klastrowego po neuronach-rodzicach, warstwowanego rodziną (10 000 losowań, seed 0).
- Rozstrzygnięcie wynika wyłącznie z położenia CI względem 0:
  - CI_low > 0 → **COPY_CLOSER**: rodowód wnosi coś ponad kierunek zapisu;
  - CI_high < 0 → **PARTNERS_CLOSER**;
  - w pozostałych przypadkach → **NIEROZSTRZYGNIĘTE**, z podaniem CI. Szerokość CI pokazuje, jak duży efekt można wykluczyć.
- Raportowane obok, bez wpływu na werdykt:
  - mediana Δ z CI;
  - udział Δ > 0;
  - wynik każdej rodziny osobno;
  - wariant bez warstwy 63 (zgodność w ostatniej warstwie jest mechaniczna);
  - wariant z włączeniem tylko po rodzicu;
  - SE r na komórkę (bootstrap po blokach);
  - wariant doradczy z partnerami |a_k| ≥ 0,3, bo szum r przy małym |a| sprzyja COPY_CLOSER (recenzja R6);
  - Spearman dawki łączy zależnych partnerów, więc jest tylko opisowy (R5).
- Każda jednostka biegnie w osobnym podprocesie, żeby RAM wracał (R2). Pilot czasu (`pilot_gate`) wymaga decyzji C przy wpięciu (R10).
- Interpretacja przy COPY_CLOSER: kopia zachowuje r lepiej niż neurony o podobnym kierunku, normie, DLA i znaku.
  To wciąż nie wyklucza innych cech współdzielonych przez kopię i rodzica, np. aktywacji z wejścia, która też jest odziedziczona.
  Przy NIEROZSTRZYGNIĘTE lub PARTNERS_CLOSER teza o dziedziczeniu r w artykule zostaje osłabiona do „podobna kompensacja przy podobnym kierunku zapisu”.

## Odstępstwa i bezpieczeństwo
- Nic się nie pobiera, modele są lokalne.
- Jednostki (rodzina × zadanie × rola) zapisują wynik atomowo do `units/*.json` i są wznawialne.
- Cache usuwa się po każdej jednostce.
- Priorytet BelowNormal, 3 wątki.
- Kod: `a3dir.py`. `--selftest` dotyczy funkcji czystych. `--smoke` to mały bieg na Qwen2.5-0.5B: rodzic = dziecko, więc D_kopia musi wynosić 0, a a przy wyborze musi równać się zmierzonemu a.

## Koszt (szacunek z czasów A3/A3Q3)
- Qwen2.5: 6 zadań × (14B ok. 10 min + 32B ok. 20 min). Dochodzi ok. 3 partnerów na komórkę, ale jedna ablacja na neuron zamiast 14 wariantów.
- Qwen3: 2 zadania; w A3Q3 trwało to 2,7 h.
- **Łącznie ok. 5–7 h CPU.** RAM: szczyt ok. 10–12 GiB przy 32B (strumień warstw plus cache KV i aktywacji). Dysk: < 1 GB tymczasowo.
