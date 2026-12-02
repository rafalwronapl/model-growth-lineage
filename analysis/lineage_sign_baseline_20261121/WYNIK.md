# WYNIK — linia bazowa znaku bez rodowodu (T-B) — **EKSPLORACYJNE**
Definicje (zapisane przed liczeniem): `DEFINICJE.md`. Skrypty: `baseline.py` -> `baseline.json`; `b1prime_i35.py` -> `b1prime_i35.json`/`b1prime.out`. 0 forwardów, 0 wag modeli.
Recenzja niezależna: **brak (do zlecenia)**.

## B0 — liczby artykułu odtworzone z result.json
- Qwen2.5 14B→32B: 15/15 trafień, znak 15/15 (Wilson 95%: 0,80–1,00).
- Qwen3 14B→32B: 17/18 trafień, znak 17/18 (0,74–0,99).
- Qwen3.5 9B→27B (odporna bramka): 10/13 trafień, znak 12/13 (0,67–0,99); pełna 13/17, znak 15/17.

## B1 — znak z DLA samego dziecka (−sign DLA) vs znak ablacji dziecka, własny przesiew dziecka
| para | wszyscy kandydaci DLA | |eff|>ctrl_max | confirmed |
|---|---|---|---|
| Qwen2.5-32B | 26/32 = 0,81 (0,65–0,91) | 26/29 = 0,90 (0,74–0,96) | 12/12 = 1,00 (0,76–1,00) |
| Qwen3-32B | 27/32 = 0,84 (0,68–0,93) | 24/28 = 0,86 (0,69–0,94) | 14/15 = 0,93 (0,70–0,99) |
| Qwen3.5-27B | brak (atlas 27B FAIL) | — | — |
B1' (DLA 27B dla dokładnie kopii I35): niemożliwe — `partial.pt` zatrzymany na pass1, warstwa 3; kopie leżą w L55–63.

## B2 — dominujący znak w zadaniu (LOO, z efektów dziecka, bez rodzica)
- zadaniowa większość: 8/15 = 0,53; 10/18 = 0,56; 4/13 = 0,31. Globalna większość: 0,67; 0,61; 0,62.
- Wniosek: znak NIE wynika z rozkładu znaków w zadaniu (mieszanka +/− w każdym zadaniu).

## Interpretacja
- Częstość dominującego znaku nie tłumaczy wyników (B2 ≈ 0,3–0,67 ≪ 0,94–1,0).
- Znak z DLA samego dziecka trafia znak ablacji w 0,81–0,90 (wszyscy / ponad kontrolą) i 0,93–1,00 (confirmed).
  Przedziały pokrywają się z 15/15 i 17/18 — przy tym n zgodności znaku kopii z rodzicem NIE da się odróżnić od tego,
  co dałby jeden przesiew DLA dziecka. Próg ≥0,9 z zadania: osiągnięty dla confirmed i na granicy (0,86–0,90) dla neuronów z efektem.
- Wniosek roboczy: „znak przechodzi na kopię” nie jest dowodem dziedziczenia ponad to, że w górnym bloku znak ablacji ≈ znak bezpośredniego wkładu,
  który dziecko liczy samo. Informacyjne pozostaje: że rodzic wskazuje KTÓRY neuron (kopie mają efekt, kontrole 0 trafień), kompensacja r≈0,96–0,97,
  niezachowanie wielkości, porównanie list (§3.2 przeglądu). Nagłówek LINEAGE warto przesunąć z „znak” na te elementy.

## Ograniczenia
- B1 to proxy: inne neurony (top-|DLA| dziecka na FIT, test na TEST), nie same kopie; DLA nie dzielone przez rms (znak bez wpływu).
- Bezpośrednia linia bazowa (a) wymaga pass1 DLA dziecka na warstwach kopii = forward dziecka (32B/27B, przesiew ~18–40 min… h wg cost: atlas32 1077 s dla Qwen2.5, 40434 s Qwen3) — nie wykonano.
- Wagi‑tylko (sign w_down·u) bez znaku aktywacji nie przewiduje znaku efektu; znak aktywacji wymaga forwardu — nie liczone.
- Małe n (12–32 na model), zależność w obrębie zadań; jedna rodzina (Qwen).
