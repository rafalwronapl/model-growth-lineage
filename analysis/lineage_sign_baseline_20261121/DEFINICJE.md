# Linia bazowa znaku „bez rodowodu” dla LINEAGE (T-B z FABLE_PRZEGLAD_PROGRAMU_2026-11-21 §3.2/§5)

Etykieta: **EKSPLORACYJNE** (retrospektywne, bez prerejestracji; definicje zapisane przed policzeniem,
po obejrzeniu wyłącznie struktury plików i tabel wyników z RESULT.md). Repo HEAD przy zapisie: 2f5cb0fa6.

Wejścia (tylko odczyt): `analysis/atlas/heavy_1110/I/`, `heavy_1110/I_qwen3/`, `heavy_1116/I35/`
(result.json, *_atlasI*.json, opcjonalnie partial.pt atlasu 27B). Bez forwardów modeli.

Konwencja: eff = zmiana marginesu log p(pos)−log p(neg) po zerowaniu neuronu; DLA (stream_atlas.py)
= średnie a·(w_down·u) na wierszach FIT, więc predyktor znaku z DLA to **sign(eff) = −sign(DLA)**.

Prognoza recenzenta (Fable, zapisana w przeglądzie przed liczeniem): (a) ≥0,9 i (b) ≥0,9.

## B0 — potwierdzenie liczb artykułu
Przeliczenie ze `primary` (I, I_qwen3) i `gate.robust.primary` (I35): trafienia, sign_ok.

## B1 — trafność znaku z DLA samego dziecka (własny przesiew dziecka)
Dla każdego kandydata typu `dla` w atlasie dziecka (`Qwen2.5-32B_atlasI.json`, `Qwen3-32B_atlasI.json`;
dla 27B atlas nie istnieje — FAIL): zgodność −sign(DLA) z sign(effect zmierzonego ablacją dziecka).
Raport: (i) wszyscy kandydaci DLA, (ii) tylko z |effect| > ctrl_max (efekt ponad kontrole), (iii) confirmed.
Interpretacja: górne oszacowanie (proxy) tego, jak często znak kopii dałoby się przewidzieć z DLA dziecka
bez rodzica — na innych neuronach (top-|DLA| dziecka), nie na samych kopiach.
B1' (jeśli partial.pt 27B ma DLA z pass1 dla warstw kopii): −sign(DLA dziecka) dla dokładnie tych kopii I35
vs sign(eff) — bezpośrednia linia bazowa (a) dla I35.

## B2 — linia bazowa „dominujący znak w zadaniu” (leave-one-out, bez rodzica)
Dla każdej prognozy głównej: przewidywany znak = znak większości obserwowanych efektów POZOSTAŁYCH kopii
w tym samym zadaniu (remis/brak → znak większości globalnej pozostałych). Plus B2g: stały znak
większości globalnej. Mierzy, czy znak jest „łatwy” z rozkładu zadania.

Przedziały: Wilson 95% dla proporcji; n = liczba prognoz/kandydatów (niezależność ograniczona: komórki/zadania).
Próg werdyktu (z zadania): linia bazowa ≥0,9 ⇒ znak 15/15,17/18,10/13 nie odróżnia dziedziczenia od stabilności wag/zadania.
