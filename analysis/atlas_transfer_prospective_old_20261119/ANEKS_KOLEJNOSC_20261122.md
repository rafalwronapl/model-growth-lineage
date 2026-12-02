# ANEKS_KOLEJNOSC — wznowienie dziecka po regeneracji meta (22.11.2026)
Problem: 22.11 13:35 wznowienie padało na `assert` „raw: inna lista wariantów” dla raw_childN_sva_that.npz. Przyczyna: child_atlas_candidates.json
został zregenerowany (13:39) i kandydaci DLA o równych wartościach (remisy) mają inną kolejność (np. L63N6875 / L63N12529), więc lista wariantów różni
się kolejnością względem raw zapisanych 21.11. Poprawka (run.py, ablate_task): jeśli ZBIÓR wariantów jest identyczny, kolejność bierzemy z raw;
jeśli zbiory się różnią — nadal błąd (z listą różnic). Hipotezy, progi, warianty, operator, analiza bez zmian. Kopia przed: run_before_aneks_order_20261122.py.
