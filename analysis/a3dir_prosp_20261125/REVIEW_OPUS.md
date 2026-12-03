# Recenzja przed zamrożeniem — A3-DIR (Opus 5.5, świeży kontekst, 25.11.2026)

Zakres: PREREG.md, a3dir.py, smoke.log/smoke.json, cos_feasibility.json, tools/waiter_a3dir.py, KOLEJKA_WPIECIE.md,
atlas/decomp_pron.py (base_pass, run_group, direct_terms), atlas/heavy_A3_comp_qwen3.py (Stream3).
Uruchomiono tylko `a3dir.py --selftest` → SELFTEST OK (ostrzeżenie scipy ConstantInputWarning w syntetycznym dose — nieszkodliwe).
Status recenzji: DORADCZA w sensie AGENTS.md (nie było przeliczania wyników — wyników jeszcze nie ma).

## Werdykt: ZATWIERDZAM PO POPRAWKACH DROBNYCH (z dwiema uwagami, które warto naprawić przed startem: R1, R2)

## (1) Kod
- OK: a_all zgodne z DP.direct_terms (ten sam wzór: −act·(w·(g⊙du))/√(var+eps)); smoke potwierdził a_proxy == zmierzone a (tol 1e-4) i D_copy=0.
- OK: kolumny partnerów dopisywane do C['wcols'][l] po base_pass (setdefault z wag dziecka) przed run_group/direct_terms; przy wczytaniu cache z dysku pętla dodaje je ponownie — poprawne.
- OK: indeksy/klasy: maski cls z pliku jednostki, r per (para, klasa); bootstrap klastrowy po kluczu `parent` w obrębie rodziny (ten sam rodzic w dwóch zadaniach = jeden klaster) — poprawne.
- OK: wyłączenia: kopia, bliźniak, wszystkie kopie/bliźniaki zamrożonych par w warstwie, dla Qwen3 cały blok 17408–25599 (przy ff=25600 pula = 0–17407).
- R1 DROBNA→zalecana: brak asercji, że prompty rodzica i dziecka są identyczne. cells_of maskuje rodzica i dziecko osobnymi `cls`; dodać `assert P['texts_sha256']==Cc['texts_sha256']` (obecna asercja `!=None` nic nie sprawdza).
- R2 POWAŻNA dla niezawodności biegu (nie dla poprawności liczb): run() wykonuje wszystkie jednostki (do 16 przebiegów 14B/32B) w JEDNYM procesie. heavy_A3_comp_qwen3.py w pkt (4) dokumentuje znany błąd: RAM po etapie nie wraca → zakleszczenie/OOM. Zalecenie: każda jednostka w osobnym podprocesie (np. `--unit fam task role`) + strażnik RSS, jak w A3Q3. Wznawialność jednostek ogranicza szkody, ale bez tego bieg może paść po 1–2 jednostkach 32B.
- R3 DROBNA: sha pliku par Qwen3 = None, a PREREG mówi „sprawdzane sha”. Wpisać sha A3_qwen3/result.json.
- R4 DROBNA (reguła C 19.11): `.partial.json` jest zapisywany po warstwie, ale nie jest czytany przy wznowieniu (jednostka liczy od nowa, korzysta tylko z cache base). Brak logu i/N, %, ETA na poziomie warstw/ablacji. Albo wznawiać z partial, albo jawnie zapisać w PREREG, że najmniejszą jednostką jest jednostka (rodzina×zadanie×rola).
- R5 DROBNA: dose Spearman łączy partnerów ze wszystkich komórek (zależność w obrębie komórki, wspólne r_rodzic). Raportować też wariant ze średnią po komórkach lub z permutacją w obrębie komórek; to wynik wtórny, więc wystarczy zastrzeżenie.

## (2) Projekt
- R6 DROBNA (ważna interpretacyjnie): partnerzy nie mają progu |a_k| ≥ 0,3. Gdy dopasowanie a jest słabe (top-64 cos ogranicza pulę), partner o małym |a| ma zaszumione r = 1 − d̄/ā, co zawyża |r_k − r_rodzic| i przesuwa Δ w stronę COPY_CLOSER niezależnie od rodowodu. Proponuję doradczy wariant wtórny: tylko partnerzy z |a_k| ≥ 0,3 (oraz Δ ważone 1/SE lub raport mediany |ln a-ratio| per komórka). Bez wpływu na werdykt, ale musi być w PREREG przed zamrożeniem.
- R7 DROBNA: szum r_kopia i r_rodzic jest skorelowany przez wspólne prompty i odziedziczoną aktywację wejściową — to część „rodowodu”, którą PREREG już uczciwie zastrzega (pkt Interpretacja). Wystarczy zostawić.
- R8 DROBNA: nakładanie promptów seed 11/23 (38% w capital) — PREREG raportuje je per zadanie; dodać, że neurony i prompty nie są niezależną replikacją A3 (już częściowo powiedziane).
- R9 DROBNA: K=3 i NCOS=64 to stałe projektowe — w porządku; dobrze, że wykonalność (cos top1 0,19/0,25 vs kopia 0,73/0,84) jest wpisana, a wniosek przy COPY_CLOSER ograniczony.
- Bootstrap: 10 000, warstwowany rodziną, klaster = rodzic — poprawny. Nie wykryłem wycieku: wybór partnerów używa tylko wag i aktywacji base, nigdy d.

## (3) Czekacz
- Zgodny ze wzorcem waiter_bnatcmp: finish(), waiter_guard.guard, STOP, stała ścieżka PY, BelowNormal, DRY, 3× gotowość, DONE tylko przy rc=0 i result.json.
- R10 DROBNA (proces): wg AGENTS.md bieg >2 h wymaga `research_checks launch` oraz pilota czasu `tools/pilot_gate.py` (>30 min). Czekacz woła a3dir.py --run bezpośrednio i nie ma pilota/ETA. Dodać pilot (np. jedna jednostka qwen25 parent) albo jawnie odnotować wyjątek decyzją C.
