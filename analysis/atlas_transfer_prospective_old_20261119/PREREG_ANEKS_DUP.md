# PREREG — aneks DUP: neurony w blokach zduplikowanych (19.11.2026)

Aneks do PREREG.md (zamrożony 11:53, FROZEN.json). Tekst PREREG.md, analyze.py i select.py NIE są zmieniane.
Aneks zamrażany przed jakimkolwiek przebiegiem rodzica (run_Qwen2.5/ i run_Qwen3/ mają tylko log.txt z DRY).

## 1. Powód (uwaga Astry)
Dotychczasowe prognozy LINEAGE (Test I, ancestors, atlas v0) potwierdzono na blokach PRZESUNIĘTYCH; I35 H2 (kopie L8–23) miał n=1.
Zamrożony PREREG liczy L1–L3 na puli A∪S łącznie (warstwy niezmienione + dup + przesunięte). Jedyny wynik dla bloków dup to L5
(eksploracyjne: joint vs pojedyncza kopia), nie zachowanie statusu/znaku. select.py warstwuje po kwartylach, nie po kategorii bloku,
więc liczba jednostek w dup jest przypadkowa (oczekiwana dla S: ≈5/16 na zadanie w Qwen2.5, ≈10/16 w Qwen3; A zwykle późne = przesunięte),
a potwierdzonych u rodzica może być mało. Wynik dla bloków dup nie jest więc wyodrębniony i nie ma gwarantowanej mocy.

## 2. Kategorie bloku (z mapy PREREG §4, bez strojenia)
Warstwa rodzica l: Qwen2.5 — unchanged l<16, dup 16–31 (kopie l i l+16), shifted l≥32 (→l+16);
Qwen3 — unchanged l<8, dup 8–31 (kopie l i l+24), shifted l≥32 (→l+24).

## 3. Dodatkowy dobór (stratum D; `select_dup.py`)
Po select.select (bez zmiany A, S, kontroli i ich generatora) na zadanie: kandydaci w warstwach dup rodzica, ranga przesiewu s∈[5,256]
(s jak w select.py), poza A∪S∪kontrole; posortowani (l,n); losowanie bez zwracania min(6, liczba) generatorem
random.Random(int(sha256('{pair}|{task}|DUP|20261119')[:16],16)); bez uzupełniania; liczności zapisane (selection_Ndup.json).
Rodzic: warianty D dopisane na końcu listy w tym samym przebiegu (kontrole kwartyla te same co A∪S; rekord jak w unit()).
Prognoza D zamrażana osobno: pred_<pair>_Ndup.json + FROZEN_pred_<pair>_Ndup.json przed pierwszym forwardem dziecka (ta sama reguła K3).
Dziecko: sloty old obu kopii + joint dla każdej jednostki D, dopisane PO wszystkich zamrożonych wariantach; losowe kontrole (rand)
i ich warstwy liczone wyłącznie z jednostek A∪S, więc ctrl_max, H-N1, H-N2 i L1–L5 zamrożonej analizy są niezmienione.
Reguła REDUCED (§8): limit 1,5× tabeli skalowany ilorazem wiersz×warstw (wszystkie warianty / warianty zamrożone); po przejściu
na REDUCED aneks analizuje tylko zadania REDUCED. Koszt: +≤48 wariantów rodzica, +≤96 slotów +≤48 joint u dziecka
(warstwy środkowe; ≈+20–25% czasu dziecka: ≈+4–5 h Qwen2.5, ≈+7–8 h Qwen3 w wariancie pełnym).

## 4. Hipotezy aneksu (`analyze_dup.py`; osobna rodzina, per para; progi = zamrożone L1/L2 z analyze.lineage)
Grupa dup = jednostki A∪S z warstw dup + wszystkie D. Status dziecka = którakolwiek kopia (M7), znak z kopii o większym |e_c| (M8).
- D-L2 (główna aneksu): PPV = odsetek potwierdzonych u rodzica potwierdzonych u dziecka; SUPPORTED: PPV ≥0,6 i dolna CI (Clopper–Pearson) >0,3,
  n ≥8; NOT_SUPPORTED inaczej; UNDETERMINED przy n<8.
- D-L1: zgodność znaku ≥0,9 wśród potwierdzonych rodzica, n ≥10.
- Opisowo (bez werdyktu): te same miary dla shifted i unchanged (tylko A∪S); PPV dup vs shifted z Fisherem dwustronnym; PPV kopii 0 i kopii 1
  osobno; PPV samego stratum D (bez A∪S; poprawka recenzji Opus); L5 (joint) w grupie dup. Różnica dup vs shifted NIE jest testem potwierdzającym (shifted bez dodatkowego doboru, inna głębokość).
- Brak pomiaru dowolnego slotu old → INCOMPLETE. Aneks nie zmienia werdyktów PREREG §7 ani tezy łącznej.
Wielokrotność: 2 pary × 2 hipotezy aneksu; bez korekty, raportowane jako osobna rodzina (wynik pozytywny w jednej parze = pojedynczy trop).

## 5. Moc (`analyze_dup.py --power`, dwumian dokładny)
P(D-L2 SUPPORTED): prawdziwe PPV 0,8 → 0,80 / 0,88 / 0,93 / 0,99 przy n = 8 / 10 / 12 / 20; PPV 0,7 → 0,55 / 0,65 / 0,72 / 0,89;
fałszywie przy PPV 0,5 → 0,15–0,25. Oczekiwana liczba jednostek dup na parę ≈90 (Qwen2.5) / ≈125 (Qwen3) przy 8 zadaniach; n (potwierdzonych
u rodzica) zależy od nieznanego odsetka potwierdzeń — przy ≥10% osiąga ≥8. Jeśli n<8: UNDETERMINED, bez dobierania po fakcie.

## 6. Pliki i selftesty
select_dup.py --selftest OK (determinizm, select.select nienaruszony, rozłączność, zakres warstw/rang, 0 kandydatów bez uzupełniania);
analyze_dup.py --selftest OK (transfer → SUPPORTED; dup zanika przy zachowanych shifted → NOT_SUPPORTED, Fisher p<0,01; Qwen3; INCOMPLETE;
odrzucenie D spoza warstw dup). run.py: import select_dup, warianty D, aggregate_dup, freeze Ndup, child z pdup, check_frozen sprawdza
FROZEN.json aneksy.DUP. DRY Qwen3 OK. run.py i tak wymaga FROZEN_run.json (test_equiv) przed biegiem.
