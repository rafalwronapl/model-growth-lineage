# KL3M i P4 w LINEAGE v21 — niezależna recenzja Astry

3 grudnia 2026. **KL3M — DODAĆ PO ZMIANACH** w §2 jako kontrolę pozytywną o znanej mapie. **P4 — DODAĆ PO ZMIANACH** w oddzielnym akapicie §5 po kontrolach γ, z wynikiem obu testów. Wniosek §5.1 o otwartej swoistości reszt γ pozostaje aktualny.

## KL3M

Warstwa potomna j ma źródło j mod 30. Odczytałam dwa najlepsze adresy dla każdej warstwy z pliku rankingu, sprawdziłam zwycięzcę względem tej reguły i odjęłam od jego wyniku wynik drugiego kandydata.

| Krok | Trafienia | Minimum zwycięzcy | Mediana zwycięzcy | Minimum przewagi | Maksimum drugiego |
|---|---:|---:|---:|---:|---:|
| 0 | 120/120 | 1,000000 | 1,000000 | 0,956998 | 0,043002 |
| 15 500 | 120/120 | 0,926389 | **0,967159** | 0,896870 | 0,047650 |

W kroku 0 wyniki przewyższają jedynkę na poziomie błędu FP64. Proponowana mediana 0,980 po treningu wymaga korekty. [Ranking](../../../Downloads/weight_lineage_kl3m_ranked.json)

Oba pliki powstały przez krótkie wywołania Pythona zapisane 2 grudnia o 20:43:51 i 20:49:22 UTC w sesji kończącej się `01a23651-dee3-7192-a321-fa06db1cfd7b`. Pierwsze wywołało `match_layers(parent,init)` i `match_layers(init,trained)`, drugie `rank_layers(parent,initial)` i `rank_layers(parent,trained)` z tego samego modułu. Ranking porównuje zgodne kształty macierzy gate_proj (1536 × 576). Wersja z godz. 20:49:13 UTC spłaszcza każdą macierz, wybiera 4096 indeksów przez np.linspace(0, flat.size−1, 4096, dtype=int) i liczy jeden kosinus z tych elementów. Odtworzyłam to z trzech plików wag: oba pierwsze miejsca zgadzają się we wszystkich 240 rankingach, największy błąd kosinusa <6×10⁻¹⁶. Dzisiejszy kod pobiera 16 pasów po 256 elementów i nie odtwarza zapisanego rankingu. §2 i atlas/lineage.py biorą pierwsze 256 wierszy, normalizują każdy na wszystkich wspólnych współrzędnych i uśredniają 256 kosinusów. Wspólne są tensor i indeksy porównywanych elementów. Dobór elementów i agregacja są inne. Liczby z tabeli wymagają jawnego wskazania wariantu. [Generator](../../tools/weight_lineage_exact.py) · [Skaner §2](../../atlas/lineage.py) · [Tekst §2](../../papers/LINEAGE_v20_20261202/main.tex)

Dodatkowo przeliczyłam z lokalnych wag samą statystykę §2 dla wszystkich par warstw (arytmetyka FP64, pierwsze 256 wierszy gate_proj, wszystkie 576 kolumn, normalizacja wierszami, średnia iloczynów skalarnych). Krok 0: 120/120, minimalny zwycięski kosinus 1,000000, minimalna przewaga 0,991779. Krok 15 500: 120/120, minimum 0,930566, mediana 0,963224, minimalna przewaga 0,926366, maksimum drugiego 0,008770. To dodatkowe obliczenie kontrolne dla statystyki same-index; podane niżej brzmienie może obecnie wprost odwoływać się do miary §2. Porównanie pomija pomocniczy null permutujący wiersze i pomocnicze projekcje. Nie przypisuję nowych liczb historycznemu plikowi rankingowemu.

Niezależne haszowanie bajtów lokalnych wag potwierdziło 1080/1080 zgodnych tensorów w kroku 0 i 0/120 całych warstw identycznych z którymkolwiek rodzicem po treningu. Nagłówki wag dają 270 tensorów warstw rodzica i po 1080 w obu checkpointach dziecka. W kroku 0 sprawdzenie objęło 9 tensorów × 30 warstw × 4 pozycje oraz osobno embedding i normę końcową. Po treningu plik WEIGHT_CHECK sprawdza zamianę wartości tylko w down_proj warstwy 0 i zgodność schematu. Mocniejszy dowód zawiera mapa dokładna. Sygnatura warstwy obejmuje nazwy, typy, kształty i SHA-256 bajtów wszystkich jej tensorów. Każda ze 120 warstw początkowych ma dokładnie jednego zgodnego rodzica, a listy dokładnych odpowiedników w kroku 0 dla wszystkich 120 warstw po treningu są puste. Zatem żadna cała warstwa po treningu nie jest bitowo równa warstwie rodzica. Poszczególne tensory mogą pozostać równe. [Mapa dokładna](../../../Downloads/weight_lineage_kl3m.json) · [Kontrola](P10_KL3M_WEIGHT_CHECK.json) · [Rewizje](P10_KL3M_PUBLIC_CHECKPOINTS.json) · [Kod przygotowania](p10_prepare_kl3m.py)

Ujawniony punkt początkowy rozdziela ustalenie prawdziwej mapy od oceny rankingu. To wartościowa kontrola na jednym łatwym przypadku. Cztery kopie każdego źródła dzielą historię. Wynik nie wyznacza czułości dla dłuższego treningu, nieznanych przekształceń ani odsetka fałszywych trafień.

**Akapit A do §2, wersja wykorzystująca bezpośrednie przeliczenie miary §2**

> Alea Institute released a 30-layer KL3M parent at checkpoint 63,000, a 120-layer child at initialization, and the child after 15,500 further training steps. At initialization, all 1,080 layer tensors matched the parent bit for bit: child layer j copied parent layer j modulo 30. We compared every child layer with all 30 parent layers using the mean cosine of the first 256 corresponding gate-projection rows. After training, all 120 layers still ranked their parent first. The lowest winning cosine was 0.931, and the smallest lead over the runner-up was 0.926. This provides a positive control for recovery of a repeated layer map while weights remain close to initialization.

## P4

Przeliczenie z zachowanych jednostek obu ról (4 porcje po 8 bloków, 12 źródeł, pliki source.npz, L*.npz i marginesy result.json w podkatalogach jednostek) za pomocą sprawdzonej funkcji analyze odtworzyło wynik zbiorczy. Użyłam zamrożonej kolejności źródeł i znaków z fixed_interventions.json. Kod sumuje profile na wspólnych dalszych osiach, orientuje je znakiem zapisu bezpośredniego i normalizuje. Trafienie wymaga unikatowego maksimum w wierszu. Przypisania permutuje się po kolumnach każdej puli przy ustalonych profilach. [Jednostki i wynik](P4_SENTIMENT_DIRECT_V1/prospective/) · [Analiza](P4_SENTIMENT_DIRECT_V1/p4_panel_analysis.py) · [Test permutacyjny](p4_replikacja_rank.py) · [Zamrożenie](P4_SENTIMENT_DIRECT_V1/FROZEN_DESIGN.json)

Rzeczywiste ablacje dają 4, 4, 2 trafienia w warstwach rodzica 24–26. Dokładne jednostronne p = 6/13 824 = 0,00043403. Po opuszczeniu każdego z 32 bloków rodzica lub każdego z 32 bloków dziecka suma nadal wynosi 10/12. Poziom przypadku to 1/4 na źródło, średnio 3/12. Dokładny rozkład zależy od macierzy trafień i od 24³ permutacji identyfikatorów wewnątrz pul.

| Kierunek kontrolny | Trafienia w kolejnych pulach | Łącznie | Dokładne p |
|---|---|---|---:|
| 1 | 2, 2, 2 | 6/12 | 0,020833 |
| 2 | 2, 2, 2 | 6/12 | 0,048611 |
| 3 | 2, 2, 2 | 6/12 | 0,020833 |
| 4 | 3, 2, 1 | 6/12 | 0,036458 |
| 5 | 2, 2, 2 | 6/12 | 0,020833 |

Każdy kierunek jest wspólny dla obu ról i czterech źródeł puli. Kontrole zachowują normę i podpisaną projekcję na odczyt, a cały pozostały układ pomiaru jest wspólny. W tych warunkach zachowuje się część informacji o adresie. Pięć losowań nie rozdziela wkładów tych cech ani nie mierzy procentu przyczynowo wyjaśnionych trafień. Przewaga rzeczywistych ablacji o cztery trafienia spełnia z góry ustaloną regułę diagnostyczną. Permutacyjne p rzeczywistych ablacji testuje identyfikację, a każde z pięciu p dotyczy identyfikacji w danej kontroli. Żadne z tych p nie testuje bezpośrednio różnicy 10 kontra 6.

| Składowa przywrócenia | Średnia, logity | 95% CI | Jednostronna górna granica po korekcie |
|---|---:|---:|---:|
| Cel − A (piątki rzeczywistych dawców dopasowanych na FIT) | +0,000929150 | [+0,000891939, +0,000968109] | +0,000971961 |
| Cel − B (kierunki o dopasowanej normie i zapisie) | −0,000415347 | [−0,000442731, −0,000388405] | −0,000386291 |
| H celu (zbliżenie do bazowego marginesu) | −0,000320296 | [−0,000355704, −0,000282574] | −0,000279093 |

Wagi 12 źródeł są równe. Bootstrap losuje wspólnie 32 ujemne bloki dziecka, 5000 replik, seed 20261202. Wsparcie wymaga dodatnich dolnych granic 95% dla wszystkich trzech składowych. Wystarczy jedna ujemna górna granica na kwantylu 1−0,05/3, by uzyskać **OBALONE** dla łącznej hipotezy. Taką granicę mają B i H. Średnio interwencja odsunęła margines od bazy. Każda z trzech średnich ma moduł poniżej 0,001 logita. Baza dziecka to 3,399615 dla dwóch klas, ale **2,584268** dla badanej klasy ujemnej (dodatnia 4,214962). Największy kontrast to około 0,036% odpowiedniej bazy. Nie wykazano praktycznej korzyści w tym zadaniu. [Reguła werdyktu](P4_SENTIMENT_DIRECT_V1/PROTOKOL_KONTROLI_LINEAGE_V1.md) · [Zakres i dobór](P4_SENTIMENT_DIRECT_V1/PROTOKOL.md)

P4 odpowiada na pokrewne pytanie o identyfikowalność wektorowego profilu downstream w Yi na jednym szablonie i jednej klasie, wśród czterech najsilniejszych **kwalifikujących się kandydatów atlasu** na rodzicielskim FIT. Korelacja 0,94 w Qwen2.5 dotyczy skalarnych reszt γ po odjęciu dopasowanej kontroli, dla 27 komórek i 21 neuronów. P4 zmienia parę modeli, zadanie, pulę porównawczą i mierzoną wielkość. Rozpoznanie kopii wśród trzech innych prawdziwych neuronów daje osobny dodatni wynik dotyczący profili. Swoistość reszty γ względem innych prawdziwych kierunków w tamtych komórkach wciąż wymaga pomiaru. [§5.1](../../papers/LINEAGE_v20_20261202/response.tex)

W dokumentacji etapu znalazłam pozytywną niezależną recenzję dopuszczenia, wcześniejsze recenzje FIT i recenzję końcową innego, eksploracyjnego P4. Nie znalazłam wcześniejszej końcowej niezależnej recenzji danych prospective w P4_SENTIMENT_DIRECT_V1. Niniejsza opinia obejmuje oba wyniki liczbowe tego panelu i ich użycie redakcyjne. [Dopuszczenie](P4_SENTIMENT_DIRECT_V1/admission_v1/review.json) · [Wcześniejszy eksperyment](P4_mediatory_yi/RECENZJA_WYNIKU_ASTRA.md)

**Akapit B do osobnej części §5**

> In a prospective Yi-6B to Yi-9B test, we selected the four eligible parent neurons with the largest absolute mean ablation effect in each of three layers on ten parent fit prompts. We measured downstream response profiles on the negative examples from separate panels of 32 sentiment prompt pairs per model. The true child copy ranked first among the four candidates in its layer for 10 of 12 parent neurons (exact within-layer permutation p = 0.000434, chance expectation 3 of 12). Replacing the source ablation in both models with a perturbation matched in norm and signed direct write yielded 6 of 12 matches for each of five random directions. The original profiles thus identified four more copies than the matched controls. Restoring five downstream units selected in the parent gave a small advantage over matched donor units (+0.000929 logit), but performed worse than matched random writes (−0.000415 logit) and moved the child margin slightly farther from baseline on average (−0.000320 logit of recovery, mean baseline 2.58). These last two outcomes rejected the preregistered joint restoration prediction. This experiment measures downstream profile identification in Yi and leaves the specificity of the Qwen γ residuals open.
