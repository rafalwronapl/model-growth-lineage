# LINEAGE — dalsze testy na Yi

## 1. Bezpośredni zapis zmian aktywacji

Audyt techniczny na istniejącym panelu Yi. Najpierw odtworzyć jedną jednostkę FIT (jeden neuron, jeden blok w każdej roli). Przy tym samym przejściu zapisać osobno przed przywróceniem `act_arm - act_clean`, `q @ W` i ich iloczyn dla ablacji oraz pięciu dopasowanych perturbacji. Zachować warstwę, pozycję i kolejność jednostek. Porównać iloczyn z oryginalnym profilem, o ile blok pochodzi z archiwum, oraz sprawdzić zerową interwencję, niezerową odpowiedź i zgodność końcowego marginesu. Po przejściu pilota odtworzyć 12 znanych źródeł. Porównać zapis RAW z rekonstrukcją na tych samych niemaskowanych współrzędnych, a pełny RAW pokazać osobno i wynik macierzy podobieństwa w tej samej kolejności kandydatów. Profil RAW ocenić z odziedziczoną orientacją zapisem bezpośrednim oraz jako osobną analizę czułości bez tej orientacji. Ten panel jest już obejrzany i służy wyłącznie do walidacji pomiaru.

## 2. Większe pule prawdziwych neuronów

Pozostawić trzy głębokości Yi i istniejące mapy. Na osobnych promptach FIT wyznaczyć dla kandydatów znak oraz wielkość zapisu bezpośredniego w obu modelach. Dla każdej puli dobrać prawdziwe neurony z tej samej warstwy o zgodnym znaku i zbliżonej wielkości zapisu. Dopasować po medianie zapisu ze znakiem w każdej roli, wykluczyć zapisy bliskie zera i minimalizować największą z dwóch różnic logarytmów modułu (rodzic i dziecko). Próg dopasowania, liczebność paneli, maksymalny rozmiar puli, moc i koszt zamrozić po pilocie FIT. Raportować liczbę wykluczonych i względne różnice zapisu przed otwarciem testu. Używać tych samych prawdziwych kandydatów dla RAW, profilu ważonego i pięciu zaburzeń dopasowanych w normie oraz signed direct write. Rozstrzyganie remisów, powiązanie kierunków perturbacji między rolami i główną miarę zamrozić przed odczytem TEST.

Na świeżych promptach TEST mierzyć rangę kopii, top-1 i sparowaną różnicę trafień między rzeczywistą ablacją a średnią z perturbacji, z przedziałami niepewności. Pięć losowań jest powtórzeniem na tym samym neuronie. Jednostką wnioskowania jest niezależna pula (lub klaster nakładających się pul), a nie każdy losowy kierunek lub pojedynczy prompt. Podawać wyniki per warstwa. Przy małej liczbie niezależnych pul traktować wnioski o przewadze jako opisowe. Zgodność efektów ablacji rodzica i dziecka raportować oddzielnie. Pomiar ograniczony do tej pary modeli.

## Status

Wyniki archiwalne: 10/12 po przybliżonym odtworzeniu RAW, 5–6/12 dla perturbacji. [Raport](REPORT.md). Powyżej jest projekt protokołu. Niezależna recenzja projektu wskazała i zweryfikowała zakres koniecznych doprecyzowań. Worker, budżet, pilot FIT i większy test nie są jeszcze gotowe. Przed przebiegiem na modelu potrzebne są kontrole techniczne i dopuszczenie zgodnie z polityką laboratorium.
