# P10 KL3M — niezależna recenzja zrównoważonego FIT, 2 grudnia 2026

Przeliczenie z surowych kwitów potwierdza wynik eksploracyjny. Każdy z dwóch checkpointów ma dokładnie 184 kolejne pliki zgodne z numerem, etapem i pełnym wierszem panelu SEL. W logach pierwotnego i wznowionego przebiegu każdy numer na każdym końcu występuje raz. Wznowienie kontynuowało od 151/184 na kroku 15 500. Porównano znak każdego skończonego marginesu, trafność ogólną i obu klas, kwartyle, remisy oraz liczbę bloków zawierających obie klasy z result.json. Wszystkie sprawdzenia przeszły, remisów było zero.

| Zadanie | Krok 0 | Krok 15 500 | Bloki zawierające obie klasy |
|---|---:|---:|---:|
| num_close | 33/66 | 33/66 | 33 |
| yesno | 19/38 | 19/38 | 19 |
| sva_was | 21/40 | 40/40 | 20 |
| pronoun_distract | 19/40 | 17/40 | 0 |

W obu zadaniach pytań model za każdym razem preferował Yes. Dla sva_was poprawa dotyczy klasy pojedynczej (1/20 do 20/20), przy 20/20 dla mnogiej w obu checkpointach. Dla zaimków równowagę klas uzyskano między blokami, dlatego porównanie jest opisowe.

Analiza wrażliwości przewidziana w planie zachowuje zadania z trafnością powyżej 55% na obu końcach. Pozostaje 0/4. Wstrzymać przejście do zadaniowego TEST dla tego panelu. FIT nie mierzy zmiany specjalizacji kopii i nie rozstrzyga głównego D. Ewentualna zmiana panelu wymaga oddzielnej specyfikacji i FIT przed TEST.

[Panel](panel.json) · [Wynik](result.json) · [Plan analizy wrażliwości](../RECENZJA_P10_KL3M_FIT_TECHNICZNY_20261202.md)
