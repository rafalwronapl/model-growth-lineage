# P4 — poprawka operacyjna pilota FIT, 2 grudnia 2026

Pierwszy 21-ramienny FIT zachowuje STOP. Na L31 odejmowanie osobno zaokrąglonych pełnych projekcji FP32 rozdzieliło sumę zapisów wybranych neuronów i faktycznie podaną deltę. Wariant strong_fit_all_arms_v2.py zapisuje osobny katalog. Wybór źródła, piątki, dawców, bloku i tolerancje są takie same.

W ramieniu fizycznym najpierw ustawia się docelowe aktywacje, następnie projektuje rzeczywistą różnicę aktywacji jeden raz przez down_proj. Dla tej mapy bez biasu zachodzi W(x_nowe−x) = Wx_nowe−Wx; pierwsza postać pomija odejmowanie dużych, osobno zaokrąglonych liczb. Wektor faktycznie podany do MLP wiąże generowanie ramion B. Zachować rzeczywiste wartości FP32 i niezależną sumę kolumnową, sprawdzać obie granice w FP64. Dodatkowy test porównuje zastosowany wektor z różnicą pełnych projekcji o identycznym kształcie. Pierwsze błędne wyniki pozostają osobno. Kolejny krok może obejmować wyłącznie powtórzenie jednego bloku rodzica po niezależnej recenzji poprawki i zwolnieniu slotu modelowego.

Ramię 15 służy niezależnej kontroli końcowego marginesu: na własnym stanie podmienia współrzędne i wykonuje pełną down_proj na zmienionym wejściu, z dodaniem do strumienia przed MLP. Końcowy margines musi pokryć się z ramieniem docelowym w dotychczasowej tolerancji 0,0001 logita. Kod wymaga jawnie warstwy down_proj bez biasu.
