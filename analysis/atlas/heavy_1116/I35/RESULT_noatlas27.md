# Test I35 (Qwen3.5-9B -> Qwen3.5-27B) — I35_SUPPORTED
prediction sha256 `2473214dbb312feb328e121ca8866d4ac7d4307d46a13fdd46de21965198ac2d`

werdykt (słabszy z pełnej i odpornej): **I35_SUPPORTED**; far: **UNDERPOWERED**; H2: **UNDERPOWERED**

| bramka | werdykt | predykcje | trafienia | precyzja | komórki | zadania | trafione komórki | losowe: komórki (perm p) | pozycyjne | dopasowane | hc | Fisher los. (opis.) | Fisher hc (opis.) | reguła atlasu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pełna | I35_SUPPORTED | 17 | 13 | 0.76 | 11 | 6 | 0.8181818181818182 | 0.0 (p=4.24e-10; pred 0/170) | 0.0 (p=5.72e-05; pred 0/30) | 0.0 (p=5.12e-07; pred 0/68) | 0.0 (p=5.08e-05; pred 0/34) | 6.64e-17 | 5e-09 | 6/17 |
| odporna >=5 bloków | I35_SUPPORTED | 13 | 10 | 0.77 | 7 | 4 | 0.8571428571428571 | 0.0 (p=5.64e-07; pred 0/130) | 0.0 (p=0.00103; pred 0/23) | 0.0 (p=6.4e-05; pred 0/52) | 0.0 (p=0.00137; pred 0/26) | 4e-13 | 4.5e-07 | 4/13 |
| far pełna | UNDERPOWERED | 5 | 3 | 0.60 | 5 | 3 | 0.6 | 0.0 (p=0.000751; pred 0/50) | 0.0 (p=0.0556; pred 0/8) | 0.0 (p=0.008; pred 0/20) | 0.0 (p=0.037; pred 0/10) | 0.000381 | 0.022 | 2/5 |
| far odporna | UNDERPOWERED | 1 | 0 | 0.00 | 1 | 1 | 0.0 | 0.0 (p=1; pred 0/10) | 0.0 (p=1; pred 0/1) | 0.0 (p=1; pred 0/4) | 0.0 (p=1; pred 0/2) | 1 | 1 | 0/1 |
| bez pronoun_his/truefalse (M-1) | UNDERPOWERED | 5 | 4 | 0.80 | 4 | 2 | 0.75 | 0.0 (p=0.000751; pred 0/50) | 0.0 (p=0.037; pred 0/8) | 0.0 (p=0.008; pred 0/20) | 0.0 (p=0.037; pred 0/10) | 1.47e-05 | 0.00366 | 1/5 |

Uwaga (N-2): jeśli choć jedna komórka nie ma kontroli hc (pula wysoki-cos pusta), bramka z pozytywnym wynikiem bazowym daje HC_UNDERPOWERED, a nie SUPPORTED/COPY_NOT_FUNCTION (wymóg: kontrola hc w każdej komórce, testów hc >= 2*n_pred, braki <= 25%); pełna bramka: braki hc 0, moc hc True.

H2 (w obrębie neuronu, test znaków): {'n_nonzero': 1, 'positive': 1, 'p': 0.5}; opisowo: offsety {'0': {'n': 1, 'hits': 0, 'rate': 0.0}, '16': {'n': 1, 'hits': 0, 'rate': 0.0}, '32': {'n': 1, 'hits': 0, 'rate': 0.0}}, tercyle None/None, CA p=None

| zadanie | komórka | rodzic | kopia H1 | znak | eff | ctrl_max | p | Holm | trafienie |
|---|---|---|---|---|---|---|---|---|---|
| copy_seq | copy_seq|p2 | L31N4787 | L63N4787 | 1 | 0.091 | 0.002 | 0.0405 | False | False |
| animal_sound | animal_sound|bark | L27N5895 | L59N5895 | -1 | 0.178 | 0.012 | 1.0000 | False | False |
| animal_sound | animal_sound|sing | L30N10585 | L62N10585 | 1 | 0.155 | 0.003 | 0.0005 | True | True |
| numbers | numbers|eleven | L28N596 | L60N596 | 1 | 0.298 | 0.008 | 0.0005 | True | True |
| numbers | numbers|nine | L31N7919 | L63N7919 | -1 | -0.615 | 0.001 | 0.0005 | True | True |
| sva_that | sva_that|ALL | L27N6160 | L59N6160 | -1 | -0.134 | 0.000 | 0.0005 | True | True |
| sva_that | sva_that|pl | L29N7381 | L61N7381 | -1 | -0.241 | 0.001 | 0.0005 | True | True |
| sva_that | sva_that|sg | L30N8394 | L62N8394 | 1 | 0.324 | 0.001 | 0.0005 | True | True |
| sva_that | sva_that|ALL | L31N299 | L63N299 | 1 | 0.157 | 0.001 | 0.0005 | True | True |
| pronoun_his | pronoun_his|ALL | L24N5494 | L56N5494 | -1 | -0.232 | 0.033 | 0.0005 | True | True |
| pronoun_his | pronoun_his|ALL | L27N1256 | L59N1256 | -1 | -0.113 | 0.001 | 0.0005 | True | True |
| pronoun_his | pronoun_his|ALL | L27N723 | L59N723 | 1 | 0.110 | 0.001 | 0.0005 | True | True |
| pronoun_his | pronoun_his|ALL | L31N8545 | L63N8545 | 1 | 1.021 | 0.004 | 0.0005 | True | True |
| truefalse | truefalse|ALL | L23N340 | L55N340 | -1 | -0.079 | 0.001 | 0.0005 | True | False |
| truefalse | truefalse|false | L24N9226 | L56N9226 | -1 | 0.078 | 0.003 | 1.0000 | False | False |
| truefalse | truefalse|false | L30N6381 | L62N6381 | 1 | 2.445 | 0.001 | 0.0005 | True | True |
| truefalse | truefalse|ALL | L31N8838 | L63N8838 | 1 | 0.886 | 0.000 | 0.0005 | True | True |
