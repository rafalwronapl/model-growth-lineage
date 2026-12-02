# Test I — I_SUPPORTED
prediction sha256 `d050c1ed37fa33f4784846dfe8ca21cc278aa6c5b8f792b7aba32526cca9cad5`

primary predictions 15, hits 15 (precision 1.00); random-control hit rate 0.033 (5/150), Fisher p=2.14e-17; position controls 5/25
recall vs independent 32B atlas: {'confirmed_32B': 12, 'in_primary': 3, 'in_any_mapped': 3, 'recall_primary': 0.25}
DLA screen confirmation rate {'candidates': 52, 'confirmed': 12, 'rate': 0.23076923076923078}; predictions under atlas rule {'confirmed': 5, 'rate': 0.3333333333333333}
cost: {'atlas14_seconds': 12031.348946332932, 'atlas32_seconds': 1076.7761154174805, 'ablation_seconds': 10070.200279712677, 'n_variants_child': 259, 'child_forwards_for_selection': 0}

| task | parent | child | sign | eff | ctrl_max | p | Holm | hit |
|---|---|---|---|---|---|---|---|---|
| tense | L47N9438 | L63N9438 | -1 | -0.128 | 0.001 | 0.0005 | True | True |
| tense | L47N557 | L63N557 | -1 | -0.008 | 0.002 | 0.0005 | True | True |
| language | L41N1357 | L57N1357 | -1 | -0.041 | 0.001 | 0.0005 | True | True |
| color | L38N9718 | L54N9718 | -1 | -0.503 | 0.001 | 0.0005 | True | True |
| color | L41N2092 | L57N2092 | -1 | -0.166 | 0.000 | 0.0005 | True | True |
| color | L42N201 | L58N201 | -1 | -0.547 | 0.001 | 0.0005 | True | True |
| color | L46N3560 | L62N3560 | 1 | 1.997 | 0.001 | 0.0005 | True | True |
| emotion | L38N4460 | L54N4460 | -1 | -0.157 | 0.001 | 0.0005 | True | True |
| emotion | L46N2970 | L62N2970 | 1 | 0.083 | 0.001 | 0.0015 | True | True |
| emotion | L47N8437 | L63N8437 | 1 | 0.876 | 0.002 | 0.0005 | True | True |
| sva_has | L44N4140 | L60N4140 | -1 | -0.062 | 0.000 | 0.0005 | True | True |
| sva_has | L46N4580 | L62N4580 | -1 | -0.114 | 0.000 | 0.0005 | True | True |
| sva_has | L47N6806 | L63N6806 | 1 | 0.205 | 0.000 | 0.0005 | True | True |
| gender_noun_pronoun | L40N1814 | L56N1814 | -1 | -0.163 | 0.000 | 0.0005 | True | True |
| gender_noun_pronoun | L47N8413 | L63N8413 | 1 | 0.982 | 0.001 | 0.0005 | True | True |
