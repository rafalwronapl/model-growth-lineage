# Test I3 (Qwen3-14B -> Qwen3-32B) — I_SUPPORTED
prediction sha256 `1d0bba7f7ea84aa5530885c22cfdd238317d5839869f80d02a7024fdeca0ad11`

primary predictions 18, hits 17 (precision 0.94); random-control hit rate 0.050 (9/180), Fisher p=3.5e-17; position controls 0/29
recall vs independent 32B atlas: {'confirmed_32B': 15, 'in_primary': 13, 'in_any_mapped': 13, 'recall_primary': 0.8666666666666667}
DLA screen confirmation rate {'candidates': 52, 'confirmed': 15, 'rate': 0.28846153846153844}; predictions under atlas rule {'confirmed': 14, 'rate': 0.7777777777777778}
cost: {'atlas14_seconds': 29881.18963074684, 'atlas32_seconds': 40433.57367229462, 'ablation_seconds': 9884.490364551544, 'n_variants_child': 247, 'child_forwards_for_selection': 0}

| task | parent | child | sign | eff | ctrl_max | p | Holm | hit |
|---|---|---|---|---|---|---|---|---|
| tense | L38N14037 | L62N14037 | -1 | -0.386 | 0.004 | 0.0005 | True | True |
| tense | L39N2368 | L63N2368 | -1 | -0.439 | 0.001 | 0.0005 | True | True |
| tense | L39N6665 | L63N6665 | -1 | 0.057 | 0.001 | 1.0000 | False | False |
| language | L39N11407 | L63N11407 | 1 | 0.188 | 0.001 | 0.0005 | True | True |
| language | L39N15859 | L63N15859 | 1 | 1.133 | 0.001 | 0.0005 | True | True |
| color | L33N8271 | L57N8271 | -1 | -1.483 | 0.002 | 0.0005 | True | True |
| color | L34N9998 | L58N9998 | -1 | -1.279 | 0.013 | 0.0005 | True | True |
| color | L34N7339 | L58N7339 | -1 | -0.273 | 0.007 | 0.0005 | True | True |
| color | L34N8362 | L58N8362 | -1 | -1.388 | 0.014 | 0.0005 | True | True |
| emotion | L32N13225 | L56N13225 | -1 | -0.855 | 0.001 | 0.0005 | True | True |
| emotion | L34N16847 | L58N16847 | -1 | -1.024 | 0.010 | 0.0005 | True | True |
| emotion | L39N9615 | L63N9615 | 1 | 0.636 | 0.006 | 0.0005 | True | True |
| emotion | L39N8830 | L63N8830 | 1 | 1.805 | 0.006 | 0.0005 | True | True |
| sva_has | L38N2065 | L62N2065 | -1 | -0.179 | 0.003 | 0.0005 | True | True |
| sva_has | L38N26 | L62N26 | -1 | -0.454 | 0.001 | 0.0005 | True | True |
| gender_noun_pronoun | L34N12620 | L58N12620 | 1 | 0.347 | 0.001 | 0.0005 | True | True |
| gender_noun_pronoun | L35N11554 | L59N11554 | -1 | -0.238 | 0.001 | 0.0005 | True | True |
| gender_noun_pronoun | L39N12390 | L63N12390 | 1 | 0.715 | 0.000 | 0.0005 | True | True |
