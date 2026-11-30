# Raport: Sanity-check *mean ablation* (`mean_ablation_a3`)

- **Modele:** `Qwen2.5-14B` (rodzic) → `Qwen2.5-32B` (kopia)
- **Komórki A3:** 27 (bez L63: 24; z `|a_mean| >= 0.3` w obu: 17)
- **Parytet kontrolnej zero-ablacji vs A3:** max |Δγ| = `4.34e-07`, max |Δd| = `2.78e-07`, PASS = `True`
- **Spójność γ_mean vs γ_zero:** rodzic r = `0.936`, kopia r = `0.958`

## Porównanie: Zero ablation vs Mean ablation

| Wariant | n (pary) | Pearson r(γ_parent, γ_copy) [SE] | Spearman ρ | Layer-demeaned r (p) | Mediana |Δγ| [CI95] | Udział ±0.10 |
|---|---:|---:|---:|---:|---:|---:|
| Zero ablation (wszystkie) | 27 (21) | 0.956 [0.022] | 0.950 | 0.967 (p=0.0001) | 0.024 [0.018, 0.072] | 77.8% |
| Zero ablation (bez L63) | 24 (18) | 0.949 [0.027] | 0.934 | 0.967 (p=0.0001) | 0.028 [0.022, 0.094] | 75.0% |
| Mean ablation (wszystkie) | 27 (21) | 0.957 [0.021] | 0.952 | 0.969 (p=0.0001) | 0.032 [0.022, 0.073] | 70.4% |
| Mean ablation (bez L63) | 24 (18) | 0.950 [0.026] | 0.937 | 0.969 (p=0.0001) | 0.035 [0.024, 0.228] | 66.7% |
| Mean ablation (|a_mean|>=0.3) | 17 (12) | 0.950 [0.032] | 0.953 | 0.979 (p=0.0001) | 0.034 [0.022, 0.237] | 70.6% |
| Mean ablation (|a_mean|>=0.3, bez L63) | 16 (11) | 0.946 [0.038] | 0.947 | 0.979 (p=0.0001) | 0.035 [0.022, 0.237] | 68.8% |

## Zmiany polaryzacji między klasami (neurony dwuklasowe A3)

- W A3 (Qwen2.5) jest 6 neuronów dwuklasowych (7. w artykule to L38N11529 z Qwen3); w zero-ablacji A3 5/6 (6/7 łącznie) zachowuje znak zmiany między klasami (wyjątek: L46N3233).
- Zgodność znaku Δγ między klasami: zero ablation **5/6** → mean ablation **6/6**.
- **`L44N4272` (female / male):** zero rodzic `+1.055 / -0.418` → kopia `+1.085 / -0.434` | mean rodzic `+1.082 / -0.394` → kopia `+1.088 / -0.371` (zgodność znaku: `TAK`)

| Neuron | Zadanie | Klasy | Zero (rodzic → kopia) | Mean (rodzic → kopia) | Zgodność znaku (zero / mean) |
|---|---|---|---|---|---|
| `L43N7386` | yesno | no/yes | +0.717/+1.063 → +0.699/+1.040 | +1.043/+1.044 → +0.931/+1.042 | TAK / TAK |
| `L44N4272` | pronoun_so | female/male | +1.055/-0.418 → +1.085/-0.434 | +1.082/-0.394 → +1.088/-0.371 | TAK / TAK |
| `L44N5553` | yesno | no/yes | +0.914/+0.825 → +0.972/+0.804 | +0.925/+0.744 → +0.964/+0.811 | TAK / TAK |
| `L45N2127` | yesno | no/yes | +1.038/+1.396 → +0.885/+1.837 | +0.651/+1.283 → +0.415/+1.567 | TAK / TAK |
| `L46N3233` | yesno | no/yes | -0.022/-0.024 → -0.018/+0.003 | -0.035/-0.023 → -0.026/+0.003 | nie / TAK |
| `L46N8225` | yesno | no/yes | +1.294/+0.837 → +1.237/+0.743 | +0.791/+0.277 → +1.019/+0.299 | TAK / TAK |
