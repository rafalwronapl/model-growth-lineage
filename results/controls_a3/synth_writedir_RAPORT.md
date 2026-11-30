# Raport: Syntetyczna kontrola kierunku zapisu (`synth_writedir_a3`)

- **Model:** `Qwen2.5-32B` | **Komórki A3:** 27 (bez L63: 24)
- **Weryfikacja `copy_dir_exact` vs zero-ablacja A3:** max |Δγ| = `4.34e-07`, max |Δd| = `2.32e-07`, PASS = `True`
- **Dopasowanie amplitudy `|a_ctrl / a_copy|`:** random `[0.999991, 1.000003]`, shuffled `[0.999999, 1.000000]`, PASS = `True`
- **Werdykt mechanistyczny:** Scenariusz A (specyficzne sprzężenie skopiowanego kierunku w_down)

## Porównanie warunków (wszystkie komórki vs bez L63)

| Zakres | Warunek | n | Pearson r(γ_parent, γ) [SE] | Spearman ρ | Layer-demeaned r (p) | Mediana |Δγ| [CI95] | Udział ±0.10 | Gap vs copy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Wszystkie | `copy_dir_exact` | 27 | 0.956 [0.022] | 0.950 | 0.967 (p=0.0001) | 0.024 [0.018, 0.072] | 77.8% | +0.000 |
| Wszystkie | `matched_a_random_wdown` | 27 | 0.020 [0.234] | 0.080 | 0.090 (p=0.9735) | 0.895 [0.478, 1.133] | 11.1% | +0.907 |
| Wszystkie | `shuffled_wdown_dir` | 27 | -0.072 [0.197] | -0.026 | -0.065 (p=0.5459) | 0.990 [0.430, 1.380] | 7.4% | +1.483 |
| Bez L63 | `copy_dir_exact` | 24 | 0.949 [0.027] | 0.934 | 0.967 (p=0.0001) | 0.028 [0.022, 0.094] | 75.0% | +0.000 |
| Bez L63 | `matched_a_random_wdown` | 24 | 0.162 [0.279] | 0.236 | 0.100 (p=0.9963) | 0.856 [0.397, 1.081] | 12.5% | +0.809 |
| Bez L63 | `shuffled_wdown_dir` | 24 | -0.088 [0.222] | 0.064 | -0.065 (p=0.4676) | 0.956 [0.440, 1.525] | 8.3% | +1.572 |

## Zmiany polaryzacji między klasami (neurony dwuklasowe A3)

- W A3 (Qwen2.5) jest 6 neuronów dwuklasowych (7. w artykule to L38N11529 z Qwen3); w A3 5/6 (6/7 łącznie) zachowuje znak zmiany między klasami (wyjątek: L46N3233).
- Zgodność znaku Δγ między klasami: `copy_dir_exact` **5/6**, `matched_a_random_wdown` **5/6**, `shuffled_wdown_dir` **3/6**.

| Neuron | Zadanie | Klasy | γ_parent | γ_copy_exact | γ_random_wdown | γ_shuffled_wdown | Zgodność znaku (copy / rand / shuf) |
|---|---|---|---|---|---|---|---|
| `L43N7386` | yesno | no / yes | +0.717 / +1.063 | +0.699 / +1.040 | -0.484 / +0.950 | +0.535 / +1.558 | TAK / TAK / TAK |
| `L44N4272` | pronoun_so | female / male | +1.055 / -0.418 | +1.085 / -0.434 | +0.328 / -0.815 | +0.983 / +6.554 | TAK / TAK / nie |
| `L44N5553` | yesno | no / yes | +0.914 / +0.825 | +0.972 / +0.804 | +1.280 / +1.641 | +0.569 / -0.583 | TAK / nie / TAK |
| `L45N2127` | yesno | no / yes | +1.038 / +1.396 | +0.885 / +1.837 | +1.073 / +1.434 | +4.233 / +0.644 | TAK / TAK / nie |
| `L46N3233` | yesno | no / yes | -0.022 / -0.024 | -0.018 / +0.003 | +1.111 / +0.993 | +1.138 / +1.329 | nie / TAK / nie |
| `L46N8225` | yesno | no / yes | +1.294 / +0.837 | +1.237 / +0.743 | +0.591 / -0.166 | +0.897 / -1.785 | TAK / TAK / TAK |
