# Model Growth Lineage — Replication Package

Code, frozen experimental manifests, and verified result summaries for:

> **What Survives Model Growth? Causal Continuity and Downstream Compensation of Copied Neurons**  
> Rafał Wrona (2026)

This repository contains **code, frozen manifests, and machine-readable JSON results only** (no model weights and no manuscript PDF/LaTeX sources).

## Repository Structure

```text
model-growth-lineage/
├── manifests/              # Frozen experimental specifications (SHA-256 / Z1–Z3 gates)
├── scripts/
│   ├── core/               # Shifted top-block causal ablation, compensation (gamma), and budget scripts
│   ├── midblock_yi/        # Duplicated middle-block DUS test: Yi-6B -> Yi-9B
│   ├── midblock_solar/     # Duplicated middle-block DUS test: Mistral-7B -> SOLAR-10.7B
│   └── controls_a3/        # Synthetic write-direction control & mean-ablation sanity check
└── results/
    ├── core/               # Verified summary JSONs for E0, E3, E3b, specificity, and budget ceiling
    ├── midblock_yi/        # Yi-6B -> Yi-9B duplicated middle-block results (36/36 units)
    ├── midblock_solar/     # Mistral-7B -> SOLAR-10.7B duplicated middle-block results (36/36 units)
    └── controls_a3/        # Synthetic write-direction & mean-ablation verified results (Qwen2.5-14B -> 32B)
```

## Key Experimental Modules & Verified Results

1. **Shifted Top-Block Continuity & Downstream Compensation (`scripts/core/`, `results/core/`):**
   - Causal ablation and direct logit attribution ($d = a + b$, $\gamma = 1 - d/a$) across grown model pairs (`Qwen2.5-14B -> 32B`, `Qwen3-14B -> 32B`, `Yi-6B -> 9B`, `Mistral-7B -> SOLAR-10.7B`, `Qwen3.5`, `Falcon3`).
   - Within-neuron polarity flip analysis, matched-control specificity, and equal-budget parent-atlas vs. child-first DLA comparison.
2. **Duplicated Middle-Block Clone Interaction (`scripts/midblock_yi/`, `scripts/midblock_solar/`):**
   - Joint vs. single-clone ablations (`clone_1` at layer $L$, `clone_2` at layer $L+\Delta$, and joint `clone_1 + clone_2`) across 30 parent-selected clone pairs in two independent depth-upscaled (DUS) families:
     - `Yi-6B -> Yi-9B` (`results/midblock_yi/WYNIK_MIDBLOCK_YI.json`): 9/15 active pairs in child, **9/9 (100%)** unilateral winner-take-all silencing (**8/9** `clone_1` silenced in favor of later `clone_2`), 0/9 split, **0/9** OR-gate.
     - `Mistral-7B -> SOLAR-10.7B` (`results/midblock_solar/WYNIK_MIDBLOCK_SOLAR.json`): 14/15 active pairs in child, **10/14 (71%)** unilateral winner-take-all silencing (**10/10 = 100%** `clone_1` silenced in favor of later `clone_2`), **4/14 (29%)** additive function split (all 4 in `num_close`), **0/14** OR-gate.
   - Combined: **0/23** OR-gate redundancy; **19/23 (83%)** winner-take-all silencing, with **18/19 (95%)** silencing the earlier `clone_1` in favor of the later `clone_2`.
3. **Methodological Controls (`scripts/controls_a3/`, `results/controls_a3/`):**
   - **Synthetic write-direction injection (`synth_writedir_WYNIK_SYNTH_WRITEDIR.json`, Qwen2.5-32B, $n=27$):** exact amplitude match $|a_{\mathrm{ctrl}}/a_{\mathrm{copy}}| \in [0.999991, 1.000003]$; `copy_dir_exact` $r = 0.956$ (layer-demeaned $r = 0.967, p = 0.0001$) vs. `matched_a_random_wdown` $r = 0.020$ ($p = 0.974$) and `shuffled_wdown_dir` $r = -0.072$ ($p = 0.546$).
   - **Mean-ablation sanity check (`mean_ablation_WYNIK_MEAN_ABL.json`, Qwen2.5-14B -> 32B, $n=27$):** mean-ablation $\gamma$ transfer $r = 0.957$ (layer-demeaned $r = 0.969, p = 0.0001$, matching zero-ablation $r = 0.956$), 6/6 within-neuron polarity-shift sign agreement (`L44N4272`: $+1.082/-0.394 \to +1.088/-0.371$).

## License

MIT License — see `LICENSE`.
