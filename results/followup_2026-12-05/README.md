# LINEAGE follow-up data

- lineage_clone_shares.csv gives one row per pair per checkpoint for Yi, SOLAR and the growth pilot. The common later-copy share is abs(mean signed later effect) / (abs(mean signed earlier effect) + abs(mean signed later effect)). A second column uses the mean absolute effect per prompt and is populated for the pilot.
- yi_step0_vs_release.json and solar_step0_vs_release.json contain the source signed means (d1 and d2), joint effects (dj), and activity classes for all 15 pairs in each family.
- growth10m_ablation.json contains signed means, mean absolute effects and ratios for single and joint ablations on the same 64 panel-B prompts.
- growth10m_interaction.json records the joint-minus-sum discrepancy and direct/remainder summaries for each pair and checkpoint. The direct term uses the baseline final normalization.
- bielik_activation_archive.json contains the 42 triplet/layer aggregates for the later copies. These are child activations.
- yi_crossed_panels_and_transplant.json contains the six-neuron panel comparison and parent-direction transplant summaries.
- yi15_preflight.json records tokenizer and sampled weight checks for the ungrown Yi comparison.

Both share columns describe relative single-ablation magnitudes. Interpreting them as shares of the joint effect requires checking signs and additivity. The Yi-1.5-6B full ablation, Bielik parent activation capture, later growth checkpoints and frozen-normalization intervention require new measurements.

Run `python results/followup_2026-12-05/reproduce_clone_shares.py` from the repository root to regenerate the CSV and print the summaries. The script uses the Python standard library.
