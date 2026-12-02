"""B1 (v18): draw-level correlations for the matched random control.

Reads the existing 27-cell summary (no model, CPU only) and reports
 - same draw in parent and child (i == j),
 - different draws, parent draw i vs child draw j (i != j),
 - two draws within one model (parent; child),
 - median across-draw SD of gamma within a cell.
Standard library only. Usage:
    python -I b1_draw_correlations.py <WYNIK_NORMMATCHED_SHARED.json> <out.json>
"""
import json
import math
import statistics
import sys


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def main(src, out):
    with open(src, encoding="utf-8") as f:
        d = json.load(f)
    cells = d["cells"]
    k = d["n_draws"]
    par = [[c["g_par_draws"][i] for c in cells] for i in range(k)]
    chi = [[c["g_chi_draws"][i] for c in cells] for i in range(k)]
    assert all(len(c["g_par_draws"]) == k and len(c["g_chi_draws"]) == k for c in cells)

    same = [pearson(par[i], chi[i]) for i in range(k)]
    diff = {f"par{i}_chi{j}": pearson(par[i], chi[j])
            for i in range(k) for j in range(k) if i != j}
    within_par = {f"{i}_{j}": pearson(par[i], par[j])
                  for i in range(k) for j in range(i + 1, k)}
    within_chi = {f"{i}_{j}": pearson(chi[i], chi[j])
                  for i in range(k) for j in range(i + 1, k)}
    sd_par = [statistics.stdev(c["g_par_draws"]) for c in cells]
    sd_chi = [statistics.stdev(c["g_chi_draws"]) for c in cells]
    mean_par = [sum(c["g_par_draws"]) / k for c in cells]
    mean_chi = [sum(c["g_chi_draws"]) / k for c in cells]

    def rng(v):
        v = list(v)
        return [min(v), max(v)]

    res = {
        "source": src.replace("\\", "/"),
        "n_cells": len(cells),
        "n_draws": k,
        "same_draw_parent_child_r": same,
        "same_draw_range": rng(same),
        "different_draw_parent_i_child_j_r": diff,
        "different_draw_n": len(diff),
        "different_draw_range": rng(diff.values()),
        "within_parent_draw_pairs_r": within_par,
        "within_parent_range": rng(within_par.values()),
        "within_child_draw_pairs_r": within_chi,
        "within_child_range": rng(within_chi.values()),
        "within_model_range_both": rng(list(within_par.values()) + list(within_chi.values())),
        "median_sd_across_draws_parent": statistics.median(sd_par),
        "median_sd_across_draws_child": statistics.median(sd_chi),
        "median_sd_across_draws_pooled": statistics.median(sd_par + sd_chi),
        "r_mean_over_draws_parent_vs_child": pearson(mean_par, mean_chi),
        "stored_r_shared_ctrl_par_vs_chi": d["stats_all"]["r_shared_ctrl_par_vs_chi"],
        "stored_r_shared_ctrl_per_draw": d["stats_all"]["r_shared_ctrl_per_draw"],
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
