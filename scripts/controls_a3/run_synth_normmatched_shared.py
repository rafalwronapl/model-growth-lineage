"""Exact Norm- and Amplitude-Matched Shared-Direction Control (Qwen2.5-14B -> 32B, n=27 A3 cells).

For each of the 27 A3 cells, constructs 4 shared random perturbations per prompt:
    delta_ctrl = (a / ||q||) * q_hat + sqrt(max(R^2 - (a / ||q||)^2, 0)) * u_perp,
where q_hat = q / ||q|| is the unit readout vector, a is the copy's exact direct logit write,
R = ||delta_copy|| is the copy's exact residual-stream perturbation norm, and u_perp is a
deterministic random unit vector orthogonal to q_hat shared across parent (14B) and child (32B).

Guarantees SIMULTANEOUSLY:
  1. |a_ctrl / a_copy| = 1.000000
  2. ||delta_ctrl|| / ||delta_copy|| = 1.000000

Measures in BOTH Qwen2.5-14B (parent) and Qwen2.5-32B (child):
  - r(gamma_parent_copy, gamma_child_ctrl): does matching BOTH norm and a along random directions
    recover parent gamma? (Closes norm-inflation objection.)
  - r(gamma_parent_ctrl, gamma_child_ctrl): does the SAME shared random direction transfer gamma
    across parent and child? (Separates neuron-specific wiring from general copied-block geometry.)
"""
import gc, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LIN_DIR = HERE.parent
ROOT = LIN_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_synth_writedir_a3 as SW

OUT_DIR = HERE / "normmatched_shared"
UNITS_DIR = OUT_DIR / "units"
CACHE_DIR = OUT_DIR / "cache"
RESULT_PATH = OUT_DIR / "WYNIK_NORMMATCHED_SHARED.json"
N_DRAWS = 4


def make_norm_a_matched_deltas(a_vec, copy_norms, v_sub, cell_id, n_draws=N_DRAWS):
    """Build n_draws perturbations matching BOTH exact direct write a and exact norm R."""
    P_sub, d_model = v_sub.shape
    v_norm = v_sub.norm(dim=-1).clamp_min(1e-12)  # (P_sub,)
    q_hat = v_sub / v_norm[:, None]               # (P_sub, d)
    a_par = a_vec / v_norm                        # (P_sub,) component along q_hat
    rem_sq = (copy_norms ** 2 - a_par ** 2).clamp_min(0.0)
    r_perp = torch.sqrt(rem_sq)                   # (P_sub,)

    seed = int.from_bytes(hashlib.sha256((cell_id + "::shared_v1").encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_draws):
        g = torch.from_numpy(rng.standard_normal(d_model).astype(np.float32))  # shared direction in R^d
        # Project g orthogonal to each row's q_hat
        proj = (q_hat @ g)[:, None] * q_hat
        u = g[None, :] - proj
        u_hat = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        dr = a_par[:, None] * q_hat + r_perp[:, None] * u_hat
        deltas.append(dr)
    return deltas


def run_model_side(model_name, side_tag, cells):
    from transformers import AutoTokenizer
    from atlas import decomp_pron as DP
    from atlas import paper_gen as G
    from atlas.stream_redundancy import Shim

    model_dir = ROOT / "models" / model_name
    todo = [c for c in cells if not (UNITS_DIR / f"{c['cell_id']}_{side_tag}.json").exists()]
    SW.log(f"[{side_tag} {model_name}] {len(cells) - len(todo)}/{len(cells)} done, {len(todo)} remaining")
    if not todo:
        return

    shim = Shim(AutoTokenizer.from_pretrained(model_dir))
    S = DP.Stream(model_dir)
    by_task = {}
    for c in todo:
        by_task.setdefault(c["task"], []).append(c)

    for task, task_cells in sorted(by_task.items()):
        SW.guard()
        rows = G.build_rows(shim, task, seed=SW.SEED_A3_PROMPTS, per_class=SW.PER_CLASS)
        cls_arr = np.array([r["cls"] for r in rows])
        l_key = "layer_parent" if side_tag == "parent" else "layer"
        tlayers = sorted({c[l_key] for c in task_cells})
        spec = dict(n_ctrl=0, _key=DP.sha(dict(task=task, tlayers=tlayers, seed=SW.SEED_A3_PROMPTS, per=SW.PER_CLASS)), _model=model_name)
        cache_f = CACHE_DIR / f"base_{model_name}_{task}.pt"
        C = DP.base_pass(S, rows, tlayers, {l: [] for l in tlayers}, spec, cache_f)

        for l0 in tlayers:
            SW.guard()
            S.load(l0)
            Wd = S.layer.mlp.down_proj.weight.detach().clone()
            for c in [x for x in task_cells if x[l_key] == l0]:
                t0 = time.time()
                idx = np.where(cls_arr == c["cls"])[0]
                idx_t = torch.tensor(idx, dtype=torch.long)
                du_sub = C["du"][idx_t]
                v_sub = SW.readout_vectors(S.g, du_sub, C["var_fin"][idx_t], S.eps)

                h_n = C["act"][l0][idx_t, c["neuron"]]
                w_copy = Wd[:, c["neuron"]]
                delta_exact = -h_n[:, None] * w_copy[None, :]
                a_exact_pp = SW.direct_a_from_delta(delta_exact, v_sub)
                copy_norms = delta_exact.norm(dim=-1)

                ctrl_deltas = make_norm_a_matched_deltas(a_exact_pp, copy_norms, v_sub, c["cell_id"], N_DRAWS)
                delta_list = [delta_exact] + ctrl_deltas
                d_mat, kv_chk = SW.run_group_deltas(S, C, l0, delta_list, idx, chunk_rows=SW.CHUNK_ROWS, tol=SW.TOL)

                a_mean = float(a_exact_pp.mean())
                d_exact = float(d_mat[0].mean())
                gamma_exact = float(1.0 - d_exact / a_mean)

                draw_gammas, a_ratios, n_ratios = [], [], []
                for k_i in range(N_DRAWS):
                    ak = SW.direct_a_from_delta(ctrl_deltas[k_i], v_sub)
                    dk = float(d_mat[1 + k_i].mean())
                    ak_m = float(ak.mean())
                    draw_gammas.append(float(1.0 - dk / ak_m))
                    a_ratios.append(float(abs(ak_m / a_mean)))
                    n_ratios.append(float((ctrl_deltas[k_i].norm(dim=-1) / copy_norms.clamp_min(1e-12)).mean()))

                unit = dict(
                    cell_id=c["cell_id"],
                    side=side_tag,
                    model=model_name,
                    layer=int(l0),
                    neuron=int(c["neuron"]),
                    task=c["task"],
                    cls=c["cls"],
                    a_exact=a_mean,
                    d_exact=d_exact,
                    gamma_exact=gamma_exact,
                    draw_gammas=draw_gammas,
                    gamma_ctrl_mean=float(np.mean(draw_gammas)),
                    gamma_ctrl_median=float(np.median(draw_gammas)),
                    a_ratio_mean=float(np.mean(a_ratios)),
                    norm_ratio_mean=float(np.mean(n_ratios)),
                    kv_chk=kv_chk,
                    sec=round(time.time() - t0, 1),
                )
                SW.jdump(UNITS_DIR / f"{c['cell_id']}_{side_tag}.json", unit)
                SW.log(
                    f"[{side_tag}] {c['cell_id']} L{l0} | g_exact={gamma_exact:+.3f} "
                    f"g_ctrl={unit['gamma_ctrl_mean']:+.3f} | a_rat={unit['a_ratio_mean']:.6f} "
                    f"n_rat={unit['norm_ratio_mean']:.6f} ({unit['sec']}s)"
                )
            del Wd
            gc.collect()
        del C
        gc.collect()
    del S
    gc.collect()


def analyze(cells):
    rows = []
    for c in cells:
        up = SW.jload(UNITS_DIR / f"{c['cell_id']}_parent.json")
        uc = SW.jload(UNITS_DIR / f"{c['cell_id']}_child.json")
        rows.append(dict(
            cell_id=c["cell_id"],
            layer_parent=up["layer"],
            layer_child=uc["layer"],
            task=c["task"],
            cls=c["cls"],
            g_par_exact=up["gamma_exact"],
            g_chi_exact=uc["gamma_exact"],
            g_par_ctrl=up["gamma_ctrl_mean"],
            g_chi_ctrl=uc["gamma_ctrl_mean"],
            g_par_draws=up["draw_gammas"],
            g_chi_draws=uc["draw_gammas"],
            a_rat_par=up["a_ratio_mean"],
            a_rat_chi=uc["a_ratio_mean"],
            n_rat_par=up["norm_ratio_mean"],
            n_rat_chi=uc["norm_ratio_mean"],
        ))

    def corr_stats(sub):
        gp = np.array([r["g_par_exact"] for r in sub])
        gc_ = np.array([r["g_chi_exact"] for r in sub])
        gpc = np.array([r["g_par_ctrl"] for r in sub])
        gcc = np.array([r["g_chi_ctrl"] for r in sub])
        per_draw_shared = [
            float(np.corrcoef([r["g_par_draws"][k] for r in sub], [r["g_chi_draws"][k] for r in sub])[0, 1])
            for k in range(N_DRAWS)
        ]
        per_draw_p2c = [
            float(np.corrcoef(gp, [r["g_chi_draws"][k] for r in sub])[0, 1])
            for k in range(N_DRAWS)
        ]
        return dict(
            n=len(sub),
            r_exact_copy=float(np.corrcoef(gp, gc_)[0, 1]),
            r_par_exact_vs_chi_ctrl=float(np.corrcoef(gp, gcc)[0, 1]),
            r_par_exact_vs_chi_ctrl_per_draw=per_draw_p2c,
            med_abs_diff_exact=float(np.median(np.abs(gc_ - gp))),
            med_abs_diff_par_vs_chi_ctrl=float(np.median(np.abs(gcc - gp))),
            r_shared_ctrl_par_vs_chi=float(np.corrcoef(gpc, gcc)[0, 1]),
            r_shared_ctrl_per_draw=per_draw_shared,
            med_abs_diff_shared_ctrl=float(np.median(np.abs(gcc - gpc))),
            mean_g_par_ctrl=float(np.mean(gpc)),
            mean_g_chi_ctrl=float(np.mean(gcc)),
        )

    all_s = corr_stats(rows)
    no_l63 = corr_stats([r for r in rows if r["layer_child"] != 63])
    out = dict(
        created=time.strftime("%F %T"),
        n_draws=N_DRAWS,
        norm_ratio_range_child=[min(r["n_rat_chi"] for r in rows), max(r["n_rat_chi"] for r in rows)],
        a_ratio_range_child=[min(r["a_rat_chi"] for r in rows), max(r["a_rat_chi"] for r in rows)],
        stats_all=all_s,
        stats_no_l63=no_l63,
        cells=rows,
    )
    SW.jdump(RESULT_PATH, out)
    print("=== SUMMARY (ALL n=27) ===", json.dumps(all_s, indent=2), flush=True)
    print("=== SUMMARY (NO L63 n=24) ===", json.dumps(no_l63, indent=2), flush=True)


def main():
    SW.lowprio()
    SW.install_nommap()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    UNITS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cells, _ = SW.load_a3_cells()
    run_model_side("Qwen2.5-14B", "parent", cells)
    run_model_side("Qwen2.5-32B", "child", cells)
    analyze(cells)
    SW.log("NORMMATCHED SHARED CONTROL COMPLETE.")


if __name__ == "__main__":
    main()
