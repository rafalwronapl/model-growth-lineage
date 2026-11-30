"""Eksperyment 1: Syntetyczna kontrola kierunku zapisu (w_down write-direction control) na 27 komórkach A3 (Qwen2.5-32B).

Wstrzykuje bezpośrednio w strumień rezydualny na wyjściu MLP warstwy L_child trzy warunki dla każdej
z 27 włączonych komórek z analysis/atlas/heavy_1110/A3/result.json:
  1. copy_dir_exact          : Δr_i = -h_{n,i} * w_down_n (identyczne z zero-ablacją; kontrola < 1e-4).
  2. matched_a_random_wdown  : 8 losowań kombinacji 2-4 losowych kolumn W_down tej samej warstwy,
                               przeskalowanych dokładnie do |a_ctrl / a_copy| = 1.00.
  3. shuffled_wdown_dir      : kierunek w_down z innej komórki A3 przeskalowany dokładnie do tego samego a_i.

Tryby:
  python run_synth_writedir_a3.py --selftest     # lekki test na mini-modelu FP32 (bez Qwen2.5)
  python run_synth_writedir_a3.py --run          # pełny pomiar na Qwen2.5-32B (wznawialny)
  python run_synth_writedir_a3.py --analyze-only # przeliczenie WYNIK_SYNTH_WRITEDIR.json i RAPORT.md z units/
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("ATLAS_THREADS", "3")
os.environ.setdefault("ATLAS_WEIGHTS_NOMMAP", "1")

if os.name == "nt":
    _py_dir = Path(sys.executable).resolve().parent
    _dll_dirs = [
        _py_dir,
        _py_dir / "Library" / "bin",
        _py_dir / "Library" / "mingw-w64" / "bin",
        _py_dir / "Library" / "usr" / "bin",
        _py_dir / "Scripts",
    ]
    _extra = [str(d) for d in _dll_dirs if d.exists()]
    if _extra:
        os.environ["PATH"] = os.pathsep.join(_extra) + os.pathsep + os.environ.get("PATH", "")
        for _d in _extra:
            try:
                os.add_dll_directory(_d)
            except Exception:
                pass

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LIN_DIR = HERE.parent
ROOT = LIN_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

A3_RESULT_PATH = ROOT / "analysis" / "atlas" / "heavy_1110" / "A3" / "result.json"
CHILD_MODEL = "Qwen2.5-32B"
SEED_A3_PROMPTS = 11
PER_CLASS = 60
N_RANDOM_DRAWS = 8
MIN_COS_SCALE = 1e-4
TWIN_OFFSET_QWEN25 = 13824
CHUNK_ROWS = int(os.environ.get("STREAM_CHUNK_ROWS", "1200"))
TOL = 2e-3
THREADS = min(4, max(2, int(os.environ.get("ATLAS_THREADS", "3"))))
RAM_PAUSE_GB = float(os.environ.get("RAM_PAUSE_GB", "1.0"))
DISK_PAUSE_GB = float(os.environ.get("DISK_PAUSE_GB", "4.0"))

UNITS_DIR = HERE / "units"
CACHE_DIR = HERE / "cache"
RESULT_PATH = HERE / "WYNIK_SYNTH_WRITEDIR.json"
REPORT_PATH = HERE / "RAPORT.md"
STOP_PATH = HERE / "STOP"
PROTOCOL_VERSION = "synth_writedir_a3_v1"


class StopRun(Exception):
    """Wyjście zatrzymane czysto (STOP lub próg zasobów)."""


def log(*args):
    msg = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(a) for a in args)
    print(msg, flush=True)


def jdump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True, default=float), encoding="utf-8")
    os.replace(tmp, path)


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def lowprio():
    torch.set_num_threads(THREADS)
    os.environ["ATLAS_THREADS"] = str(THREADS)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as exc:
        log("nice failed:", exc)


def free_gb():
    import psutil
    return psutil.virtual_memory().available / (2 ** 30)


def disk_gb(path=HERE):
    import shutil
    return shutil.disk_usage(path).free / (2 ** 30)


def guard(stop_path=STOP_PATH, check_dir=HERE):
    if Path(stop_path).exists():
        raise StopRun("plik STOP obecny")
    while free_gb() < RAM_PAUSE_GB or disk_gb(check_dir) < DISK_PAUSE_GB:
        log(f"RAM {free_gb():.2f} GiB / dysk {disk_gb(check_dir):.2f} GiB poniżej progu — pauza 60s")
        time.sleep(60)
        if Path(stop_path).exists():
            raise StopRun("plik STOP obecny")


def install_nommap():
    from atlas import nommap_e3
    installed = nommap_e3.install(force=False)
    log(f"ATLAS_WEIGHTS_NOMMAP={os.environ.get('ATLAS_WEIGHTS_NOMMAP')} (nommap_installed={installed})")
    return installed


def parse_neuron(name):
    l_str, n_str = name[1:].split("N")
    return int(l_str), int(n_str)


def load_a3_cells(path=A3_RESULT_PATH):
    """Wczytuje 27 włączonych komórek A3 z analysis/atlas/heavy_1110/A3/result.json."""
    raw = jload(path)
    cells = [c for c in raw["cells"] if c.get("included")]
    out = []
    for idx, c in enumerate(cells, 1):
        l_p, n_p = parse_neuron(c["pair"])
        l_c, n_c = parse_neuron(c["copy"])
        assert n_p == n_c and l_c == int(c["layer"]), c
        cid = f"C{idx:02d}_{c['copy']}_{c['task']}_{c['cls']}"
        out.append(dict(
            cell_id=cid,
            cell_index=idx,
            pair=c["pair"],
            copy=c["copy"],
            concept=c["concept"],
            task=c["task"],
            cls=c["cls"],
            layer_parent=l_p,
            layer=l_c,
            neuron=n_c,
            a_parent=float(c["a_parent"]),
            a_copy_a3=float(c["a_copy"]),
            d_parent=float(c["d_parent"]),
            d_copy_a3=float(c["d_copy"]),
            r_parent=float(c["r_parent"]),
            r_copy_a3=float(c["r_copy"]),
            se_r_parent=float(c["se_r_parent"]) if c.get("se_r_parent") is not None else None,
            se_r_copy_a3=float(c["se_r_copy"]) if c.get("se_r_copy") is not None else None,
        ))
    return out, raw.get("frozen_sha256")


# ------------------------------------------------------------------ geometria zapisu i wstrzykiwanie Δr
def readout_vectors(g, du, var_fin, eps):
    """Efektywny wektor odczytu v_i = (g * du_i) / sqrt(var_fin_i + eps) -> (P_sub, d)."""
    return (g[None, :] * du) * torch.rsqrt(var_fin + eps)[:, None]


def direct_a_from_delta(delta_r, v):
    """Bezpośredni wpływ na logit przy zamrożonym mianowniku końcowej normy: Δr_i · v_i -> (P_sub,)."""
    return (delta_r * v).sum(dim=-1)


def scale_dir_to_exact_a(u_hat, a_target, v, min_cos=MIN_COS_SCALE):
    """Skaluje wektor jednostkowy u_hat na każdym wierszu tak, by Δr_i · v_i == a_target_i dokładnie."""
    u_hat = u_hat / u_hat.norm().clamp_min(1e-12)
    s = v @ u_hat
    v_norm = v.norm(dim=-1).clamp_min(1e-12)
    active = a_target.abs() > 1e-12
    if active.any():
        cos_abs = s[active].abs() / v_norm[active]
        min_c = float(cos_abs.min())
        if min_c < min_cos:
            return None, dict(min_cos=min_c)
    else:
        min_c = 1.0
    safe_s = torch.where(active, s, torch.ones_like(s))
    scale = torch.where(active, a_target / safe_s, torch.zeros_like(a_target))
    delta_r = scale[:, None] * u_hat[None, :]
    return delta_r, dict(min_cos=min_c, max_abs_scale=float(scale.abs().max()))


def sample_random_wdown_draws(
    Wd,
    n_copy,
    a_copy_vec,
    v,
    copy_delta_norms,
    seed,
    n_draws=N_RANDOM_DRAWS,
    twin_offset=TWIN_OFFSET_QWEN25,
    extra_excl=(),
):
    """Losuje n_draws kombinacji 2-4 kolumn W_down warstwy i skaluje dokładnie do a_i == a_copy_i."""
    _, ff = Wd.shape
    excl = {int(n_copy)} | {int(x) for x in extra_excl if 0 <= int(x) < ff}
    if twin_offset and 0 <= n_copy + twin_offset < ff:
        excl.add(int(n_copy + twin_offset))
    pool = np.array([j for j in range(ff) if j not in excl], dtype=np.int64)
    if len(pool) < 4:
        pool = np.array([j for j in range(ff) if j != int(n_copy)], dtype=np.int64)
    assert len(pool) >= 2, f"Za mała pula kolumn W_down: {len(pool)}"

    rng = np.random.default_rng(seed)
    draws = []
    copy_norms_safe = copy_delta_norms.clamp_min(1e-12)
    for draw_idx in range(n_draws):
        accepted = None
        for _attempt in range(256):
            k_cols = int(rng.integers(2, min(5, len(pool) + 1)))
            cols = rng.choice(pool, size=k_cols, replace=False)
            weights = rng.normal(size=k_cols).astype(np.float32)
            if float(np.linalg.norm(weights)) < 1e-6:
                continue
            w_t = torch.from_numpy(weights)
            vec = Wd[:, cols] @ w_t
            vec_norm = float(vec.norm())
            if vec_norm < 1e-9:
                continue
            u_hat = vec / vec_norm
            delta_r, info = scale_dir_to_exact_a(u_hat, a_copy_vec, v, min_cos=MIN_COS_SCALE)
            if delta_r is None:
                continue
            nr = (delta_r.norm(dim=-1) / copy_norms_safe)
            accepted = dict(
                draw_idx=draw_idx,
                cols=[int(c) for c in cols],
                weights=[float(w) for w in weights],
                u_hat=u_hat,
                delta_r=delta_r,
                min_cos=info["min_cos"],
                norm_ratio_mean=float(nr.mean()),
                norm_ratio_median=float(nr.median()),
            )
            break
        if accepted is None:
            raise RuntimeError(f"Nie udało się wylosować niedegenerowanego kierunku W_down dla próby {draw_idx}")
        draws.append(accepted)
    return draws


def read_target_wdown_columns(model_dir, layer_neurons):
    """Odczytuje wyłącznie żądane kolumny W_down dla listy (layer, neuron) bez trzymania pełnych macierzy."""
    from atlas.weights_nommap import WeightsNoMmap
    from atlas.stream_redundancy import Weights as MmapWeights

    use_nommap = os.environ.get("ATLAS_WEIGHTS_NOMMAP") == "1"
    W = WeightsNoMmap(model_dir) if use_nommap else MmapWeights(model_dir)
    by_layer = {}
    for l, n in sorted(set(layer_neurons)):
        by_layer.setdefault(int(l), []).append(int(n))
    out = {}
    for l, ns in by_layer.items():
        Wd = W.get(f"model.layers.{l}.mlp.down_proj.weight")
        for n in ns:
            out[(l, n)] = Wd[:, n].detach().clone()
        del Wd
    del W
    gc.collect()
    return out


def assign_shuffled_partners(cells, w_cols_by_ln, du_mean_by_cell, seed=20261129):
    """Dobiera deterministyczną permutację/partnera z innej komórki A3 (różny neuron, preferowane inne zadanie)."""
    rng = np.random.default_rng(seed)
    n_cells = len(cells)
    order = rng.permutation(n_cells).tolist()
    partners = {}
    for i, c in enumerate(cells):
        du_m = du_mean_by_cell[c["cell_id"]]
        du_hat = du_m / du_m.norm().clamp_min(1e-12)
        candidates = []
        for pass_mode in (0, 1):  # 0: różne zadanie + różny neuron; 1: dowolny różny neuron
            for j in order:
                cj = cells[j]
                if cj["pair"] == c["pair"]:
                    continue
                if pass_mode == 0 and cj["task"] == c["task"]:
                    continue
                w_j = w_cols_by_ln[(cj["layer"], cj["neuron"])]
                cos_r = abs(float((w_j / w_j.norm().clamp_min(1e-12)) @ du_hat))
                if cos_r >= MIN_COS_SCALE:
                    candidates.append((j, cos_r))
            if candidates:
                break
        if not candidates:
            # awaryjnie najlepszy |cos| spośród innych neuronów A3
            best = max(
                [(j, abs(float((w_cols_by_ln[(cells[j]["layer"], cells[j]["neuron"])] / w_cols_by_ln[(cells[j]["layer"], cells[j]["neuron"])].norm().clamp_min(1e-12)) @ du_hat)))
                 for j in range(n_cells) if cells[j]["pair"] != c["pair"]],
                key=lambda x: x[1],
            )
            candidates.append(best)
        pick_j, _ = candidates[i % len(candidates)]
        partners[c["cell_id"]] = cells[pick_j]
    return partners


# ------------------------------------------------------------------ strumieniowanie bezpośrednich perturbacji Δr
def run_group_deltas(S, C, l0, delta_list, row_idx, chunk_rows=CHUNK_ROWS, tol=TOL):
    """Wstrzykuje listę tensorów Δr [(P_sub, d), ...] na wyjściu MLP warstwy l0 i strumieniuje l0+1..S.L-1."""
    row_idx_t = torch.as_tensor(row_idx, dtype=torch.long)
    P_sub = len(row_idx_t)
    V = len(delta_list)
    hout = (C["hin"][l0 + 1] if l0 + 1 < S.L else C["hfin"])[row_idx_t]
    X = torch.stack([hout + dr for dr in delta_list])  # (V, P_sub, d)

    local_map = {int(orig_i): pos for pos, orig_i in enumerate(row_idx_t.tolist())}
    sub_by = {}
    for T, orig_list in C["by"].items():
        pos_in_T, loc_idx, orig_sub = [], [], []
        for pos_t, orig_i in enumerate(orig_list):
            if orig_i in local_map:
                pos_in_T.append(pos_t)
                loc_idx.append(local_map[orig_i])
                orig_sub.append(orig_i)
        if loc_idx:
            sub_by[T] = (
                torch.tensor(pos_in_T, dtype=torch.long),
                torch.tensor(loc_idx, dtype=torch.long),
                torch.tensor(orig_sub, dtype=torch.long),
            )

    check = []
    with torch.inference_mode():
        for l in range(l0 + 1, S.L):
            S.load(l)
            for T, (pos_in_T, loc_idx, orig_sub) in sub_by.items():
                Kb_all, Vb_all = C["kv"][l][T]
                Kb = Kb_all[pos_in_T]
                Vb = Vb_all[pos_in_T]
                xb = C["hin"][l][orig_sub]
                yb, _, _ = S.step_last(xb, Kb, Vb, T)
                ref = (C["hin"][l + 1] if l + 1 < S.L else C["hfin"])[orig_sub]
                err = float((yb - ref).abs().max())
                scale = float(ref.abs().max())
                check.append(dict(layer=l, T=T, max_abs_diff=err, ref_max=scale))
                if err > tol * (1.0 + scale):
                    raise RuntimeError(f"KV-step self-check failed L{l} T={T}: {err} vs ref_max {scale}")

                P_T = len(loc_idx)
                k = max(1, chunk_rows // P_T)
                for v0 in range(0, V, k):
                    vs = list(range(v0, min(V, v0 + k)))
                    R = len(vs) * P_T
                    x = X[vs][:, loc_idx].reshape(R, S.d)
                    y, _, _ = S.step_last(
                        x,
                        Kb.repeat(len(vs), 1, 1),
                        Vb.repeat(len(vs), 1, 1),
                        T,
                        frozen=None,
                        bvar=None,
                    )
                    X[vs[0]:vs[-1] + 1, loc_idx] = y.view(len(vs), P_T, S.d)
        du_sub = C["du"][row_idx_t]
        M = torch.stack([S.margin(X[i], du_sub, None) for i in range(V)])
        d_full = M - C["margin_base"][row_idx_t][None, :]
    return d_full, check


def gamma_with_se(d_vec, a_vec, blocks, B=300, seed=1011):
    d_arr = np.asarray(d_vec, dtype=np.float64)
    a_arr = np.asarray(a_vec, dtype=np.float64)
    am = float(a_arr.mean())
    dm = float(d_arr.mean())
    gamma = float(1.0 - dm / am) if abs(am) > 1e-12 else None
    bl = np.asarray(blocks)
    ub = np.unique(bl)
    ix = {u: np.where(bl == u)[0] for u in ub}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(B):
        ii = np.concatenate([ix[u] for u in rng.choice(ub, len(ub))])
        aa = a_arr[ii].mean()
        if abs(aa) > 1e-12:
            boot.append(1.0 - d_arr[ii].mean() / aa)
    se = float(np.std(boot)) if len(boot) > 2 else None
    return dm, am, gamma, se


def unit_spec_sha(cell):
    return sha_obj(dict(
        protocol=PROTOCOL_VERSION,
        cell_id=cell["cell_id"],
        pair=cell["pair"],
        copy=cell["copy"],
        task=cell["task"],
        cls=cell["cls"],
        layer=cell["layer"],
        neuron=cell["neuron"],
        n_draws=N_RANDOM_DRAWS,
        seed_prompts=SEED_A3_PROMPTS,
        per_class=PER_CLASS,
        min_cos=MIN_COS_SCALE,
    ))


# ------------------------------------------------------------------ statystyka i raportowanie
def compute_corr_suite(records, key_gamma, np_null=10000, seed=20261109):
    """Liczy Pearson r, Spearman rho, null w obrębie zadania, layer-demeaned r i medianę |Δγ|."""
    from scipy.stats import pearsonr, spearmanr

    valid = [x for x in records if x.get(key_gamma) is not None and x.get("r_parent") is not None]
    n = len(valid)
    if n < 3:
        return dict(n=n, error="za mało komórek")

    rp = np.array([x["r_parent"] for x in valid], dtype=np.float64)
    rc = np.array([x[key_gamma] for x in valid], dtype=np.float64)
    rc_exact = np.array([x["gamma_copy_exact"] for x in valid], dtype=np.float64)

    obs_p = float(pearsonr(rp, rc)[0]) if np.std(rp) > 0 and np.std(rc) > 0 else 0.0
    obs_s = float(spearmanr(rp, rc)[0]) if np.std(rp) > 0 and np.std(rc) > 0 else 0.0

    rng = np.random.default_rng(seed)
    where = {(x["task"], x["pair"], x["cls"]): i for i, x in enumerate(valid)}
    strat, tp = {}, {}
    for i, x in enumerate(valid):
        strat.setdefault((x["task"], x["cls"]), []).append(i)
        L = tp.setdefault(x["task"], [])
        if x["pair"] not in L:
            L.append(x["pair"])

    null = []
    for _ in range(np_null):
        pm = {t: dict(zip(ps, rng.permutation(ps))) for t, ps in tp.items()}
        perm = []
        for x in valid:
            j = where.get((x["task"], pm[x["task"]][x["pair"]], x["cls"]))
            if j is None:
                j = int(rng.choice(strat[(x["task"], x["cls"])]))
            perm.append(j)
        null.append(pearsonr(rp, rc[perm])[0] if np.std(rc[perm]) > 0 else 0.0)
    null = np.nan_to_num(np.array(null))
    p_task = float((np.sum(null >= obs_p) + 1) / (len(null) + 1))

    diff = np.abs(rc - rp)
    gap_vs_copy = np.abs(rc - rp) - np.abs(rc_exact - rp)
    units = sorted({x["pair"] for x in valid})
    ix = {u: [i for i, x in enumerate(valid) if x["pair"] == u] for u in units}
    bs_diff, bs_gap, bc = [], [], []
    for _ in range(2000):
        ii = np.concatenate([ix[u] for u in rng.choice(units, len(units))])
        bs_diff.append(np.median(diff[ii]))
        bs_gap.append(np.mean(gap_vs_copy[ii]))
        if len(set(ii)) > 2 and np.std(rp[ii]) > 0 and np.std(rc[ii]) > 0:
            bc.append(pearsonr(rp[ii], rc[ii])[0])

    lay = np.array([x["layer"] for x in valid])
    rpd, rcd = rp.copy(), rc.copy()
    for l_ in np.unique(lay):
        mk = lay == l_
        rpd[mk] -= rp[mk].mean()
        rcd[mk] -= rc[mk].mean()
    obs_l = float(pearsonr(rpd, rcd)[0]) if np.std(rpd) > 0 and np.std(rcd) > 0 else 0.0
    play = {x["pair"]: x["layer"] for x in valid}
    ptask = {x["pair"]: x["task"] for x in valid}
    cand = {u: [v for v in play if v != u and ptask[v] == ptask[u] and abs(play[v] - play[u]) <= 1] for u in play}
    nl_d = []
    for _ in range(np_null):
        pm = {u: (cand[u][int(rng.integers(len(cand[u])))] if cand[u] else u) for u in play}
        perm = []
        for x in valid:
            j = where.get((x["task"], pm[x["pair"]], x["cls"]))
            if j is None:
                pool = [k for k in strat[(x["task"], x["cls"])] if abs(valid[k]["layer"] - x["layer"]) <= 1] or strat[(x["task"], x["cls"])]
                j = int(rng.choice(pool))
            perm.append(j)
        nl_d.append(pearsonr(rpd, rcd[perm])[0] if np.std(rcd[perm]) > 0 and np.std(rpd) > 0 else 0.0)
    nl_d = np.nan_to_num(np.array(nl_d))
    p_l = float((np.sum(nl_d >= obs_l) + 1) / (len(nl_d) + 1))

    return dict(
        n=n,
        n_pairs=len(units),
        pearson=obs_p,
        spearman=obs_s,
        pearson_se_pair_bootstrap=float(np.std(bc)) if bc else None,
        within_task_null_p95=float(np.percentile(null, 95)),
        within_task_p=p_task,
        within_task_pass=bool(p_task < 0.05 and obs_p > np.percentile(null, 95)),
        layer_demeaned_pearson=obs_l,
        layer_null_p95=float(np.percentile(nl_d, 95)),
        layer_p=p_l,
        layer_pass=bool(p_l < 0.05 and obs_l > np.percentile(nl_d, 95)),
        median_absdiff=float(np.median(diff)),
        median_absdiff_ci95=[float(np.percentile(bs_diff, 2.5)), float(np.percentile(bs_diff, 97.5))],
        equiv_share_within_10pp=float(np.mean(diff <= 0.10)),
        mean_gap_vs_copy=float(np.mean(gap_vs_copy)),
        mean_gap_ci95=[float(np.percentile(bs_gap, 2.5)), float(np.percentile(bs_gap, 97.5))],
    )


def check_dual_class_polarity(records):
    """Sprawdza zachowanie znaku różnicy między klasami u neuronów dwuklasowych (w Qwen2.5 A3: 6 neuronów, w tym L44N4272)."""
    by_pair = {}
    for r in records:
        by_pair.setdefault(r["pair"], []).append(r)
    duals = {p: sorted(cs, key=lambda x: x["cls"]) for p, cs in sorted(by_pair.items()) if len(cs) == 2}
    details = []
    counts = dict(copy_dir_exact=0, matched_a_random_wdown=0, shuffled_wdown_dir=0)
    for p, cs in duals.items():
        c0, c1 = cs[0], cs[1]
        d_par = c0["r_parent"] - c1["r_parent"]
        row = dict(
            pair=p,
            copy=c0["copy"],
            task=c0["task"],
            classes=[c0["cls"], c1["cls"]],
            parent_gammas=[c0["r_parent"], c1["r_parent"]],
            parent_shift=float(d_par),
            conditions={},
        )
        for cond, key in (
            ("copy_dir_exact", "gamma_copy_exact"),
            ("matched_a_random_wdown", "gamma_random_wdown_mean"),
            ("shuffled_wdown_dir", "gamma_shuffled_wdown"),
        ):
            g0, g1 = c0.get(key), c1.get(key)
            if g0 is not None and g1 is not None:
                d_cond = g0 - g1
                same = bool(d_par * d_cond > 0)
                if same:
                    counts[cond] += 1
            else:
                d_cond, same = None, False
            row["conditions"][cond] = dict(gammas=[g0, g1], shift=d_cond, sign_match=same)
        details.append(row)
    return dict(
        n_dual_neurons=len(duals),
        note="W A3 (Qwen2.5) jest 6 neuronów dwuklasowych (7. w artykule to L38N11529 z Qwen3); w A3 5/6 (6/7 łącznie) zachowuje znak zmiany między klasami (wyjątek: L46N3233).",
        sign_match_counts=counts,
        neurons=details,
    )


def summarize_records(cell_units, np_null=10000):
    """Buduje kompletny słownik wyników WYNIK_SYNTH_WRITEDIR.json i treść RAPORT.md."""
    records = []
    for u in sorted(cell_units, key=lambda x: x["cell_index"]):
        draws = u["matched_a_random_wdown"]["draws"]
        records.append(dict(
            cell_id=u["cell_id"],
            cell_index=u["cell_index"],
            pair=u["pair"],
            copy=u["copy"],
            task=u["task"],
            cls=u["cls"],
            layer=u["layer"],
            r_parent=u["r_parent"],
            r_copy_a3=u["r_copy_a3"],
            gamma_copy_exact=u["copy_dir_exact"]["gamma"],
            gamma_random_wdown_mean=u["matched_a_random_wdown"]["gamma_mean"],
            gamma_random_wdown_median=u["matched_a_random_wdown"]["gamma_median"],
            gamma_shuffled_wdown=u["shuffled_wdown_dir"]["gamma"],
            a_copy_a3=u["a_copy_a3"],
            a_copy_exact=u["copy_dir_exact"]["a"],
            a_random_wdown_mean=u["matched_a_random_wdown"]["a_mean"],
            a_shuffled_wdown=u["shuffled_wdown_dir"]["a"],
            a_ratio_random=[d["a_ratio"] for d in draws],
            a_ratio_shuffled=u["shuffled_wdown_dir"]["a_ratio"],
            parity_abs_diff_gamma=u["copy_dir_exact"]["parity_vs_a3_abs_diff_gamma"],
            parity_abs_diff_d=u["copy_dir_exact"]["parity_vs_a3_abs_diff_d"],
            parity_abs_diff_a=u["copy_dir_exact"]["parity_vs_a3_abs_diff_a"],
            norm_ratio_random_mean=u["matched_a_random_wdown"]["norm_ratio_mean"],
            norm_ratio_shuffled=u["shuffled_wdown_dir"]["norm_ratio_mean"],
            shuffled_partner=u["shuffled_wdown_dir"]["partner_cell_id"],
            draws_gammas=[d["gamma"] for d in draws],
        ))

    no_l63 = [r for r in records if r["layer"] != 63]
    conds = (
        ("copy_dir_exact", "gamma_copy_exact"),
        ("matched_a_random_wdown", "gamma_random_wdown_mean"),
        ("shuffled_wdown_dir", "gamma_shuffled_wdown"),
    )
    stats_all = {cname: compute_corr_suite(records, key, np_null=np_null) for cname, key in conds}
    stats_no63 = {cname: compute_corr_suite(no_l63, key, np_null=np_null) for cname, key in conds}

    # Średnia korelacja z pojedynczych losowań (8 losowań niezależnie)
    single_draw_pearsons = []
    for k in range(len(records[0]["draws_gammas"])):
        rp = np.array([r["r_parent"] for r in records])
        gk = np.array([r["draws_gammas"][k] for r in records])
        single_draw_pearsons.append(float(np.corrcoef(rp, gk)[0, 1]) if np.std(gk) > 0 else 0.0)

    a_ratios_rand = [x for r in records for x in r["a_ratio_random"]]
    a_ratios_shuf = [r["a_ratio_shuffled"] for r in records]
    parity_g = [r["parity_abs_diff_gamma"] for r in records]
    parity_d = [r["parity_abs_diff_d"] for r in records]
    parity_a = [r["parity_abs_diff_a"] for r in records]
    polarity = check_dual_class_polarity(records)

    r_copy = stats_all["copy_dir_exact"]["pearson"]
    r_rand = stats_all["matched_a_random_wdown"]["pearson"]
    r_shuf = stats_all["shuffled_wdown_dir"]["pearson"]
    gap_rand = stats_all["matched_a_random_wdown"]["mean_gap_vs_copy"]
    if (r_copy - r_rand) >= 0.25 and gap_rand > 0.05:
        scenario = "Scenariusz A (specyficzne sprzężenie skopiowanego kierunku w_down)"
    elif abs(r_copy - r_rand) < 0.15 and abs(gap_rand) <= 0.08:
        scenario = "Scenariusz B (samonaprawa zależna głównie od projekcji na kierunek odczytu)"
    else:
        scenario = "Pośredni (częściowa przewaga kierunku kopii nad kontrolami o dopasowanym a_i)"

    return dict(
        experiment="Eksperyment 1 — Syntetyczna kontrola kierunku zapisu (w_down) na 27 komórkach A3",
        model=CHILD_MODEL,
        n_cells=len(records),
        n_cells_no_l63=len(no_l63),
        verification=dict(
            copy_dir_exact_max_abs_diff_gamma=float(max(parity_g)),
            copy_dir_exact_max_abs_diff_d=float(max(parity_d)),
            copy_dir_exact_max_abs_diff_a=float(max(parity_a)),
            copy_dir_exact_parity_pass=bool(max(parity_g) < 1e-4 and max(parity_d) < 1e-4 and max(parity_a) < 1e-4),
            random_a_ratio_min=float(min(a_ratios_rand)),
            random_a_ratio_max=float(max(a_ratios_rand)),
            shuffled_a_ratio_min=float(min(a_ratios_shuf)),
            shuffled_a_ratio_max=float(max(a_ratios_shuf)),
            a_matching_pass=bool(max(abs(x - 1.0) for x in a_ratios_rand + a_ratios_shuf) < 1e-4),
        ),
        stats_all=stats_all,
        stats_no_l63=stats_no63,
        matched_a_random_single_draw_pearsons=dict(
            values=single_draw_pearsons,
            mean=float(np.mean(single_draw_pearsons)),
            min=float(min(single_draw_pearsons)),
            max=float(max(single_draw_pearsons)),
        ),
        dual_class_polarity=polarity,
        scenario_interpretation=scenario,
        cells=records,
        units=cell_units,
        generated_at=time.strftime("%F %T"),
    )


def format_report(summary):
    sa = summary["stats_all"]
    sn = summary["stats_no_l63"]
    ver = summary["verification"]
    pol = summary["dual_class_polarity"]
    lines = [
        "# Raport: Syntetyczna kontrola kierunku zapisu (`synth_writedir_a3`)",
        "",
        f"- **Model:** `{summary['model']}` | **Komórki A3:** {summary['n_cells']} (bez L63: {summary['n_cells_no_l63']})",
        f"- **Weryfikacja `copy_dir_exact` vs zero-ablacja A3:** max |Δγ| = `{ver['copy_dir_exact_max_abs_diff_gamma']:.2e}`, max |Δd| = `{ver['copy_dir_exact_max_abs_diff_d']:.2e}`, PASS = `{ver['copy_dir_exact_parity_pass']}`",
        f"- **Dopasowanie amplitudy `|a_ctrl / a_copy|`:** random `[{ver['random_a_ratio_min']:.6f}, {ver['random_a_ratio_max']:.6f}]`, shuffled `[{ver['shuffled_a_ratio_min']:.6f}, {ver['shuffled_a_ratio_max']:.6f}]`, PASS = `{ver['a_matching_pass']}`",
        f"- **Werdykt mechanistyczny:** {summary['scenario_interpretation']}",
        "",
        "## Porównanie warunków (wszystkie komórki vs bez L63)",
        "",
        "| Zakres | Warunek | n | Pearson r(γ_parent, γ) [SE] | Spearman ρ | Layer-demeaned r (p) | Mediana |Δγ| [CI95] | Udział ±0.10 | Gap vs copy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope_lbl, st in (("Wszystkie", sa), ("Bez L63", sn)):
        for cname in ("copy_dir_exact", "matched_a_random_wdown", "shuffled_wdown_dir"):
            x = st[cname]
            if "error" in x:
                lines.append(f"| {scope_lbl} | `{cname}` | {x['n']} | — | — | — | — | — | — |")
                continue
            se_s = f"{x['pearson_se_pair_bootstrap']:.3f}" if x["pearson_se_pair_bootstrap"] is not None else "—"
            ci = x["median_absdiff_ci95"]
            lines.append(
                f"| {scope_lbl} | `{cname}` | {x['n']} | {x['pearson']:.3f} [{se_s}] | {x['spearman']:.3f} | "
                f"{x['layer_demeaned_pearson']:.3f} (p={x['layer_p']:.4f}) | {x['median_absdiff']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                f"{100 * x['equiv_share_within_10pp']:.1f}% | {x['mean_gap_vs_copy']:+.3f} |"
            )

    lines += [
        "",
        "## Zmiany polaryzacji między klasami (neurony dwuklasowe A3)",
        "",
        f"- {pol['note']}",
        f"- Zgodność znaku Δγ między klasami: `copy_dir_exact` **{pol['sign_match_counts']['copy_dir_exact']}/{pol['n_dual_neurons']}**, "
        f"`matched_a_random_wdown` **{pol['sign_match_counts']['matched_a_random_wdown']}/{pol['n_dual_neurons']}**, "
        f"`shuffled_wdown_dir` **{pol['sign_match_counts']['shuffled_wdown_dir']}/{pol['n_dual_neurons']}**.",
        "",
        "| Neuron | Zadanie | Klasy | γ_parent | γ_copy_exact | γ_random_wdown | γ_shuffled_wdown | Zgodność znaku (copy / rand / shuf) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in pol["neurons"]:
        pg = f"{d['parent_gammas'][0]:+.3f} / {d['parent_gammas'][1]:+.3f}"
        cd = d["conditions"]
        fg = lambda k: f"{cd[k]['gammas'][0]:+.3f} / {cd[k]['gammas'][1]:+.3f}" if None not in cd[k]["gammas"] else "—"
        sm = " / ".join("TAK" if cd[k]["sign_match"] else "nie" for k in ("copy_dir_exact", "matched_a_random_wdown", "shuffled_wdown_dir"))
        lines.append(f"| `{d['pair']}` | {d['task']} | {d['classes'][0]} / {d['classes'][1]} | {pg} | {fg('copy_dir_exact')} | {fg('matched_a_random_wdown')} | {fg('shuffled_wdown_dir')} | {sm} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ pełny bieg Qwen2.5-32B
def run_full():
    from transformers import AutoTokenizer
    from atlas import decomp_pron as DP
    from atlas import paper_gen as G
    from atlas.stream_redundancy import Shim

    lowprio()
    install_nommap()
    UNITS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cells, frozen_sha = load_a3_cells()
    assert len(cells) == 27, f"Oczekiwano 27 komórek A3, znaleziono {len(cells)}"

    todo = []
    for c in cells:
        uf = UNITS_DIR / f"{c['cell_id']}.json"
        if uf.exists():
            try:
                old = jload(uf)
                if old.get("done") and old.get("spec_sha") == unit_spec_sha(c):
                    continue
            except Exception:
                pass
        todo.append(c)

    log(f"synth_writedir_a3: {len(cells) - len(todo)}/{len(cells)} komórek już gotowych, pozostało {len(todo)}")
    if not todo:
        return analyze_only()

    model_dir = ROOT / "models" / CHILD_MODEL
    wcols_cache = CACHE_DIR / "a3_wdown_cols.pt"
    needed_lns = sorted({(c["layer"], c["neuron"]) for c in cells})
    if wcols_cache.exists():
        w_cols_by_ln = torch.load(wcols_cache, weights_only=False)
        if set(needed_lns) - set(w_cols_by_ln):
            w_cols_by_ln = read_target_wdown_columns(model_dir, needed_lns)
            tmp = wcols_cache.with_suffix(".tmp")
            torch.save(w_cols_by_ln, tmp)
            os.replace(tmp, wcols_cache)
    else:
        w_cols_by_ln = read_target_wdown_columns(model_dir, needed_lns)
        tmp = wcols_cache.with_suffix(".tmp")
        torch.save(w_cols_by_ln, tmp)
        os.replace(tmp, wcols_cache)

    shim = Shim(AutoTokenizer.from_pretrained(model_dir))
    S = DP.Stream(model_dir)
    # Potrzebujemy du_mean per cell do deterministycznego przypisania partnerów przed wejściem w pętlę po zadaniach
    du_mean_by_cell = {}
    rows_by_task = {}
    unique_toks = set()
    for task in sorted({c["task"] for c in cells}):
        rows = G.build_rows(shim, task, seed=SEED_A3_PROMPTS, per_class=PER_CLASS)
        rows_by_task[task] = rows
        for r in rows:
            unique_toks.add(int(r["pos_id"]))
            unique_toks.add(int(r["neg_id"]))
    tok_list = sorted(unique_toks)
    tok_vecs = dict(zip(tok_list, S.rows(S.hkey, tok_list)))
    for c in cells:
        rows = rows_by_task[c["task"]]
        du_vecs = [tok_vecs[int(r["pos_id"])] - tok_vecs[int(r["neg_id"])] for r in rows if r["cls"] == c["cls"]]
        du_mean_by_cell[c["cell_id"]] = S.g * torch.stack(du_vecs).mean(dim=0)

    partners = assign_shuffled_partners(cells, w_cols_by_ln, du_mean_by_cell)

    by_task = {}
    for c in todo:
        by_task.setdefault(c["task"], []).append(c)

    for task, task_cells in sorted(by_task.items()):
        guard()
        rows = rows_by_task[task]
        cls_arr = np.array([r["cls"] for r in rows])
        blocks_arr = np.array([r["block"] for r in rows])
        tlayers = sorted({c["layer"] for c in task_cells})
        spec = dict(n_ctrl=0, _key=DP.sha(dict(task=task, tlayers=tlayers, seed=SEED_A3_PROMPTS, per=PER_CLASS)), _model=CHILD_MODEL)
        cache_f = CACHE_DIR / f"base_{CHILD_MODEL}_{task}.pt"
        C = DP.base_pass(S, rows, tlayers, {l: [] for l in tlayers}, spec, cache_f)

        all_a3_excl_by_l = {}
        for c in cells:
            all_a3_excl_by_l.setdefault(c["layer"], set()).add(c["neuron"])
            if 0 <= c["neuron"] + TWIN_OFFSET_QWEN25 < S.ff:
                all_a3_excl_by_l[c["layer"]].add(c["neuron"] + TWIN_OFFSET_QWEN25)

        for l0 in tlayers:
            guard()
            S.load(l0)
            Wd = S.layer.mlp.down_proj.weight.detach().clone()
            layer_cells = [c for c in task_cells if c["layer"] == l0]
            for c in layer_cells:
                guard()
                t_cell = time.time()
                idx = np.where(cls_arr == c["cls"])[0]
                idx_t = torch.tensor(idx, dtype=torch.long)
                blocks_sub = blocks_arr[idx]
                du_sub = C["du"][idx_t]
                v_sub = readout_vectors(S.g, du_sub, C["var_fin"][idx_t], S.eps)

                h_n = C["act"][l0][idx_t, c["neuron"]]
                w_copy = Wd[:, c["neuron"]]
                delta_exact = -h_n[:, None] * w_copy[None, :]
                a_exact_pp = direct_a_from_delta(delta_exact, v_sub)
                copy_norms = delta_exact.norm(dim=-1)

                cell_seed = int.from_bytes(hashlib.sha256(c["cell_id"].encode("utf-8")).digest()[:8], "little")
                rand_draws = sample_random_wdown_draws(
                    Wd, c["neuron"], a_exact_pp, v_sub, copy_norms,
                    seed=cell_seed, n_draws=N_RANDOM_DRAWS, twin_offset=TWIN_OFFSET_QWEN25,
                    extra_excl=all_a3_excl_by_l.get(l0, set()),
                )

                pc = partners[c["cell_id"]]
                w_shuf = w_cols_by_ln[(pc["layer"], pc["neuron"])]
                u_shuf = w_shuf / w_shuf.norm().clamp_min(1e-12)
                delta_shuf, shuf_info = scale_dir_to_exact_a(u_shuf, a_exact_pp, v_sub, min_cos=1e-6)
                if delta_shuf is None:
                    raise RuntimeError(f"Degenerate shuffled direction for {c['cell_id']} <- {pc['cell_id']}: {shuf_info}")

                delta_list = [delta_exact] + [dr["delta_r"] for dr in rand_draws] + [delta_shuf]
                d_mat, kv_chk = run_group_deltas(S, C, l0, delta_list, idx, chunk_rows=CHUNK_ROWS, tol=TOL)

                dm_ex, am_ex, g_ex, se_ex = gamma_with_se(d_mat[0].numpy(), a_exact_pp.numpy(), blocks_sub)
                draw_recs = []
                for k, dr in enumerate(rand_draws):
                    a_pp = direct_a_from_delta(dr["delta_r"], v_sub)
                    dm_k, am_k, g_k, se_k = gamma_with_se(d_mat[1 + k].numpy(), a_pp.numpy(), blocks_sub)
                    draw_recs.append(dict(
                        draw_idx=k,
                        cols=dr["cols"],
                        weights=dr["weights"],
                        a=am_k,
                        d=dm_k,
                        gamma=g_k,
                        se_gamma=se_k,
                        a_ratio=float(abs(am_k / am_ex)) if abs(am_ex) > 1e-12 else None,
                        max_per_prompt_a_diff=float((a_pp - a_exact_pp).abs().max()),
                        norm_ratio_mean=dr["norm_ratio_mean"],
                        norm_ratio_median=dr["norm_ratio_median"],
                        min_cos=dr["min_cos"],
                    ))

                a_shuf_pp = direct_a_from_delta(delta_shuf, v_sub)
                dm_sh, am_sh, g_sh, se_sh = gamma_with_se(d_mat[-1].numpy(), a_shuf_pp.numpy(), blocks_sub)
                nr_sh = float((delta_shuf.norm(dim=-1) / copy_norms.clamp_min(1e-12)).mean())
                cos_to_copy = float((w_copy / w_copy.norm().clamp_min(1e-12)) @ u_shuf)

                unit_obj = dict(
                    **c,
                    spec_sha=unit_spec_sha(c),
                    a3_frozen_sha256=frozen_sha,
                    copy_dir_exact=dict(
                        a=am_ex,
                        d=dm_ex,
                        gamma=g_ex,
                        se_gamma=se_ex,
                        parity_vs_a3_abs_diff_a=abs(am_ex - c["a_copy_a3"]),
                        parity_vs_a3_abs_diff_d=abs(dm_ex - c["d_copy_a3"]),
                        parity_vs_a3_abs_diff_gamma=abs(g_ex - c["r_copy_a3"]),
                    ),
                    matched_a_random_wdown=dict(
                        n_draws=N_RANDOM_DRAWS,
                        draws=draw_recs,
                        a_mean=float(np.mean([x["a"] for x in draw_recs])),
                        d_mean=float(np.mean([x["d"] for x in draw_recs])),
                        gamma_mean=float(np.mean([x["gamma"] for x in draw_recs])),
                        gamma_median=float(np.median([x["gamma"] for x in draw_recs])),
                        gamma_sd=float(np.std([x["gamma"] for x in draw_recs])),
                        norm_ratio_mean=float(np.mean([x["norm_ratio_mean"] for x in draw_recs])),
                    ),
                    shuffled_wdown_dir=dict(
                        partner_cell_id=pc["cell_id"],
                        partner_copy=pc["copy"],
                        partner_task=pc["task"],
                        a=am_sh,
                        d=dm_sh,
                        gamma=g_sh,
                        se_gamma=se_sh,
                        a_ratio=float(abs(am_sh / am_ex)) if abs(am_ex) > 1e-12 else None,
                        max_per_prompt_a_diff=float((a_shuf_pp - a_exact_pp).abs().max()),
                        norm_ratio_mean=nr_sh,
                        cos_to_copy=cos_to_copy,
                        min_cos=shuf_info["min_cos"],
                    ),
                    kv_check_max_abs_diff=max([x["max_abs_diff"] for x in kv_chk], default=0.0),
                    seconds=time.time() - t_cell,
                    done=True,
                )
                jdump(UNITS_DIR / f"{c['cell_id']}.json", unit_obj)
                log(
                    f"done {c['cell_id']} ({unit_obj['seconds']:.1f}s) | "
                    f"γ_p={c['r_parent']:+.3f} γ_copy={g_ex:+.3f} γ_rand={unit_obj['matched_a_random_wdown']['gamma_mean']:+.3f} γ_shuf={g_sh:+.3f}"
                )
            del Wd
            gc.collect()
        cache_f.unlink(missing_ok=True)
    return analyze_only()


def analyze_only():
    cells, _ = load_a3_cells()
    units = []
    for c in cells:
        uf = UNITS_DIR / f"{c['cell_id']}.json"
        assert uf.exists(), f"Brak jednostki {uf}"
        u = jload(uf)
        assert u.get("done"), f"Niekompletna jednostka {uf}"
        units.append(u)
    summary = summarize_records(units, np_null=10000)
    jdump(RESULT_PATH, summary)
    REPORT_PATH.write_text(format_report(summary), encoding="utf-8")
    log(f"Zapisano {RESULT_PATH.name} i {REPORT_PATH.name}")
    return summary


# ------------------------------------------------------------------ --selftest (mini-model FP32)
def selftest():
    import psutil
    from transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM
    from atlas import decomp_pron as DP

    lowprio()
    install_nommap()
    DP.log = lambda *a: None
    real_cells, _ = load_a3_cells()
    assert len(real_cells) == 27, f"Oczekiwano 27 komórek A3, znaleziono {len(real_cells)}"
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / 1e6

    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
    )
    M = Qwen2ForCausalLM(cfg).eval()
    pos_a, neg_a = 5, 7
    pos_b, neg_b = 11, 13
    l_int, n_int = 1, 9
    l_last, n_last = 3, 17

    with torch.no_grad():
        E = M.get_output_embeddings().weight
        u_a = (E[pos_a] - E[neg_a]) * M.model.norm.weight
        u_b = (E[pos_b] - E[neg_b]) * M.model.norm.weight
        M.model.layers[l_int].mlp.down_proj.weight[:, n_int] = 18.0 * u_a / u_a.norm()
        M.model.layers[l_last].mlp.down_proj.weight[:, n_last] = 18.0 * u_b / u_b.norm()
        # Skieruj część losowych kolumn w stronę odczytu, by wszystkie losowania miały zdrowe |cos|
        for lyr in (l_int, l_last):
            M.model.layers[lyr].mlp.down_proj.weight[:, 20:30] += 0.5 * (u_a / u_a.norm())[:, None]

    rng = np.random.default_rng(2026)
    rows = []
    for i in range(12):
        cls = "c0" if i < 6 else "c1"
        p_id, n_id = (pos_a, neg_a) if cls == "c0" else (pos_b, neg_b)
        rows.append(dict(
            ids=[int(x) for x in rng.integers(10, 97, int(rng.integers(5, 9)))],
            pos_id=p_id,
            neg_id=n_id,
            cls=cls,
            block=f"b{i % 3}",
        ))

    # Referencja HF FP32 z ręcznym zerowaniem neuronu w hooku down_proj
    st = {}
    M.model.norm.register_forward_pre_hook(lambda m, args: st.__setitem__("h", args[0][:, -1].detach().clone()))

    def hf_zero_ablation(layer_idx, neu_idx, sub_rows):
        hooks = []
        acts = {}
        def pre(_m, args):
            h = args[0].clone()
            acts["v"] = h[:, -1, neu_idx].detach().clone()
            if st.get("zero"):
                h[:, -1, neu_idx] = 0.0
            return (h,)
        hooks.append(M.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(pre))
        da, dd = [], []
        g = M.model.norm.weight.detach()
        col = M.model.layers[layer_idx].mlp.down_proj.weight.detach()[:, neu_idx]
        with torch.no_grad():
            for r in sub_rows:
                x = torch.tensor([r["ids"]])
                st["zero"] = False
                lo = M(x).logits[0, -1]
                mb = float(lo[r["pos_id"]] - lo[r["neg_id"]])
                h = st["h"][0]
                act = float(acts["v"][0])
                st["zero"] = True
                lo2 = M(x).logits[0, -1]
                dd.append(float(lo2[r["pos_id"]] - lo2[r["neg_id"]]) - mb)
                du = E[r["pos_id"]] - E[r["neg_id"]]
                da.append(float(-(act * col * g * du).sum() * torch.rsqrt(h.pow(2).mean() + cfg.rms_norm_eps)))
        for hk in hooks:
            hk.remove()
        return np.array(da), np.array(dd)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        M.save_pretrained(td_p, safe_serialization=True)
        S = DP.Stream(td_p)
        tlayers = [l_int, l_last]
        spec = dict(n_ctrl=0, _key="mini_synth", _model="mini")
        C = DP.base_pass(S, rows, tlayers, {l: [] for l in tlayers}, spec, td_p / "cache.pt")

        # Test na warstwie wewnętrznej (l_int=1) oraz ostatniej (l_last=3)
        parity_checks = {}
        ratio_checks = []
        for lyr, neu, cls_tag in ((l_int, n_int, "c0"), (l_last, n_last, "c1")):
            idx = [i for i, r in enumerate(rows) if r["cls"] == cls_tag]
            sub_rows = [rows[i] for i in idx]
            idx_t = torch.tensor(idx, dtype=torch.long)
            Wd = S.W.get(f"model.layers.{lyr}.mlp.down_proj.weight")
            v_sub = readout_vectors(S.g, C["du"][idx_t], C["var_fin"][idx_t], S.eps)
            h_n = C["act"][lyr][idx_t, neu]
            w_col = Wd[:, neu]
            C["wcols"][lyr][neu] = w_col.clone()
            delta_exact = -h_n[:, None] * w_col[None, :]
            a_exact = direct_a_from_delta(delta_exact, v_sub)
            assert abs(float(a_exact.mean())) > 0.05, float(a_exact.mean())

            # 1) copy_dir_exact vs DP.run_group vs HF FP32
            Mg_dp, _ = DP.run_group(S, C, rows, lyr, [("zero", [(neu, 1.0)], False)], 512, 1e-4)
            d_dp = (Mg_dp[0][idx_t] - C["margin_base"][idx_t]).numpy()
            a_hf, d_hf = hf_zero_ablation(lyr, neu, sub_rows)

            # 2) matched_a_random_wdown (8 losowań 2-4 losowych kolumn)
            rand_draws = sample_random_wdown_draws(
                Wd, neu, a_exact, v_sub, delta_exact.norm(dim=-1),
                seed=100 + lyr, n_draws=N_RANDOM_DRAWS, twin_offset=0, extra_excl=set(),
            )
            # 3) shuffled_wdown_dir (wektor w_down z drugiej komórki)
            other_l, other_n = (l_last, n_last) if lyr == l_int else (l_int, n_int)
            w_other = S.W.get(f"model.layers.{other_l}.mlp.down_proj.weight")[:, other_n]
            delta_shuf, _ = scale_dir_to_exact_a(w_other, a_exact, v_sub, min_cos=1e-6)
            assert delta_shuf is not None

            delta_list = [delta_exact] + [dr["delta_r"] for dr in rand_draws] + [delta_shuf]
            d_mat, _ = run_group_deltas(S, C, lyr, delta_list, idx, chunk_rows=512, tol=1e-4)

            d_exact = d_mat[0].numpy()
            g_exact = 1.0 - float(d_exact.mean()) / float(a_exact.numpy().mean())
            g_hf = 1.0 - float(d_hf.mean()) / float(a_hf.mean())
            g_dp = 1.0 - float(d_dp.mean()) / float(a_exact.numpy().mean())

            max_a_hf = float(np.abs(a_exact.numpy() - a_hf).max())
            max_d_hf = float(np.abs(d_exact - d_hf).max())
            max_d_dp = float(np.abs(d_exact - d_dp).max())
            max_g_diff = max(abs(g_exact - g_hf), abs(g_exact - g_dp))
            assert max_a_hf < 1e-5 and max_d_hf < 1e-5 and max_d_dp < 1e-5 and max_g_diff < 1e-5, (max_a_hf, max_d_hf, max_d_dp, max_g_diff)
            parity_checks[f"L{lyr}N{neu}"] = dict(max_a_hf=max_a_hf, max_d_hf=max_d_hf, max_d_dp=max_d_dp, max_g_diff=max_g_diff)

            for dr in rand_draws + [dict(delta_r=delta_shuf)]:
                a_c = direct_a_from_delta(dr["delta_r"], v_sub)
                ratio = float(abs(a_c.mean() / a_exact.mean()))
                pp_diff = float((a_c - a_exact).abs().max())
                assert abs(ratio - 1.0) < 1e-5 and pp_diff < 1e-5, (ratio, pp_diff)
                ratio_checks.append(ratio)

        # Test agregacji statystycznej + atomowego zapisu/wznowienia + raportu na syntetycznych jednostkach (6 dwuklasowych + 21 komórek)
        synth_units = []
        rng_s = np.random.default_rng(77)
        spec_list = [
            ("L44N4272", "L60N4272", "pronoun_so", "female", 60, 1.055, 1.085),
            ("L44N4272", "L60N4272", "pronoun_so", "male", 60, -0.418, -0.434),
            ("L44N5553", "L60N5553", "yesno", "no", 60, 0.914, 0.972),
            ("L44N5553", "L60N5553", "yesno", "yes", 60, 0.825, 0.804),
            ("L45N2127", "L61N2127", "yesno", "no", 61, 1.038, 0.885),
            ("L45N2127", "L61N2127", "yesno", "yes", 61, 1.396, 1.837),
            ("L46N3233", "L62N3233", "yesno", "no", 62, -0.022, -0.018),
            ("L46N3233", "L62N3233", "yesno", "yes", 62, -0.024, 0.003),
            ("L43N7386", "L59N7386", "yesno", "no", 59, 0.717, 0.699),
            ("L43N7386", "L59N7386", "yesno", "yes", 59, 1.063, 1.040),
            ("L46N8225", "L62N8225", "yesno", "no", 62, 1.294, 1.237),
            ("L46N8225", "L62N8225", "yesno", "yes", 62, 0.837, 0.743),
            ("L47N6875", "L63N6875", "sva", "sg", 63, -0.002, -0.001),
            ("L47N8413", "L63N8413", "pronoun_so", "female", 63, 0.002, 0.004),
            ("L40N4937", "L56N4937", "pronoun_so", "female", 56, 0.970, 0.994),
        ]
        for idx_u, (pr, cp, tk, cl, ly, rp, rc) in enumerate(spec_list, 1):
            dr_g = [float(0.3 + rng_s.normal(0, 0.2)) for _ in range(N_RANDOM_DRAWS)]
            u = dict(
                cell_id=f"C{idx_u:02d}_{cp}_{tk}_{cl}",
                cell_index=idx_u,
                pair=pr,
                copy=cp,
                task=tk,
                cls=cl,
                layer=ly,
                r_parent=rp,
                r_copy_a3=rc,
                a_copy_a3=-1.0,
                copy_dir_exact=dict(a=-1.0, d=-(1.0 - rc), gamma=rc, parity_vs_a3_abs_diff_gamma=0.0, parity_vs_a3_abs_diff_d=0.0, parity_vs_a3_abs_diff_a=0.0),
                matched_a_random_wdown=dict(
                    gamma_mean=float(np.mean(dr_g)),
                    gamma_median=float(np.median(dr_g)),
                    a_mean=-1.0,
                    norm_ratio_mean=5.0,
                    draws=[dict(gamma=g, a_ratio=1.0) for g in dr_g],
                ),
                shuffled_wdown_dir=dict(partner_cell_id="C01", a=-1.0, gamma=float(0.2 + rng_s.normal(0, 0.3)), a_ratio=1.0, norm_ratio_mean=6.0),
                done=True,
            )
            jdump(td_p / "units" / f"{u['cell_id']}.json", u)
            synth_units.append(jload(td_p / "units" / f"{u['cell_id']}.json"))
        summary = summarize_records(synth_units, np_null=100)
        rep = format_report(summary)
        assert summary["verification"]["copy_dir_exact_parity_pass"]
        assert summary["verification"]["a_matching_pass"]
        assert summary["dual_class_polarity"]["sign_match_counts"]["copy_dir_exact"] == 5
        assert "L44N4272" in rep

    rss_peak_mb = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    rss_delta_mb = max(0.0, rss_peak_mb - rss_start_mb)
    out_msg = dict(
        SELFTEST="PASS",
        parity_checks=parity_checks,
        a_ratio_min=min(ratio_checks),
        a_ratio_max=max(ratio_checks),
        rss_start_mb=round(rss_start_mb, 1),
        rss_peak_mb=round(rss_peak_mb, 1),
        rss_delta_mb=round(rss_delta_mb, 1),
    )
    print("SELFTEST OK:", json.dumps(out_msg, ensure_ascii=False), flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return 0 if selftest() else 1
    if args.analyze_only:
        analyze_only()
        return 0
    if args.run:
        try:
            run_full()
            return 0
        except StopRun as exc:
            log("ZATRZYMANO czysto (wznawialne):", exc)
            return 4
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
