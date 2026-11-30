"""Eksperyment 2: Sanity-check mean ablation (h_n = E[h_n] zamiast h_n = 0) na 27 komórkach A3 (Qwen2.5-14B -> Qwen2.5-32B).

Dla tych samych 27 włączonych komórek z analysis/atlas/heavy_1110/A3/result.json:
  1. W Qwen2.5-14B (rodzic) i Qwen2.5-32B (kopia) na wierszach zadania TEST (paper_gen, seed=11, 60/klasę)
     liczy średnią aktywację neuronu h_bar_n = E[h_n] oraz stosuje mean ablation (h_n <- h_bar_n).
  2. Mierzy a_mean, d_mean, gamma_mean = 1 - d_mean / a_mean dla rodzica i kopii (plus kontrolną zero-ablację
     dla weryfikacji parytetu < 1e-4 z A3/result.json).
  3. Liczy korelacje Pearsona i Spearmana (ogółem i bez L63), medianę |gamma_copy,mean - gamma_parent,mean|,
     layer-demeaned r, oraz sprawdza przetrwanie zmian polaryzacji między klasami (5/6 w Qwen2.5 z 6/7 łącznie,
     w tym L44N4272).

Tryby:
  python run_mean_ablation_a3.py --selftest     # lekki test na mini-modelu FP32 (bez Qwen2.5)
  python run_mean_ablation_a3.py --run          # pełny pomiar na Qwen2.5-14B i Qwen2.5-32B (wznawialny)
  python run_mean_ablation_a3.py --analyze-only # przeliczenie WYNIK_MEAN_ABL.json i RAPORT.md z units/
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
PARENT_MODEL = "Qwen2.5-14B"
CHILD_MODEL = "Qwen2.5-32B"
SEED_A3_PROMPTS = 11
PER_CLASS = 60
A_THR = 0.3
CHUNK_ROWS = int(os.environ.get("STREAM_CHUNK_ROWS", "1200"))
TOL = 2e-3
THREADS = min(4, max(2, int(os.environ.get("ATLAS_THREADS", "3"))))
RAM_PAUSE_GB = float(os.environ.get("RAM_PAUSE_GB", "1.0"))
DISK_PAUSE_GB = float(os.environ.get("DISK_PAUSE_GB", "4.0"))

UNITS_DIR = HERE / "units"
CACHE_DIR = HERE / "cache"
RESULT_PATH = HERE / "WYNIK_MEAN_ABL.json"
REPORT_PATH = HERE / "RAPORT.md"
STOP_PATH = HERE / "STOP"
PROTOCOL_VERSION = "mean_ablation_a3_v1"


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
            a_parent_a3=float(c["a_parent"]),
            a_copy_a3=float(c["a_copy"]),
            d_parent_a3=float(c["d_parent"]),
            d_copy_a3=float(c["d_copy"]),
            r_parent_a3=float(c["r_parent"]),
            r_copy_a3=float(c["r_copy"]),
        ))
    return out, raw.get("frozen_sha256")


# ------------------------------------------------------------------ algebra mean ablation i strumieniowanie
def readout_vectors(g, du, var_fin, eps):
    """Efektywny wektor odczytu v_i = (g * du_i) / sqrt(var_fin_i + eps) -> (P, d)."""
    return (g[None, :] * du) * torch.rsqrt(var_fin + eps)[:, None]


def direct_a_from_delta(delta_r, v):
    """Bezpośredni wpływ na logit przy zamrożonym mianowniku końcowej normy: Δr_i · v_i -> (P,)."""
    return (delta_r * v).sum(dim=-1)


def build_mean_and_zero_deltas(act_vec, w_col):
    """Dla wektora aktywacji h (P,) i kolumny w_down (d,) zwraca (h_bar, delta_mean, delta_zero).

    Zastąpienie h_n <- h_bar zmienia wyjście MLP warstwy l0 o (h_bar - h_n) * w_down_n.
    """
    h_bar = float(act_vec.mean())
    delta_mean = (h_bar - act_vec)[:, None] * w_col[None, :]
    delta_zero = (-act_vec)[:, None] * w_col[None, :]
    return h_bar, delta_mean, delta_zero


def run_group_deltas(S, C, l0, delta_list, row_idx=None, chunk_rows=CHUNK_ROWS, tol=TOL):
    """Wstrzykuje listę tensorów Δr na wyjściu MLP warstwy l0 i strumieniuje l0+1..S.L-1."""
    P = C["hfin"].shape[0]
    row_idx_t = torch.arange(P, dtype=torch.long) if row_idx is None else torch.as_tensor(row_idx, dtype=torch.long)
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


def role_spec_sha(cell, role):
    return sha_obj(dict(
        protocol=PROTOCOL_VERSION,
        cell_id=cell["cell_id"],
        role=role,
        neuron_name=cell["pair"] if role == "parent" else cell["copy"],
        task=cell["task"],
        cls=cell["cls"],
        seed_prompts=SEED_A3_PROMPTS,
        per_class=PER_CLASS,
    ))


# ------------------------------------------------------------------ statystyka i raportowanie
def compute_corr_suite(records, key_p, key_c, np_null=10000, seed=20261109):
    """Liczy Pearson r, Spearman rho, null zadaniowy, layer-demeaned r i medianę |Δγ|."""
    from scipy.stats import pearsonr, spearmanr

    valid = [x for x in records if x.get(key_p) is not None and x.get(key_c) is not None]
    n = len(valid)
    if n < 3:
        return dict(n=n, error="za mało komórek")

    rp = np.array([x[key_p] for x in valid], dtype=np.float64)
    rc = np.array([x[key_c] for x in valid], dtype=np.float64)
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
    units = sorted({x["pair"] for x in valid})
    ix = {u: [i for i, x in enumerate(valid) if x["pair"] == u] for u in units}
    bs_diff, bc = [], []
    for _ in range(2000):
        ii = np.concatenate([ix[u] for u in rng.choice(units, len(units))])
        bs_diff.append(np.median(diff[ii]))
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
    )


def check_dual_class_polarity(records):
    """Sprawdza czy zmiana polaryzacji między klasami (w Qwen2.5: 5/6 z 6/7 łącznie, w tym L44N4272) przetrwa mean ablation."""
    by_pair = {}
    for r in records:
        by_pair.setdefault(r["pair"], []).append(r)
    duals = {p: sorted(cs, key=lambda x: x["cls"]) for p, cs in sorted(by_pair.items()) if len(cs) == 2}
    details = []
    match_zero, match_mean = 0, 0
    for p, cs in duals.items():
        c0, c1 = cs[0], cs[1]
        dp_z = c0["gamma_parent_zero"] - c1["gamma_parent_zero"]
        dc_z = c0["gamma_copy_zero"] - c1["gamma_copy_zero"]
        same_z = bool(dp_z * dc_z > 0)
        if same_z:
            match_zero += 1

        gp0, gp1 = c0["gamma_parent_mean"], c1["gamma_parent_mean"]
        gc0, gc1 = c0["gamma_copy_mean"], c1["gamma_copy_mean"]
        if None not in (gp0, gp1, gc0, gc1):
            dp_m = gp0 - gp1
            dc_m = gc0 - gc1
            same_m = bool(dp_m * dc_m > 0)
            if same_m:
                match_mean += 1
        else:
            dp_m, dc_m, same_m = None, None, False

        details.append(dict(
            pair=p,
            copy=c0["copy"],
            task=c0["task"],
            classes=[c0["cls"], c1["cls"]],
            zero=dict(parent=[c0["gamma_parent_zero"], c1["gamma_parent_zero"]], copy=[c0["gamma_copy_zero"], c1["gamma_copy_zero"]],
                      shift_parent=float(dp_z), shift_copy=float(dc_z), sign_match=same_z),
            mean=dict(parent=[gp0, gp1], copy=[gc0, gc1],
                      shift_parent=dp_m, shift_copy=dc_m, sign_match=same_m),
        ))
    l44 = next((d for d in details if d["pair"] == "L44N4272"), None)
    return dict(
        n_dual_neurons=len(duals),
        note="W A3 (Qwen2.5) jest 6 neuronów dwuklasowych (7. w artykule to L38N11529 z Qwen3); w zero-ablacji A3 5/6 (6/7 łącznie) zachowuje znak zmiany między klasami (wyjątek: L46N3233).",
        zero_sign_match=match_zero,
        mean_sign_match=match_mean,
        L44N4272=l44,
        neurons=details,
    )


def summarize_records(cell_units, np_null=10000):
    """Buduje pełny słownik WYNIK_MEAN_ABL.json z połączonych jednostek komórek."""
    from scipy.stats import pearsonr

    records = []
    for u in sorted(cell_units, key=lambda x: x["cell_index"]):
        p, c = u["parent"], u["copy_res"]
        ap_m, ac_m = p["a_mean"], c["a_mean"]
        records.append(dict(
            cell_id=u["cell_id"],
            cell_index=u["cell_index"],
            pair=u["pair"],
            copy=u["copy"],
            task=u["task"],
            cls=u["cls"],
            layer=u["layer"],
            layer_parent=u["layer_parent"],
            h_bar_parent=p["h_bar"],
            h_bar_copy=c["h_bar"],
            h_cls_mean_parent=p["h_cls_mean"],
            h_cls_mean_copy=c["h_cls_mean"],
            a_parent_mean=ap_m,
            d_parent_mean=p["d_mean"],
            gamma_parent_mean=p["gamma_mean"],
            se_gamma_parent_mean=p["se_gamma_mean"],
            a_copy_mean=ac_m,
            d_copy_mean=c["d_mean"],
            gamma_copy_mean=c["gamma_mean"],
            se_gamma_copy_mean=c["se_gamma_mean"],
            a_parent_zero=p["a_zero"],
            d_parent_zero=p["d_zero"],
            gamma_parent_zero=p["gamma_zero"],
            a_copy_zero=c["a_zero"],
            d_copy_zero=c["d_zero"],
            gamma_copy_zero=c["gamma_zero"],
            parity_parent_abs_diff_gamma=p["parity_vs_a3_abs_diff_gamma"],
            parity_copy_abs_diff_gamma=c["parity_vs_a3_abs_diff_gamma"],
            parity_parent_abs_diff_d=p["parity_vs_a3_abs_diff_d"],
            parity_copy_abs_diff_d=c["parity_vs_a3_abs_diff_d"],
            included_mean_a03=bool(abs(ap_m) >= A_THR and abs(ac_m) >= A_THR),
        ))

    no_l63 = [r for r in records if r["layer"] != 63]
    filt = [r for r in records if r["included_mean_a03"]]
    filt_no63 = [r for r in filt if r["layer"] != 63]

    zero_all = compute_corr_suite(records, "gamma_parent_zero", "gamma_copy_zero", np_null=np_null)
    zero_no63 = compute_corr_suite(no_l63, "gamma_parent_zero", "gamma_copy_zero", np_null=np_null)
    mean_all = compute_corr_suite(records, "gamma_parent_mean", "gamma_copy_mean", np_null=np_null)
    mean_no63 = compute_corr_suite(no_l63, "gamma_parent_mean", "gamma_copy_mean", np_null=np_null)
    mean_a03 = compute_corr_suite(filt, "gamma_parent_mean", "gamma_copy_mean", np_null=np_null)
    mean_a03_no63 = compute_corr_suite(filt_no63, "gamma_parent_mean", "gamma_copy_mean", np_null=np_null)

    # Korelacja mean vs zero wewnątrz rodzica i kopii
    def mz_corr(kp, kz):
        sub = [r for r in records if r.get(kp) is not None and r.get(kz) is not None]
        if len(sub) < 3:
            return None
        return float(pearsonr([r[kp] for r in sub], [r[kz] for r in sub])[0])

    max_par_g = max(max(r["parity_parent_abs_diff_gamma"], r["parity_copy_abs_diff_gamma"]) for r in records)
    max_par_d = max(max(r["parity_parent_abs_diff_d"], r["parity_copy_abs_diff_d"]) for r in records)
    polarity = check_dual_class_polarity(records)

    return dict(
        experiment="Eksperyment 2 — Sanity-check mean ablation (h_n = E[h_n]) na 27 komórkach A3",
        models=dict(parent=PARENT_MODEL, child=CHILD_MODEL),
        n_cells=len(records),
        n_cells_no_l63=len(no_l63),
        n_cells_mean_a_ge_03=len(filt),
        verification_zero_vs_a3=dict(
            max_abs_diff_gamma=float(max_par_g),
            max_abs_diff_d=float(max_par_d),
            parity_pass=bool(max_par_g < 1e-4 and max_par_d < 1e-4),
        ),
        mean_vs_zero_consistency=dict(
            parent_pearson=mz_corr("gamma_parent_mean", "gamma_parent_zero"),
            copy_pearson=mz_corr("gamma_copy_mean", "gamma_copy_zero"),
        ),
        stats=dict(
            zero_all=zero_all,
            zero_no_l63=zero_no63,
            mean_all=mean_all,
            mean_no_l63=mean_no63,
            mean_a_ge_03=mean_a03,
            mean_a_ge_03_no_l63=mean_a03_no63,
        ),
        dual_class_polarity=polarity,
        cells=records,
        units=cell_units,
        generated_at=time.strftime("%F %T"),
    )


def format_report(summary):
    st = summary["stats"]
    ver = summary["verification_zero_vs_a3"]
    pol = summary["dual_class_polarity"]
    mz = summary["mean_vs_zero_consistency"]
    lines = [
        "# Raport: Sanity-check *mean ablation* (`mean_ablation_a3`)",
        "",
        f"- **Modele:** `{summary['models']['parent']}` (rodzic) → `{summary['models']['child']}` (kopia)",
        f"- **Komórki A3:** {summary['n_cells']} (bez L63: {summary['n_cells_no_l63']}; z `|a_mean| >= 0.3` w obu: {summary['n_cells_mean_a_ge_03']})",
        f"- **Parytet kontrolnej zero-ablacji vs A3:** max |Δγ| = `{ver['max_abs_diff_gamma']:.2e}`, max |Δd| = `{ver['max_abs_diff_d']:.2e}`, PASS = `{ver['parity_pass']}`",
        f"- **Spójność γ_mean vs γ_zero:** rodzic r = `{mz['parent_pearson']:.3f}`, kopia r = `{mz['copy_pearson']:.3f}`" if None not in (mz["parent_pearson"], mz["copy_pearson"]) else "- **Spójność γ_mean vs γ_zero:** —",
        "",
        "## Porównanie: Zero ablation vs Mean ablation",
        "",
        "| Wariant | n (pary) | Pearson r(γ_parent, γ_copy) [SE] | Spearman ρ | Layer-demeaned r (p) | Mediana |Δγ| [CI95] | Udział ±0.10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows_tbl = [
        ("Zero ablation (wszystkie)", st["zero_all"]),
        ("Zero ablation (bez L63)", st["zero_no_l63"]),
        ("Mean ablation (wszystkie)", st["mean_all"]),
        ("Mean ablation (bez L63)", st["mean_no_l63"]),
        ("Mean ablation (|a_mean|>=0.3)", st["mean_a_ge_03"]),
        ("Mean ablation (|a_mean|>=0.3, bez L63)", st["mean_a_ge_03_no_l63"]),
    ]
    for label, x in rows_tbl:
        if "error" in x:
            lines.append(f"| {label} | {x['n']} | — | — | — | — | — |")
            continue
        se_s = f"{x['pearson_se_pair_bootstrap']:.3f}" if x["pearson_se_pair_bootstrap"] is not None else "—"
        ci = x["median_absdiff_ci95"]
        lines.append(
            f"| {label} | {x['n']} ({x['n_pairs']}) | {x['pearson']:.3f} [{se_s}] | {x['spearman']:.3f} | "
            f"{x['layer_demeaned_pearson']:.3f} (p={x['layer_p']:.4f}) | {x['median_absdiff']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
            f"{100 * x['equiv_share_within_10pp']:.1f}% |"
        )

    lines += [
        "",
        "## Zmiany polaryzacji między klasami (neurony dwuklasowe A3)",
        "",
        f"- {pol['note']}",
        f"- Zgodność znaku Δγ między klasami: zero ablation **{pol['zero_sign_match']}/{pol['n_dual_neurons']}** → mean ablation **{pol['mean_sign_match']}/{pol['n_dual_neurons']}**.",
    ]
    if pol.get("L44N4272"):
        l44 = pol["L44N4272"]
        lines.append(
            f"- **`L44N4272` ({l44['classes'][0]} / {l44['classes'][1]}):** "
            f"zero rodzic `{l44['zero']['parent'][0]:+.3f} / {l44['zero']['parent'][1]:+.3f}` → kopia `{l44['zero']['copy'][0]:+.3f} / {l44['zero']['copy'][1]:+.3f}` | "
            f"mean rodzic `{l44['mean']['parent'][0]:+.3f} / {l44['mean']['parent'][1]:+.3f}` → kopia `{l44['mean']['copy'][0]:+.3f} / {l44['mean']['copy'][1]:+.3f}` "
            f"(zgodność znaku: `{'TAK' if l44['mean']['sign_match'] else 'nie'}`)"
        )
    lines += [
        "",
        "| Neuron | Zadanie | Klasy | Zero (rodzic → kopia) | Mean (rodzic → kopia) | Zgodność znaku (zero / mean) |",
        "|---|---|---|---|---|---|",
    ]
    for d in pol["neurons"]:
        z, m = d["zero"], d["mean"]
        zs = f"{z['parent'][0]:+.3f}/{z['parent'][1]:+.3f} → {z['copy'][0]:+.3f}/{z['copy'][1]:+.3f}"
        ms = "—" if None in m["parent"] + m["copy"] else f"{m['parent'][0]:+.3f}/{m['parent'][1]:+.3f} → {m['copy'][0]:+.3f}/{m['copy'][1]:+.3f}"
        sm = f"{'TAK' if z['sign_match'] else 'nie'} / {'TAK' if m['sign_match'] else 'nie'}"
        lines.append(f"| `{d['pair']}` | {d['task']} | {d['classes'][0]}/{d['classes'][1]} | {zs} | {ms} | {sm} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ pełny bieg Qwen2.5-14B i Qwen2.5-32B
def _measure_role(role, model_name, cells):
    from transformers import AutoTokenizer
    from atlas import decomp_pron as DP
    from atlas import paper_gen as G
    from atlas.stream_redundancy import Shim

    todo = []
    for c in cells:
        uf = UNITS_DIR / f"{c['cell_id']}_{role}.json"
        if uf.exists():
            try:
                old = jload(uf)
                if old.get("done") and old.get("spec_sha") == role_spec_sha(c, role):
                    continue
            except Exception:
                pass
        todo.append(c)

    log(f"mean_ablation_a3 [{role}={model_name}]: {len(cells) - len(todo)}/{len(cells)} gotowych, pozostało {len(todo)}")
    if not todo:
        return

    model_dir = ROOT / "models" / model_name
    shim = Shim(AutoTokenizer.from_pretrained(model_dir))
    S = DP.Stream(model_dir)

    by_task = {}
    for c in todo:
        by_task.setdefault(c["task"], []).append(c)

    for task, task_cells in sorted(by_task.items()):
        guard()
        rows = G.build_rows(shim, task, seed=SEED_A3_PROMPTS, per_class=PER_CLASS)
        cls_arr = np.array([r["cls"] for r in rows])
        blocks_arr = np.array([r["block"] for r in rows])
        layer_key = "layer_parent" if role == "parent" else "layer"

        tlayers = sorted({c[layer_key] for c in task_cells})
        ntargets = {l: sorted({c["neuron"] for c in task_cells if c[layer_key] == l}) for l in tlayers}
        spec = dict(n_ctrl=0, _key=DP.sha(dict(role=role, task=task, tlayers=tlayers, seed=SEED_A3_PROMPTS, per=PER_CLASS)), _model=model_name)
        cache_f = CACHE_DIR / f"base_{model_name}_{task}.pt"
        C = DP.base_pass(S, rows, tlayers, {l: [] for l in tlayers}, spec, cache_f)
        v_all = readout_vectors(S.g, C["du"], C["var_fin"], S.eps)

        for l0 in tlayers:
            S.load(l0)
            Wd_l0 = S.layer.mlp.down_proj.weight.detach().clone()
            for n in ntargets[l0]:
                guard()
                t0 = time.time()
                act_vec = C["act"][l0][:, n]
                w_col = Wd_l0[:, n]
                h_bar, delta_mean, delta_zero = build_mean_and_zero_deltas(act_vec, w_col)
                a_mean_all = direct_a_from_delta(delta_mean, v_all).numpy()
                a_zero_all = direct_a_from_delta(delta_zero, v_all).numpy()

                d_mat, kv_chk = run_group_deltas(S, C, l0, [delta_mean, delta_zero], row_idx=None, chunk_rows=CHUNK_ROWS, tol=TOL)
                d_mean_all = d_mat[0].numpy()
                d_zero_all = d_mat[1].numpy()
                kv_max = max([x["max_abs_diff"] for x in kv_chk], default=0.0)

                matching_cells = [c for c in task_cells if c[layer_key] == l0 and c["neuron"] == n]
                for c in matching_cells:
                    m = cls_arr == c["cls"]
                    bl_sub = blocks_arr[m]
                    dm_m, am_m, g_m, se_m = gamma_with_se(d_mean_all[m], a_mean_all[m], bl_sub)
                    dm_z, am_z, g_z, se_z = gamma_with_se(d_zero_all[m], a_zero_all[m], bl_sub)
                    ref_a = c["a_parent_a3"] if role == "parent" else c["a_copy_a3"]
                    ref_d = c["d_parent_a3"] if role == "parent" else c["d_copy_a3"]
                    ref_r = c["r_parent_a3"] if role == "parent" else c["r_copy_a3"]
                    rec = dict(
                        cell_id=c["cell_id"],
                        role=role,
                        model=model_name,
                        layer=l0,
                        neuron=n,
                        spec_sha=role_spec_sha(c, role),
                        h_bar=h_bar,
                        h_cls_mean=float(act_vec[m].mean()),
                        h_abs_mean=float(act_vec[m].abs().mean()),
                        a_mean=am_m,
                        d_mean=dm_m,
                        gamma_mean=g_m,
                        se_gamma_mean=se_m,
                        a_zero=am_z,
                        d_zero=dm_z,
                        gamma_zero=g_z,
                        se_gamma_zero=se_z,
                        parity_vs_a3_abs_diff_a=abs(am_z - ref_a),
                        parity_vs_a3_abs_diff_d=abs(dm_z - ref_d),
                        parity_vs_a3_abs_diff_gamma=abs((g_z if g_z is not None else 0.0) - ref_r),
                        kv_check_max_abs_diff=kv_max,
                        seconds=time.time() - t0,
                        done=True,
                    )
                    jdump(UNITS_DIR / f"{c['cell_id']}_{role}.json", rec)
                    log(
                        f"done {c['cell_id']} [{role}] | h_bar={h_bar:+.3f} h_cls={rec['h_cls_mean']:+.3f} | "
                        f"γ_zero={g_z:+.3f} γ_mean={g_m:+.3f}" if g_m is not None else f"done {c['cell_id']} [{role}] γ_mean=None"
                    )
        cache_f.unlink(missing_ok=True)
    del S
    gc.collect()


def assemble_cell_units(cells, units_dir=UNITS_DIR):
    """Łączy pary plików *_parent.json i *_copy.json w pełne jednostki komórek units/<cell_id>.json."""
    assembled = []
    for c in cells:
        fp = units_dir / f"{c['cell_id']}_parent.json"
        fc = units_dir / f"{c['cell_id']}_copy.json"
        assert fp.exists() and fc.exists(), f"Brak pary jednostek dla {c['cell_id']}"
        up = jload(fp)
        uc = jload(fc)
        assert up.get("done") and uc.get("done")
        combined = dict(**c, parent=up, copy_res=uc, done=True)
        jdump(units_dir / f"{c['cell_id']}.json", combined)
        assembled.append(combined)
    return assembled


def run_full():
    lowprio()
    install_nommap()
    UNITS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cells, _ = load_a3_cells()
    assert len(cells) == 27, f"Oczekiwano 27 komórek A3, znaleziono {len(cells)}"

    _measure_role("parent", PARENT_MODEL, cells)
    _measure_role("copy", CHILD_MODEL, cells)
    return analyze_only()


def analyze_only():
    cells, _ = load_a3_cells()
    units = assemble_cell_units(cells, UNITS_DIR)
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

    torch.manual_seed(13)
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
        u_ab = u_a / u_a.norm() + u_b / u_b.norm()
        # Skala ~6.0 / 0.65 zachowuje naturalną normę strumienia rezydualnego (~0.2-1.0) i precyzję FP32 < 1e-5
        M.model.layers[l_int].mlp.down_proj.weight[:, n_int] = 6.0 * u_ab
        M.model.layers[l_last].mlp.down_proj.weight[:, n_last] = 6.0 * u_ab
        diff_emb = (E[2] - E[3]) / (E[2] - E[3]).norm()
        M.model.layers[l_int].mlp.gate_proj.weight[n_int, :] += 0.65 * diff_emb
        M.model.layers[l_int].mlp.up_proj.weight[n_int, :] += 0.65 * diff_emb
        M.model.layers[l_last].mlp.gate_proj.weight[n_last, :] -= 0.65 * diff_emb
        M.model.layers[l_last].mlp.up_proj.weight[n_last, :] += 0.65 * diff_emb

    rng = np.random.default_rng(2026)
    rows = []
    for i in range(12):
        cls = "c0" if i < 6 else "c1"
        p_id, n_id = (pos_a, neg_a) if cls == "c0" else (pos_b, neg_b)
        last_tok = 2 if cls == "c0" else 3
        prefix = [int(x) for x in rng.integers(10, 97, int(rng.integers(4, 8)))]
        rows.append(dict(
            ids=prefix + [last_tok],
            pos_id=p_id,
            neg_id=n_id,
            cls=cls,
            block=f"b{i % 3}",
        ))

    # Niezależna referencja HF FP32 z ręcznym podstawieniem h_n = h_bar_n w hooku down_proj
    st = {}
    M.model.norm.register_forward_pre_hook(lambda m, args: st.__setitem__("h", args[0][:, -1].detach().clone()))

    def hf_base_and_subst(layer_idx, neu_idx, subst_val):
        acts_base = []
        margins_base, hfin_base = [], []
        def cap_hook(_m, args):
            acts_base.append(float(args[0][0, -1, neu_idx]))
        hk = M.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(cap_hook)
        with torch.no_grad():
            for r in rows:
                lo = M(torch.tensor([r["ids"]])).logits[0, -1]
                margins_base.append(float(lo[r["pos_id"]] - lo[r["neg_id"]]))
                hfin_base.append(st["h"][0])
        hk.remove()
        acts_base = np.array(acts_base)
        h_bar_manual = float(acts_base.mean()) if subst_val == "mean" else 0.0

        def sub_hook(_m, args):
            h = args[0].clone()
            h[:, -1, neu_idx] = h_bar_manual
            return (h,)
        hk2 = M.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(sub_hook)
        dd, da = [], []
        g = M.model.norm.weight.detach()
        col = M.model.layers[layer_idx].mlp.down_proj.weight.detach()[:, neu_idx]
        with torch.no_grad():
            for i, r in enumerate(rows):
                lo2 = M(torch.tensor([r["ids"]])).logits[0, -1]
                dd.append(float(lo2[r["pos_id"]] - lo2[r["neg_id"]]) - margins_base[i])
                du = E[r["pos_id"]] - E[r["neg_id"]]
                da.append(float(((h_bar_manual - acts_base[i]) * col * g * du).sum() * torch.rsqrt(hfin_base[i].pow(2).mean() + cfg.rms_norm_eps)))
        hk2.remove()
        return h_bar_manual, acts_base, np.array(da), np.array(dd)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        M.save_pretrained(td_p, safe_serialization=True)
        S = DP.Stream(td_p)
        tlayers = [l_int, l_last]
        spec = dict(n_ctrl=0, _key="mini_mean", _model="mini")
        C = DP.base_pass(S, rows, tlayers, {l: [] for l in tlayers}, spec, td_p / "cache.pt")
        v_all = readout_vectors(S.g, C["du"], C["var_fin"], S.eps)

        parity = {}
        for lyr, neu in ((l_int, n_int), (l_last, n_last)):
            w_col = S.W.get(f"model.layers.{lyr}.mlp.down_proj.weight")[:, neu]
            h_bar_s, delta_mean, delta_zero = build_mean_and_zero_deltas(C["act"][lyr][:, neu], w_col)
            a_mean_s = direct_a_from_delta(delta_mean, v_all).numpy()
            a_zero_s = direct_a_from_delta(delta_zero, v_all).numpy()
            d_mat, _ = run_group_deltas(S, C, lyr, [delta_mean, delta_zero], row_idx=None, chunk_rows=512, tol=1e-4)
            d_mean_s = d_mat[0].numpy()
            d_zero_s = d_mat[1].numpy()

            h_bar_hf, acts_hf, a_mean_hf, d_mean_hf = hf_base_and_subst(lyr, neu, "mean")
            _, _, a_zero_hf, d_zero_hf = hf_base_and_subst(lyr, neu, "zero")

            diff_hbar = abs(h_bar_s - h_bar_hf)
            diff_dm = float(np.abs(d_mean_s - d_mean_hf).max())
            diff_am = float(np.abs(a_mean_s - a_mean_hf).max())
            diff_dz = float(np.abs(d_zero_s - d_zero_hf).max())
            diff_az = float(np.abs(a_zero_s - a_zero_hf).max())

            # Sprawdź γ_mean per klasa
            cls_arr = np.array([r["cls"] for r in rows])
            max_g_diff = 0.0
            for cl in ("c0", "c1"):
                m = cls_arr == cl
                assert abs(float(a_mean_s[m].mean())) > 0.05, (lyr, cl, float(a_mean_s[m].mean()))
                g_s = 1.0 - float(d_mean_s[m].mean()) / float(a_mean_s[m].mean())
                g_hf = 1.0 - float(d_mean_hf[m].mean()) / float(a_mean_hf[m].mean())
                max_g_diff = max(max_g_diff, abs(g_s - g_hf))

            assert diff_hbar < 1e-5 and diff_dm < 1e-5 and diff_am < 1e-5 and diff_dz < 1e-5 and diff_az < 1e-5 and max_g_diff < 1e-5, (
                diff_hbar, diff_dm, diff_am, diff_dz, diff_az, max_g_diff
            )
            parity[f"L{lyr}N{neu}"] = dict(
                h_bar=round(h_bar_s, 6),
                diff_hbar=diff_hbar,
                max_abs_d_mean_diff=diff_dm,
                max_abs_a_mean_diff=diff_am,
                max_abs_gamma_mean_diff=max_g_diff,
                max_abs_d_zero_diff=diff_dz,
            )

        # Test atomowego zapisu jednostek, łączenia, statystyki i raportu
        u_dir = td_p / "units"
        spec_list = [
            ("L44N4272", "L60N4272", "pronoun_so", "female", 60, 1.055, 1.085, 0.99, 1.02),
            ("L44N4272", "L60N4272", "pronoun_so", "male", 60, -0.418, -0.434, -0.35, -0.39),
            ("L44N5553", "L60N5553", "yesno", "no", 60, 0.914, 0.972, 0.88, 0.91),
            ("L44N5553", "L60N5553", "yesno", "yes", 60, 0.825, 0.804, 0.79, 0.77),
            ("L45N2127", "L61N2127", "yesno", "no", 61, 1.038, 0.885, 0.95, 0.84),
            ("L45N2127", "L61N2127", "yesno", "yes", 61, 1.396, 1.837, 1.25, 1.61),
            ("L46N3233", "L62N3233", "yesno", "no", 62, -0.022, -0.018, -0.01, -0.02),
            ("L46N3233", "L62N3233", "yesno", "yes", 62, -0.024, 0.003, -0.02, 0.01),
            ("L43N7386", "L59N7386", "yesno", "no", 59, 0.717, 0.699, 0.69, 0.67),
            ("L43N7386", "L59N7386", "yesno", "yes", 59, 1.063, 1.040, 0.98, 0.96),
            ("L46N8225", "L62N8225", "yesno", "no", 62, 1.294, 1.237, 1.18, 1.15),
            ("L46N8225", "L62N8225", "yesno", "yes", 62, 0.837, 0.743, 0.77, 0.71),
            ("L47N6875", "L63N6875", "sva", "sg", 63, -0.002, -0.001, -0.001, -0.001),
            ("L47N8413", "L63N8413", "pronoun_so", "female", 63, 0.002, 0.004, 0.002, 0.003),
        ]
        synth_cells = []
        for idx_u, (pr, cp, tk, cl, ly, gpz, gcz, gpm, gcm) in enumerate(spec_list, 1):
            cid = f"C{idx_u:02d}_{cp}_{tk}_{cl}"
            c_meta = dict(cell_id=cid, cell_index=idx_u, pair=pr, copy=cp, task=tk, cls=cl, layer=ly, layer_parent=ly - 16)
            synth_cells.append(c_meta)
            jdump(u_dir / f"{cid}_parent.json", dict(
                h_bar=0.2, h_cls_mean=0.5, a_mean=-1.0, d_mean=-(1.0 - gpm), gamma_mean=gpm, se_gamma_mean=0.02,
                a_zero=-1.0, d_zero=-(1.0 - gpz), gamma_zero=gpz, parity_vs_a3_abs_diff_gamma=0.0, parity_vs_a3_abs_diff_d=0.0, done=True,
            ))
            jdump(u_dir / f"{cid}_copy.json", dict(
                h_bar=0.2, h_cls_mean=0.5, a_mean=-1.0, d_mean=-(1.0 - gcm), gamma_mean=gcm, se_gamma_mean=0.02,
                a_zero=-1.0, d_zero=-(1.0 - gcz), gamma_zero=gcz, parity_vs_a3_abs_diff_gamma=0.0, parity_vs_a3_abs_diff_d=0.0, done=True,
            ))
        assembled = assemble_cell_units(synth_cells, u_dir)
        summary = summarize_records(assembled, np_null=100)
        rep = format_report(summary)
        assert summary["verification_zero_vs_a3"]["parity_pass"]
        assert summary["dual_class_polarity"]["mean_sign_match"] == 5
        assert "L44N4272" in rep

    rss_peak_mb = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 1e6
    rss_delta_mb = max(0.0, rss_peak_mb - rss_start_mb)
    out_msg = dict(
        SELFTEST="PASS",
        parity=parity,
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
