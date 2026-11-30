"""Pilotaż przyczynowy w zduplikowanym bloku środkowym Mistral-7B-v0.1 -> SOLAR-10.7B-v1.0 (L in 8..23).

Kroki:
  --freeze       Wybiera i zamraża 15 unikalnych par neuronów (L in 8..23, max 5/zadanie) wyłącznie
                 z runs/SOLAR_E3B_RUNPOD_20261129/SOLAR_E3B_CUDA_MAIN/dla_Mistral-7B-v0.1_*.npz
                 (zero podglądania SOLAR-10.7B-v1.0!) -> FROZEN_Z1_MIDBLOCK_SOLAR.json.
  --selftest     Testy jednostkowe: sham (0=0) + parytet dwuwarstwowej ablacji (joint L + L+16)
                 na mini-modelu Llama FP32 (<1e-5 logita) + parytet MistralForCausalLM przez make_stream
                 + klasyfikacja scenariuszy + kontrola selekcji 15 par (bez ładowania pełnych modeli).
  run            Uruchamia bramkę sham+parytet -> Mistral-7B-v0.1 TEST -> SOLAR-10.7B-v1.0 TEST ->
                 analiza końcowa (WYNIK_MIDBLOCK_SOLAR.json). Atomowy zapis jednostek, wznowienie,
                 3 wątki, niski priorytet BelowNormal, odczyt bez mmap (ATLAS_WEIGHTS_NOMMAP=1).
  --analyze-only Przelicza analizę końcową z zapisanych jednostek NPZ.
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

os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('MKL_NUM_THREADS', '3')
os.environ.setdefault('ATLAS_THREADS', '3')
os.environ.setdefault('ATLAS_WEIGHTS_NOMMAP', '1')

if os.name == 'nt':
    _py_dir = Path(sys.executable).resolve().parent
    _dll_dirs = [
        _py_dir,
        _py_dir / 'Library' / 'bin',
        _py_dir / 'Library' / 'mingw-w64' / 'bin',
        _py_dir / 'Library' / 'usr' / 'bin',
        _py_dir / 'Scripts',
    ]
    _extra = [str(d) for d in _dll_dirs if d.exists()]
    if _extra:
        os.environ['PATH'] = os.pathsep.join(_extra) + os.pathsep + os.environ.get('PATH', '')
        for _d in _extra:
            try:
                os.add_dll_directory(_d)
            except Exception:
                pass

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LIN_DIR = HERE.parent
ROOT = LIN_DIR.parents[1]
DLA_SRC_DIR = ROOT / 'runs' / 'SOLAR_E3B_RUNPOD_20261129' / 'SOLAR_E3B_CUDA_MAIN'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIN_DIR))

PARENT = 'Mistral-7B-v0.1'
CHILD = 'SOLAR-10.7B-v1.0'
MODEL_DIR = {PARENT: ROOT / 'models' / PARENT, CHILD: ROOT / 'models' / CHILD}
N_LAYERS_MAP = {PARENT: 32, CHILD: 48}
EXPECTED_FF = 14336
TASKS = ['num_close', 'yesno', 'sva_was', 'pronoun_distract']
MIDBLOCK_LAYERS = list(range(8, 24))
MAX_PER_TASK = 5
N_PAIRS = 15
A_SEL_THR = 0.10
R_MIN_A = 0.05
CAP = 48
SEED_RAND_CTRL = 20261129
CHUNK_ROWS = int(os.environ.get('STREAM_CHUNK_ROWS', '1536'))
TOL = 2e-3
THREADS = min(4, max(2, int(os.environ.get('ATLAS_THREADS', '3'))))
RAM_PAUSE_GB = float(os.environ.get('RAM_PAUSE_GB', '1.0'))
DISK_PAUSE_GB = float(os.environ.get('DISK_PAUSE_GB', '4.0'))

UNITS_DIR = HERE / 'units'
CACHE_DIR = HERE / 'cache'
FROZEN_PATH = HERE / 'FROZEN_Z1_MIDBLOCK_SOLAR.json'
RUNTIME_SEL_PATH = HERE / 'selections_runtime.json'
PREFLIGHT_PATH = HERE / 'checks_preflight.json'
REAL_SHAM_PATH = HERE / 'checks_real_sham.json'
ETA_PATH = HERE / 'eta.json'
RESULT_PATH = HERE / 'WYNIK_MIDBLOCK_SOLAR.json'
STOP_PATH = HERE / 'STOP'

T0 = time.time()


class StopRun(Exception):
    pass


def log(*args):
    msg = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(a) for a in args)
    print(msg, flush=True)


def jdump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True, default=float), encoding='utf-8')
    os.replace(tmp, path)


def jload(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).hexdigest()


def sha_file_stream(path, chunk_bytes=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def lowprio():
    torch.set_num_threads(THREADS)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as exc:
        log('nice failed:', exc)


def free_gb():
    import psutil
    return psutil.virtual_memory().available / (2 ** 30)


def disk_gb():
    import shutil
    return shutil.disk_usage(HERE).free / (2 ** 30)


def proc_stats():
    import psutil
    p = psutil.Process()
    m = p.memory_info()
    return dict(
        rss_gib=m.rss / (2 ** 30),
        peak_gib=getattr(m, 'peak_wset', m.rss) / (2 ** 30),
        free_ram_gib=free_gb(),
    )


def guard():
    if STOP_PATH.exists():
        raise StopRun('plik STOP obecny')
    while free_gb() < RAM_PAUSE_GB or disk_gb() < DISK_PAUSE_GB:
        log(f'RAM {free_gb():.2f} GiB / dysk {disk_gb():.2f} GiB poniżej progu — pauza 60s')
        time.sleep(60)
        if STOP_PATH.exists():
            raise StopRun('plik STOP obecny')


# ------------------------------------------------------------------ dane, BOS i zamrożenie Z1
def install_nommap():
    from atlas import nommap_e3
    ok = nommap_e3.install(force=True)
    assert ok, 'nommap_e3.install(force=True) nie powiodło się'
    return ok


def make_shim_bos(model_name):
    """Tworzy Shim z ręcznie doklejonym BOS na początku każdego promptu (jak run_e3b_solar.py)."""
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim

    tok = AutoTokenizer.from_pretrained(MODEL_DIR[model_name])
    bos = tok.bos_token_id
    assert bos is not None, f'brak bos_token_id dla {model_name} (Mistral/SOLAR muszą mieć BOS)'

    class ShimBOS(Shim):
        def ids(self, texts):
            return [[bos] + x for x in Shim.ids(self, texts)]

    return ShimBOS(tok)


def build_task_rows(model_name, tasks=TASKS):
    import e3_tasks as ET

    sh = make_shim_bos(model_name)
    bos = sh.tok.bos_token_id
    rows_all, info = ET.build_rows(sh, cap=CAP)
    assert all(r['ids'] and r['ids'][0] == bos for r in rows_all), f'BOS nie we wszystkich wierszach dla {model_name}'
    by_task = {}
    for t in tasks:
        by_task[t] = [r for r in rows_all if r['task'] == t and r['set'] == 'TEST']
    return by_task, info, rows_all, bos


def build_verified_task_rows(tasks=TASKS):
    """Buduje wiersze TEST z BOS dla obu modeli i weryfikuje identyczność ids/pos_id/neg_id."""
    by_p, info_p, all_p, bos_p = build_task_rows(PARENT, tasks)
    by_c, _, all_c, bos_c = build_task_rows(CHILD, tasks)
    assert bos_p == bos_c, f'różny bos_token_id: {PARENT}={bos_p} vs {CHILD}={bos_c}'
    sig_p = [(r['task'], r['set'], r['block'], r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in all_p]
    sig_c = [(r['task'], r['set'], r['block'], r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in all_c]
    assert sig_p == sig_c, f'identyfikatory tokenów {PARENT} != {CHILD}'
    all_rows_sha = sha_obj([(r['task'], r['set'], r['block'], r['text'], r['ids']) for r in all_p])
    return by_p, info_p, all_rows_sha, bos_p


def select_15_pairs_from_mistral_dla():
    """Wybiera dokładnie 15 unikalnych (L, n) w L in 8..23 (max 5 na zadanie) wyłącznie z dla_Mistral-7B-v0.1_*.npz."""
    per_task = {}
    source_sha = {}
    for t in TASKS:
        npz_path = DLA_SRC_DIR / f'dla_Mistral-7B-v0.1_{t}.npz'
        assert npz_path.exists(), f'brak pliku {npz_path}'
        source_sha[str(npz_path.relative_to(ROOT))] = sha_file_stream(npz_path)
        z = np.load(npz_path)
        by_ln = {}
        for k in z.files:
            cls = k[2:]
            arr = z[k]
            assert arr.shape == (N_LAYERS_MAP[PARENT], EXPECTED_FF), f'nieoczekiwany kształt {npz_path.name}/{k}: {arr.shape}'
            for l in MIDBLOCK_LAYERS:
                for n in np.nonzero(np.abs(arr[l]) >= A_SEL_THR)[0]:
                    n = int(n)
                    v = float(arr[l, n])
                    both = {kk[2:]: float(z[kk][l, n]) for kk in z.files}
                    cur = by_ln.get((l, n))
                    if cur is None or abs(v) > abs(cur[0]):
                        by_ln[(l, n)] = (v, cls, both)
        per_task[t] = sorted(
            [(abs(v), l, n, cls, v, both) for (l, n), (v, cls, both) in by_ln.items()],
            key=lambda x: (-x[0], x[1], x[2]),
        )

    chosen = []
    seen_ln = set()
    cnt = {t: 0 for t in TASKS}
    ptr = {t: 0 for t in TASKS}
    while len(chosen) < N_PAIRS:
        progressed = False
        for t in TASKS:
            if len(chosen) >= N_PAIRS:
                break
            if cnt[t] >= MAX_PER_TASK:
                continue
            lst = per_task[t]
            while ptr[t] < len(lst) and (lst[ptr[t]][1], lst[ptr[t]][2]) in seen_ln:
                ptr[t] += 1
            if ptr[t] < len(lst):
                _, l, n, cls, a_val, both = lst[ptr[t]]
                ptr[t] += 1
                seen_ln.add((l, n))
                cnt[t] += 1
                chosen.append((t, l, n, cls, a_val, both))
                progressed = True
        if not progressed:
            break

    assert len(chosen) == N_PAIRS, f'oczekiwano {N_PAIRS} par, wybrano {len(chosen)}'
    assert len({(l, n) for _, l, n, _, _, _ in chosen}) == N_PAIRS
    assert all(cnt[t] <= MAX_PER_TASK for t in TASKS)

    # Sprawdź mapę DUS SOLAR (bez podglądania SOLAR-10.7B-v1.0 DLA/wag)
    dus_path = ROOT / 'analysis' / 'families_20261118' / 'dus_map_SOLAR.json'
    dus = jload(dus_path)
    assert all(x['gate_cos'] - x['gate_cos2'] >= 0.5 for x in dus['layers']), 'dus_map_SOLAR: słaby margines best_parent'
    par_map = {x['child']: x['best_parent'] for x in dus['layers']}
    copies = {}
    for c in sorted(par_map):
        copies.setdefault(par_map[c], []).append(c)
    for l in MIDBLOCK_LAYERS:
        assert copies[l] == [l, l + 16], f'mapa DUS niezgodna dla L{l}: {copies.get(l)}'

    # Losowe kontrole zamrożone deterministycznie (bez podglądania SOLAR-10.7B-v1.0)
    cfg_p = jload(MODEL_DIR[PARENT] / 'config.json')
    cfg_c = jload(MODEL_DIR[CHILD] / 'config.json')
    ff = int(cfg_p['intermediate_size'])
    assert ff == int(cfg_c['intermediate_size']) == EXPECTED_FF, (ff, cfg_c['intermediate_size'])
    assert int(cfg_p['num_hidden_layers']) == N_LAYERS_MAP[PARENT]
    assert int(cfg_c['num_hidden_layers']) == N_LAYERS_MAP[CHILD]

    target_n_by_l = {}
    for _, l, n, _, _, _ in chosen:
        target_n_by_l.setdefault(l, set()).add(n)

    rng = np.random.default_rng(SEED_RAND_CTRL)
    used_rand = {}
    pairs = []
    for idx, (t, l, n, cls, a_val, both) in enumerate(chosen, 1):
        excl_low = target_n_by_l.get(l, set()) | used_rand.get(l, set())
        while True:
            r1 = int(rng.integers(ff))
            if r1 not in excl_low:
                used_rand.setdefault(l, set()).add(r1)
                break
        l2 = l + 16
        excl_high = target_n_by_l.get(l, set()) | used_rand.get(l2, set())
        while True:
            r2 = int(rng.integers(ff))
            if r2 not in excl_high:
                used_rand.setdefault(l2, set()).add(r2)
                break
        pairs.append(dict(
            pair_id=f'P{idx:02d}_{t}_L{l}N{n}',
            task=t,
            target_cls=cls,
            L=l,
            clone_1_L=l,
            clone_2_L=l2,
            n=n,
            a_sel_target_cls=float(a_val),
            a_sel_by_class=both,
            ctrl_L_random=r1,
            ctrl_L16_random=r2,
        ))
    return pairs, cnt, source_sha, dus_path


def freeze_z1(update_code_only=False):
    if update_code_only and FROZEN_PATH.exists():
        fz = jload(FROZEN_PATH)
        fz['code_sha256'] = sha_file_stream(Path(__file__))
        fz['manifest_sha256'] = sha_obj({k: v for k, v in fz.items() if k != 'manifest_sha256'})
        jdump(FROZEN_PATH, fz)
        log('Zaktualizowano code_sha256 w FROZEN_Z1_MIDBLOCK_SOLAR.json:', fz['code_sha256'][:16])
        return fz

    assert not (UNITS_DIR.exists() and list(UNITS_DIR.glob('*.npz'))), 'istnieją już jednostki NPZ — zamrożenie po fakcie niedozwolone'
    pairs, cnt, source_sha, dus_path = select_15_pairs_from_mistral_dla()
    rows_by_task, _, all_rows_sha, bos_id = build_verified_task_rows(TASKS)
    rows_meta = {
        t: [dict(text=r['text'], ids=r['ids'], pos_id=r['pos_id'], neg_id=r['neg_id'], cls=r['cls'], block=r['block']) for r in rows_by_task[t]]
        for t in TASKS
    }

    e3_tasks_json = DLA_SRC_DIR / 'tasks_E3_Yi.json'
    assert e3_tasks_json.exists(), f'brak pliku {e3_tasks_json}'
    tasks_meta = jload(e3_tasks_json)
    assert tasks_meta.get('rows_sha') == all_rows_sha, (
        f'rows_sha niezgodny z {e3_tasks_json}: {all_rows_sha} != {tasks_meta.get("rows_sha")}'
    )
    assert tasks_meta.get('ids_equal') is True and tasks_meta.get('bos', {}).get('bos_in_ids') is True

    e3s_frozen = jload(LIN_DIR / 'FROZEN_E3b_SOLAR.json')
    for m, rev in e3s_frozen['revisions'].items():
        for fname, h in rev.items():
            fp = MODEL_DIR[m] / fname
            assert fp.exists(), f'brak pliku modelu {fp}'
            assert sha_file_stream(fp) == h, f'zmieniony plik modelu {m}/{fname}'
    for m, sizes in e3s_frozen['shard_sizes'].items():
        for fname, nbytes in sizes.items():
            fp = MODEL_DIR[m] / fname
            assert fp.exists(), f'brak shardu modelu {fp}'
            assert fp.stat().st_size == nbytes, f'zmieniony rozmiar shardu {m}/{fname}'

    source_sha[str(e3_tasks_json.relative_to(ROOT))] = sha_file_stream(e3_tasks_json)
    source_sha[str(dus_path.relative_to(ROOT))] = sha_file_stream(dus_path)
    source_sha[str((LIN_DIR / 'FROZEN_E3b_SOLAR.json').relative_to(ROOT))] = sha_file_stream(LIN_DIR / 'FROZEN_E3b_SOLAR.json')

    fz = dict(
        name='lineage_v5_midblock_solar_pilot_Z1',
        created_at=time.strftime('%F %T'),
        models=dict(parent=PARENT, child=CHILD),
        block='midblock_8_23',
        tasks=TASKS,
        counts_per_task=cnt,
        bos_policy=dict(
            bos_token_id=int(bos_id),
            bos_in_ids=True,
            ids_equal=True,
            note='BOS doklejany ręcznie na początku każdego promptu dla obu modeli (jak SOLAR_E3B_CUDA_MAIN / run_e3b_solar.py)',
        ),
        selection_rule=dict(
            source='runs/SOLAR_E3B_RUNPOD_20261129/SOLAR_E3B_CUDA_MAIN/dla_Mistral-7B-v0.1_*.npz (SEL wyłącznie, zero podglądania SOLAR-10.7B-v1.0)',
            layers='8..23',
            a_sel_min_abs=A_SEL_THR,
            max_per_task=MAX_PER_TASK,
            n_pairs=N_PAIRS,
            ordering='round-robin po zadaniach wg malejącego max|a| na SEL, unikalne (L, n)',
        ),
        control_rule=dict(
            matched='najbliższy neuron tej samej warstwy wg |log(|act|_j/|act|_n)| + |log(||w_down_j||/||w_down_n||)| w base_pass TEST (bez użycia pos/neg/efektu)',
            random=f'losowy indeks z warstwy (seed={SEED_RAND_CTRL}), rozłączny z celami i innymi losowymi',
            ctrl_joint='(L, ctrl_L_matched) + (L+16, ctrl_L16_matched)',
        ),
        pairs=pairs,
        pairs_sha256=sha_obj(pairs),
        all_rows_sha256=all_rows_sha,
        test_rows_sha256=sha_obj(rows_meta),
        test_row_counts={t: len(rows_by_task[t]) for t in TASKS},
        source_sha256=source_sha,
        expected_model_revisions=e3s_frozen['revisions'],
        expected_shard_sizes=e3s_frozen['shard_sizes'],
        code_sha256=sha_file_stream(Path(__file__)),
    )
    fz['manifest_sha256'] = sha_obj({k: v for k, v in fz.items() if k != 'manifest_sha256'})
    jdump(FROZEN_PATH, fz)
    log('Zapisano FROZEN_Z1_MIDBLOCK_SOLAR.json', f'pairs={len(pairs)}', f'counts={cnt}', f'pairs_sha={fz["pairs_sha256"][:16]}')
    return fz


def verify_freeze(check_models=()):
    assert FROZEN_PATH.exists(), f'brak {FROZEN_PATH}'
    fz = jload(FROZEN_PATH)
    expected_m = sha_obj({k: v for k, v in fz.items() if k != 'manifest_sha256'})
    assert fz['manifest_sha256'] == expected_m, 'manifest_sha256 niezgodny'
    assert fz['pairs_sha256'] == sha_obj(fz['pairs']), 'pairs_sha256 niezgodny'
    assert fz['code_sha256'] == sha_file_stream(Path(__file__)), 'code_sha256 niezgodny z run_midblock_solar.py'
    assert len(fz['pairs']) == N_PAIRS and len({(p['L'], p['n']) for p in fz['pairs']}) == N_PAIRS
    for rel_p, h in fz['source_sha256'].items():
        assert sha_file_stream(ROOT / rel_p) == h, f'zmieniony plik źródłowy: {rel_p}'
    for m, rev in fz['expected_model_revisions'].items():
        for fname, h in rev.items():
            fp = MODEL_DIR[m] / fname
            assert fp.exists(), f'brak pliku modelu {fp}'
            if (m in check_models) or not fname.endswith('.safetensors'):
                assert sha_file_stream(fp) == h, f'zmieniony plik modelu {m}/{fname}'
    for m, sizes in fz.get('expected_shard_sizes', {}).items():
        for fname, nbytes in sizes.items():
            fp = MODEL_DIR[m] / fname
            assert fp.exists(), f'brak shardu modelu {fp}'
            assert fp.stat().st_size == nbytes, f'zmieniony rozmiar shardu {m}/{fname}'
    log('Weryfikacja FROZEN_Z1_MIDBLOCK_SOLAR.json PASS', f'checked_weights={list(check_models)}')
    return fz


# ------------------------------------------------------------------ dwuwarstwowe strumieniowanie ablacji
def step_last_with_edits(S, x, Kb, Vb, T, frozen, bvar, chunk_edits, P_T, capture_dict=None, layer_idx=None):
    """Wersja DP.Stream.step_last obsługująca wyzerowanie neuronów na wejściu down_proj w dowolnej warstwie."""
    L = S.layer
    A = L.self_attn
    R = x.shape[0]
    c, si = S.cossin(T)
    h, var_in = S.rms(x, L.input_layernorm.weight, frozen, None if bvar is None else bvar['in'])
    q = F.linear(h, A.q_proj.weight, A.q_proj.bias).view(R, S.nkv, S.nh // S.nkv, S.hd)
    k = F.linear(h, A.k_proj.weight, A.k_proj.bias).view(R, S.nkv, S.hd)
    v = F.linear(h, A.v_proj.weight, A.v_proj.bias).view(R, S.nkv, S.hd)
    cl, sl = c[T - 1], si[T - 1]
    q = q * cl + S.rh(q) * sl
    k = k * cl + S.rh(k) * sl
    Kb_v = Kb.view(R, T - 1, S.nkv, S.hd)
    Kr = Kb_v * c[:T - 1, None] + S.rh(Kb_v) * si[:T - 1, None]
    K = torch.cat([Kr, k[:, None]], 1)
    V = torch.cat([Vb.view(R, T - 1, S.nkv, S.hd), v[:, None]], 1)
    sc = torch.einsum('rgkd,rtgd->rgkt', q, K) * S.scaling
    p = torch.softmax(sc, -1)
    o = torch.einsum('rgkt,rtgd->rgkd', p, V).reshape(R, S.nh * S.hd)
    x = x + F.linear(o, A.o_proj.weight, A.o_proj.bias)
    h2, var_post = S.rms(x, L.post_attention_layernorm.weight, frozen, None if bvar is None else bvar['post'])
    mid = L.mlp.act_fn(L.mlp.gate_proj(h2)) * L.mlp.up_proj(h2)
    if chunk_edits:
        for local_j, edits in chunk_edits.items():
            sl_r = slice(local_j * P_T, (local_j + 1) * P_T)
            for neu, fac in edits:
                if capture_dict is not None:
                    capture_dict[(local_j, layer_idx, neu)] = mid[sl_r, neu].detach().clone()
                if fac != 0.0:
                    mid[sl_r, neu] = mid[sl_r, neu] * (1.0 - fac)
    m = L.mlp.down_proj(mid)
    return x + m, var_in, var_post


def run_group_multi(S, C, rows, l0, variants, chunk_rows=CHUNK_ROWS, tol=TOL):
    """Strumieniowa ablacja jedno- lub wielowarstwowa od warstwy l0.

    variants: lista (label, edits_by_layer_dict, frozen_bool) gdzie min(edits_by_layer_dict) >= l0.
    Zwraca (M [V, P], check_records, captured_later_acts {(v_idx, layer, neu): Tensor[P]}).
    """
    P = len(rows)
    V = len(variants)
    by = C['by']
    hout = C['hin'][l0 + 1] if l0 + 1 < S.L else C['hfin']
    A0 = C['act'][l0]
    cols0 = C['wcols'][l0]
    X = torch.stack([
        hout - sum(
            (A0[:, int(n)][:, None] * float(f) * cols0[int(n)][None] for n, f in ed_map.get(l0, [])),
            torch.zeros_like(hout),
        )
        for _, ed_map, _ in variants
    ])
    fro = torch.tensor([bool(f) for _, _, f in variants])
    later_layers = {l for _, ed_map, _ in variants for l in ed_map if l > l0}
    captured = {}
    for vi, (_, ed_map, _) in enumerate(variants):
        for l, eds in ed_map.items():
            if l > l0:
                for neu, _ in eds:
                    captured[(vi, l, int(neu))] = torch.zeros(P, dtype=torch.float32)

    check = []
    with torch.inference_mode():
        for l in range(l0 + 1, S.L):
            S.load(l)
            has_edits_here = l in later_layers
            for T, idx in by.items():
                idx_t = torch.tensor(idx, dtype=torch.long)
                P_T = len(idx)
                Kb, Vb = C['kv'][l][T]
                xb = C['hin'][l][idx_t]
                yb, vin, vpost = S.step_last(xb, Kb, Vb, T)
                ref = (C['hin'][l + 1] if l + 1 < S.L else C['hfin'])[idx_t]
                err = float((yb - ref).abs().max())
                scale = float(ref.abs().max())
                check.append(dict(layer=l, T=T, max_abs_diff=err, ref_max=scale))
                if err > tol * (1.0 + scale):
                    raise RuntimeError(f'KV-step self-check failed at layer {l} T={T}: {err} vs scale {scale}')

                k = max(1, chunk_rows // P_T)
                for v0 in range(0, V, k):
                    vs = list(range(v0, min(V, v0 + k)))
                    R = len(vs) * P_T
                    x = X[vs][:, idx_t].reshape(R, S.d)
                    fr = fro[vs].repeat_interleave(P_T)
                    bv = {'in': vin.repeat(len(vs)), 'post': vpost.repeat(len(vs))}
                    Kb_r = Kb.repeat(len(vs), 1, 1)
                    Vb_r = Vb.repeat(len(vs), 1, 1)
                    if not has_edits_here:
                        y, _, _ = S.step_last(x, Kb_r, Vb_r, T, fr, bv)
                    else:
                        chunk_edits = {}
                        for lj, vi in enumerate(vs):
                            eds = variants[vi][1].get(l)
                            if eds:
                                chunk_edits[lj] = [(int(n), float(f)) for n, f in eds]
                        if not chunk_edits:
                            y, _, _ = S.step_last(x, Kb_r, Vb_r, T, fr, bv)
                        else:
                            cap_local = {}
                            y, _, _ = step_last_with_edits(
                                S, x, Kb_r, Vb_r, T, fr, bv, chunk_edits, P_T,
                                capture_dict=cap_local, layer_idx=l,
                            )
                            for (lj, ll, neu), act_vec in cap_local.items():
                                captured[(vs[lj], ll, neu)][idx_t] = act_vec
                    X[vs[0]:vs[-1] + 1, idx_t] = y.view(len(vs), P_T, S.d)
        du = C['du']
        M = torch.stack([S.margin(X[i], du, C['var_fin'] if fro[i] else None) for i in range(V)])
    return M, check, captured


# ------------------------------------------------------------------ testy przedstartowe: mini-modele FP32 + sham
def _run_mistral_mini_parity():
    """Szybka kontrola adaptera MistralConfig -> llama_cfg -> StreamL vs MistralForCausalLM FP32."""
    from transformers import MistralConfig, MistralForCausalLM
    from atlas import decomp_pron as DP
    from atlas.decomp_pron_llama import make_stream

    torch.manual_seed(101)
    cfg = MistralConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, sliding_window=4096,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False,
    )
    M = MistralForCausalLM(cfg).eval()
    l1, n1, pos, neg = 1, 11, 5, 9
    with torch.no_grad():
        M.lm_head.weight.mul_(8.0)
        E = M.get_output_embeddings().weight
        u = (E[pos] - E[neg]) * M.model.norm.weight
        u = u / u.norm()
        M.model.layers[l1].mlp.down_proj.weight[:, n1] = 3.0 * u
        M.model.layers[l1].mlp.gate_proj.weight[n1, :] += 0.3 * u
        M.model.layers[l1].mlp.up_proj.weight[n1, :] += 0.3 * u

    rng = np.random.default_rng(456)
    rows = [
        dict(ids=[1] + [int(x) for x in rng.integers(10, 97, int(rng.integers(4, 9)))], pos_id=pos, neg_id=neg, cls='x', block=f'mb{i}')
        for i in range(6)
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        M.save_pretrained(td_p, safe_serialization=True)
        S = make_stream(td_p)
        spec = dict(n_ctrl=0, _key='mini_mistral', _model='mini_mistral')
        C = DP.base_pass(S, rows, [l1], {l1: []}, spec, td_p / 'cm.pt')
        C['wcols'][l1] = {n1: S.W.get(f'model.layers.{l1}.mlp.down_proj.weight')[:, n1].clone()}
        variants = [('sham_mistral', {l1: [(n1, 0.0)]}, False), ('single_mistral', {l1: [(n1, 1.0)]}, False)]
        Mg, chk, _ = run_group_multi(S, C, rows, l1, variants, chunk_rows=1024, tol=1e-4)
        d_sham = (Mg[0] - C['margin_base']).numpy()
        d_single = (Mg[1] - C['margin_base']).numpy()
        a_single = DP.direct_terms(S, C, dict(layer=l1, edit=[(n1, 1.0)]))[0].numpy()

    st = {}
    M.model.norm.register_forward_pre_hook(lambda m, args: st.__setitem__('h', args[0][:, -1].detach().clone()))

    def hf_eval(fac):
        acts = []
        def pre(m, args):
            h = args[0].clone()
            acts.append(float(h[0, -1, n1]))
            if fac != 0.0:
                h[:, -1, n1] = h[:, -1, n1] * (1.0 - fac)
            return (h,)
        hk = M.model.layers[l1].mlp.down_proj.register_forward_pre_hook(pre) if fac is not None else None
        margins, hfin = [], []
        with torch.inference_mode():
            for r in rows:
                lo = M(torch.tensor([r['ids']])).logits[0, -1]
                margins.append(float(lo[pos] - lo[neg]))
                hfin.append(st['h'][0])
        if hk is not None:
            hk.remove()
        return np.array(margins), torch.stack(hfin), np.array(acts)

    mb_hf, hb_hf, _ = hf_eval(None)
    m_sh, _, _ = hf_eval(0.0)
    m_ab, _, act_hf = hf_eval(1.0)
    g = M.model.norm.weight.detach()
    du = (E[pos] - E[neg]).detach()
    rs = torch.rsqrt(hb_hf.pow(2).mean(-1) + cfg.rms_norm_eps)
    a_hf = (-(torch.tensor(act_hf, dtype=torch.float32)[:, None] * M.model.layers[l1].mlp.down_proj.weight.detach()[:, n1][None] * g[None] * du[None]).sum(-1) * rs).numpy()

    metrics = dict(
        mistral_base_margin_max_abs_diff=float(np.abs(C['margin_base'].numpy() - mb_hf).max()),
        mistral_sham_max_abs_d=float(np.abs(d_sham).max()),
        mistral_hf_sham_max_abs_d=float(np.abs(m_sh - mb_hf).max()),
        mistral_single_max_abs_d_diff=float(np.abs(d_single - (m_ab - mb_hf)).max()),
        mistral_single_max_abs_a_diff=float(np.abs(a_single - a_hf).max()),
        mistral_effect_abs_mean=float(np.abs(m_ab - mb_hf).mean()),
        mistral_kv_check_max_abs_diff=float(max([c['max_abs_diff'] for c in chk], default=0.0)),
    )
    return metrics


def run_preflight_mini_model():
    """Test sham (0=0) + parytet dwuwarstwowej ablacji (joint: L + L+16) na mini-Llama FP32 + adapter Mistral (<1e-5 logita)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from atlas import decomp_pron as DP
    from atlas.decomp_pron_llama import StreamL

    install_nommap()
    DP.log = lambda *a: None
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128,
        num_hidden_layers=20, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, tie_word_embeddings=False,
        rms_norm_eps=1e-5, rope_theta=10000.0,
    )
    M = LlamaForCausalLM(cfg).eval()
    l1, l2 = 2, 18  # l2 == l1 + 16!
    n1, n2 = 7, 19
    pos, neg = 5, 9
    with torch.no_grad():
        M.lm_head.weight.mul_(8.0)
        E = M.get_output_embeddings().weight
        u = (E[pos] - E[neg]) * M.model.norm.weight
        u = u / u.norm()
        M.model.layers[l1].mlp.down_proj.weight[:, n1] = 3.0 * u
        M.model.layers[l2].mlp.down_proj.weight[:, n2] = 3.0 * u
        M.model.layers[l1].mlp.gate_proj.weight[n1, :] += 0.3 * u
        M.model.layers[l1].mlp.up_proj.weight[n1, :] += 0.3 * u
        M.model.layers[l2].mlp.gate_proj.weight[n2, :] += 0.3 * u
        M.model.layers[l2].mlp.up_proj.weight[n2, :] += 0.3 * u

    rng = np.random.default_rng(123)
    rows = [
        dict(ids=[1] + [int(x) for x in rng.integers(10, 97, int(rng.integers(4, 9)))], pos_id=pos, neg_id=neg, cls='x', block=f'b{i}')
        for i in range(8)
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        M.save_pretrained(td_p, safe_serialization=True)
        S = StreamL(td_p)
        spec = dict(n_ctrl=0, _key='mini_joint', _model='mini')
        C = DP.base_pass(S, rows, [l1, l2], {l1: [], l2: []}, spec, td_p / 'c.pt')
        C['wcols'][l1] = {n1: S.W.get(f'model.layers.{l1}.mlp.down_proj.weight')[:, n1].clone()}
        C['wcols'][l2] = {n2: S.W.get(f'model.layers.{l2}.mlp.down_proj.weight')[:, n2].clone()}

        variants_l1 = [
            ('sham_single', {l1: [(n1, 0.0)]}, False),
            ('sham_joint', {l1: [(n1, 0.0)], l2: [(n2, 0.0)]}, False),
            ('clone_1', {l1: [(n1, 1.0)]}, False),
            ('joint', {l1: [(n1, 1.0)], l2: [(n2, 1.0)]}, False),
        ]
        Mg1, chk1, cap1 = run_group_multi(S, C, rows, l1, variants_l1, chunk_rows=1024, tol=1e-4)
        Mg2, chk2, _ = run_group_multi(S, C, rows, l2, [('clone_2', {l2: [(n2, 1.0)]}, False)], chunk_rows=1024, tol=1e-4)

        d_stream = {
            'sham_single': (Mg1[0] - C['margin_base']).numpy(),
            'sham_joint': (Mg1[1] - C['margin_base']).numpy(),
            'clone_1': (Mg1[2] - C['margin_base']).numpy(),
            'joint': (Mg1[3] - C['margin_base']).numpy(),
            'clone_2': (Mg2[0] - C['margin_base']).numpy(),
        }
        a_stream_1 = DP.direct_terms(S, C, dict(layer=l1, edit=[(n1, 1.0)]))[0].numpy()
        a_stream_2 = DP.direct_terms(S, C, dict(layer=l2, edit=[(n2, 1.0)]))[0].numpy()
        a_stream_sham = DP.direct_terms(S, C, dict(layer=l1, edit=[(n1, 0.0)]))[0].numpy()

    # Niezależna referencja HF FP32 z hookami
    st = {}
    M.model.norm.register_forward_pre_hook(lambda m, args: st.__setitem__('h', args[0][:, -1].detach().clone()))

    def hf_eval(edits_dict):
        hooks = []
        acts = {}
        for ll, nlist in edits_dict.items():
            def make_pre(layer_id, ns):
                def pre(m, args):
                    h = args[0].clone()
                    for nn, fac in ns:
                        acts[(layer_id, nn)] = h[:, -1, nn].detach().clone()
                        if fac != 0.0:
                            h[:, -1, nn] = h[:, -1, nn] * (1.0 - fac)
                    return (h,)
                return pre
            hooks.append(M.model.layers[ll].mlp.down_proj.register_forward_pre_hook(make_pre(ll, nlist)))
        margins, hfin, act_rec = [], [], []
        with torch.inference_mode():
            for r in rows:
                lo = M(torch.tensor([r['ids']])).logits[0, -1]
                margins.append(float(lo[pos] - lo[neg]))
                hfin.append(st['h'][0])
                if l2 in edits_dict:
                    act_rec.append(float(acts[(l2, n2)][0]))
                elif l1 in edits_dict:
                    act_rec.append(float(acts[(l1, n1)][0]))
        for hk in hooks:
            hk.remove()
        return np.array(margins), torch.stack(hfin), np.array(act_rec)

    mb_hf, hb_hf, _ = hf_eval({})
    g = M.model.norm.weight.detach()
    du = (E[pos] - E[neg]).detach()
    rs = torch.rsqrt(hb_hf.pow(2).mean(-1) + cfg.rms_norm_eps)

    m_c1, _, act_hf_1 = hf_eval({l1: [(n1, 1.0)]})
    m_c2, _, act_hf_2 = hf_eval({l2: [(n2, 1.0)]})
    m_jt, _, act_hf_j2 = hf_eval({l1: [(n1, 1.0)], l2: [(n2, 1.0)]})
    m_sh, _, _ = hf_eval({l1: [(n1, 0.0)], l2: [(n2, 0.0)]})

    a_hf_1 = (-(torch.tensor(act_hf_1, dtype=torch.float32)[:, None] * M.model.layers[l1].mlp.down_proj.weight.detach()[:, n1][None] * g[None] * du[None]).sum(-1) * rs).numpy()
    a_hf_2 = (-(torch.tensor(act_hf_2, dtype=torch.float32)[:, None] * M.model.layers[l2].mlp.down_proj.weight.detach()[:, n2][None] * g[None] * du[None]).sum(-1) * rs).numpy()

    d_hf = {
        'clone_1': m_c1 - mb_hf,
        'clone_2': m_c2 - mb_hf,
        'joint': m_jt - mb_hf,
        'sham_joint': m_sh - mb_hf,
    }
    diffs = {
        'base_margin_max_abs_diff': float(np.abs(C['margin_base'].numpy() - mb_hf).max()),
        'sham_single_max_abs_d': float(np.abs(d_stream['sham_single']).max()),
        'sham_single_max_abs_a': float(np.abs(a_stream_sham).max()),
        'sham_joint_max_abs_d': float(np.abs(d_stream['sham_joint']).max()),
        'clone_1_max_abs_d_diff': float(np.abs(d_stream['clone_1'] - d_hf['clone_1']).max()),
        'clone_2_max_abs_d_diff': float(np.abs(d_stream['clone_2'] - d_hf['clone_2']).max()),
        'joint_max_abs_d_diff': float(np.abs(d_stream['joint'] - d_hf['joint']).max()),
        'clone_1_max_abs_a_diff': float(np.abs(a_stream_1 - a_hf_1).max()),
        'clone_2_max_abs_a_diff': float(np.abs(a_stream_2 - a_hf_2).max()),
        'joint_l2_act_capture_max_diff': float(np.abs(cap1[(3, l2, n2)].numpy() - act_hf_j2).max()),
        'effect_clone_1_abs_mean': float(np.abs(d_hf['clone_1']).mean()),
        'effect_clone_2_abs_mean': float(np.abs(d_hf['clone_2']).mean()),
        'effect_joint_abs_mean': float(np.abs(d_hf['joint']).mean()),
        'joint_diff_from_sum_max': float(np.abs(d_hf['joint'] - (d_hf['clone_1'] + d_hf['clone_2'])).max()),
        'kv_check_max_abs_diff': float(max([c['max_abs_diff'] for c in chk1 + chk2], default=0.0)),
    }
    mistral_metrics = _run_mistral_mini_parity()
    diffs.update(mistral_metrics)

    tol_preflight = 1e-5
    sham_pass = (
        diffs['sham_single_max_abs_d'] < tol_preflight
        and diffs['sham_single_max_abs_a'] < tol_preflight
        and diffs['sham_joint_max_abs_d'] < tol_preflight
        and float(np.abs(d_hf['sham_joint']).max()) < tol_preflight
        and diffs['mistral_sham_max_abs_d'] < tol_preflight
        and diffs['mistral_hf_sham_max_abs_d'] < tol_preflight
    )
    parity_pass = (
        diffs['base_margin_max_abs_diff'] < tol_preflight
        and diffs['clone_1_max_abs_d_diff'] < tol_preflight
        and diffs['clone_2_max_abs_d_diff'] < tol_preflight
        and diffs['joint_max_abs_d_diff'] < tol_preflight
        and diffs['clone_1_max_abs_a_diff'] < tol_preflight
        and diffs['clone_2_max_abs_a_diff'] < tol_preflight
        and diffs['joint_l2_act_capture_max_diff'] < tol_preflight
        and diffs['effect_clone_1_abs_mean'] > 0.1
        and diffs['effect_clone_2_abs_mean'] > 0.1
        and diffs['effect_joint_abs_mean'] > 0.1
        and diffs['mistral_base_margin_max_abs_diff'] < tol_preflight
        and diffs['mistral_single_max_abs_d_diff'] < tol_preflight
        and diffs['mistral_single_max_abs_a_diff'] < tol_preflight
        and diffs['mistral_effect_abs_mean'] > 0.1
    )
    out = dict(
        time=time.strftime('%F %T'),
        mini_model=dict(layers=20, l1=l1, l2=l2, n1=n1, n2=n2, dtype='float32', bos_in_ids=True),
        mini_mistral=dict(layers=4, l1=1, n1=11, sliding_window=4096, dtype='float32', bos_in_ids=True),
        tol=tol_preflight,
        sham_pass=bool(sham_pass),
        parity_pass=bool(parity_pass),
        PASS=bool(sham_pass and parity_pass),
        metrics=diffs,
    )
    jdump(PREFLIGHT_PATH, out)
    log(
        f"SHAM {'PASS' if sham_pass else 'FAIL'} (max_d_single={diffs['sham_single_max_abs_d']:.2e}, max_d_joint={diffs['sham_joint_max_abs_d']:.2e}, mistral={diffs['mistral_sham_max_abs_d']:.2e})",
        f"| PARITY {'PASS' if parity_pass else 'FAIL'} (joint_diff={diffs['joint_max_abs_d_diff']:.2e}, c1_diff={diffs['clone_1_max_abs_d_diff']:.2e}, c2_diff={diffs['clone_2_max_abs_d_diff']:.2e}, mistral_diff={diffs['mistral_single_max_abs_d_diff']:.2e})",
    )
    assert out['PASS'], f'Preflight FAILED: {out}'
    return out


# ------------------------------------------------------------------ pomiar TEST Mistral-7B-v0.1 i SOLAR-10.7B-v1.0
_STREAMS = {}
_WD_CACHE = {}


def get_stream(model_name):
    if model_name not in _STREAMS:
        from atlas import decomp_pron as DP, decomp_pron_llama as DL
        DP.log = lambda *a: None
        _STREAMS.clear()
        _WD_CACHE.clear()
        gc.collect()
        S = DL.make_stream(MODEL_DIR[model_name])
        assert S.L == N_LAYERS_MAP[model_name] and S.ff == EXPECTED_FF, (model_name, S.L, S.ff)
        _STREAMS[model_name] = S
        log('Załadowano StreamL:', model_name, f'L={S.L}', f'ff={S.ff}', f'rss={proc_stats()["rss_gib"]:.2f} GiB')
    return _STREAMS[model_name]


def release_streams():
    _STREAMS.clear()
    _WD_CACHE.clear()
    gc.collect()


def get_wd(model_name, layer):
    key = (model_name, layer)
    if key not in _WD_CACHE:
        if len(_WD_CACHE) > 6:
            _WD_CACHE.clear()
        _WD_CACHE[key] = get_stream(model_name).W.get(f'model.layers.{layer}.mlp.down_proj.weight')
    return _WD_CACHE[key]


def get_task_cache(model_name, task, rows, tlayers):
    from atlas import decomp_pron as DP
    S = get_stream(model_name)
    spec = dict(
        n_ctrl=0,
        _key=sha_obj([(r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in rows]),
        _model=model_name,
    )
    cf = CACHE_DIR / f'{model_name}_TEST_{task}.pt'
    if cf.exists():
        try:
            C = torch.load(cf, weights_only=False)
            if C['key'] == spec['_key'] and C.get('model') == model_name and set(tlayers).issubset(set(C['act'])):
                return S, C
        except Exception as exc:
            log('cache nieczytelny -> przeliczam:', cf.name, exc)
    guard()
    t = time.time()
    C = DP.base_pass(S, rows, sorted(tlayers), {l: [] for l in sorted(tlayers)}, spec, cf)
    st = proc_stats()
    log(f'base {model_name} TEST {task} ({len(rows)} wierszy, L0={min(tlayers)}) {time.time() - t:.1f}s | rss={st["rss_gib"]:.2f} peak={st["peak_gib"]:.2f} GiB')
    return S, C


def select_matched_controls(C, pairs_task, model_name, all_target_n_by_l, all_rand_by_l):
    """Wybiera dopasowane kontrole (|act| + ||w_down||) w base_pass bez podglądania etykiet/efektów."""
    rs = jload(RUNTIME_SEL_PATH) if RUNTIME_SEL_PATH.exists() else {}
    msel = rs.setdefault(model_name, {}).setdefault(pairs_task[0]['task'], {})
    if all(p['pair_id'] in msel for p in pairs_task):
        return msel

    layers_needed = set()
    for p in pairs_task:
        layers_needed.add(p['L'])
        if model_name == CHILD:
            layers_needed.add(p['L'] + 16)

    excl_by_l = {}
    for l in layers_needed:
        orig_l = l if l < 24 else l - 16
        ex = set(all_target_n_by_l.get(orig_l, set())) | set(all_rand_by_l.get(l, set()))
        excl_by_l[l] = ex

    used_matched = {}
    for p in pairs_task:
        pid = p['pair_id']
        if pid in msel:
            continue
        layers_for_p = [p['L']] if model_name == PARENT else [p['L'], p['L'] + 16]
        entry = {}
        for ll in layers_for_p:
            am = C['act'][ll].abs().mean(0).clamp_min(1e-6)
            wn = C['wnorm'][ll].clamp_min(1e-6)
            n = p['n']
            dist = (torch.log(am / am[n]).abs() + torch.log(wn / wn[n]).abs()).numpy().astype(float)
            excl = excl_by_l[ll] | used_matched.get(ll, set())
            dist[list(excl)] = np.inf
            best_j = int(np.argmin(dist))
            assert np.isfinite(dist[best_j]), f'brak kandydata kontroli dla {pid} L{ll}'
            used_matched.setdefault(ll, set()).add(best_j)
            entry[str(ll)] = dict(
                neuron=best_j,
                dist=float(dist[best_j]),
                abs_act_target=float(am[n]),
                abs_act_ctrl=float(am[best_j]),
                wnorm_target=float(wn[n]),
                wnorm_ctrl=float(wn[best_j]),
            )
        msel[pid] = entry
    jdump(RUNTIME_SEL_PATH, rs)
    return msel


def build_units_for_task(model_name, task, pairs_task, matched_map):
    """Tworzy listę jednostek do pomiaru dla (model_name, task)."""
    units = []
    if model_name == PARENT:
        by_l = {}
        for p in pairs_task:
            by_l.setdefault(p['L'], []).append(p)
        for l, plist in sorted(by_l.items()):
            variants = []
            for p in plist:
                pid = p['pair_id']
                cm = matched_map[pid][str(l)]['neuron']
                cr = p['ctrl_L_random']
                variants.append((f'{pid}|target', {l: [(p['n'], 1.0)]}, False, pid, 'target', (l, p['n'])))
                variants.append((f'{pid}|ctrl_matched', {l: [(cm, 1.0)]}, False, pid, 'ctrl_matched', (l, cm)))
                variants.append((f'{pid}|ctrl_random', {l: [(cr, 1.0)]}, False, pid, 'ctrl_random', (l, cr)))
            fname = UNITS_DIR / f'{model_name}__TEST__{task}__L{l:02d}.npz'
            units.append(dict(file=fname, model=model_name, task=task, l0=l, kind='parent', variants=variants))
    else:
        by_l = {}
        for p in pairs_task:
            by_l.setdefault(p['L'], []).append(p)
        for l, plist in sorted(by_l.items()):
            l2 = l + 16
            vars_low, vars_high = [], []
            for p in plist:
                pid = p['pair_id']
                cm1 = matched_map[pid][str(l)]['neuron']
                cm2 = matched_map[pid][str(l2)]['neuron']
                cr1 = p['ctrl_L_random']
                cr2 = p['ctrl_L16_random']
                vars_low.append((f'{pid}|clone_1', {l: [(p['n'], 1.0)]}, False, pid, 'clone_1', (l, p['n'])))
                vars_low.append((f'{pid}|ctrl1_matched', {l: [(cm1, 1.0)]}, False, pid, 'ctrl1_matched', (l, cm1)))
                vars_low.append((f'{pid}|ctrl1_random', {l: [(cr1, 1.0)]}, False, pid, 'ctrl1_random', (l, cr1)))
                vars_low.append((f'{pid}|joint', {l: [(p['n'], 1.0)], l2: [(p['n'], 1.0)]}, False, pid, 'joint', (l, p['n'], l2, p['n'])))
                vars_low.append((f'{pid}|ctrl_joint', {l: [(cm1, 1.0)], l2: [(cm2, 1.0)]}, False, pid, 'ctrl_joint', (l, cm1, l2, cm2)))

                vars_high.append((f'{pid}|clone_2', {l2: [(p['n'], 1.0)]}, False, pid, 'clone_2', (l2, p['n'])))
                vars_high.append((f'{pid}|ctrl2_matched', {l2: [(cm2, 1.0)]}, False, pid, 'ctrl2_matched', (l2, cm2)))
                vars_high.append((f'{pid}|ctrl2_random', {l2: [(cr2, 1.0)]}, False, pid, 'ctrl2_random', (l2, cr2)))
            units.append(dict(
                file=UNITS_DIR / f'{model_name}__TEST__{task}__L{l:02d}__low.npz',
                model=model_name, task=task, l0=l, kind='child_low', variants=vars_low,
            ))
            units.append(dict(
                file=UNITS_DIR / f'{model_name}__TEST__{task}__L{l2:02d}__high.npz',
                model=model_name, task=task, l0=l2, kind='child_high', variants=vars_high,
            ))
    return units


def run_and_save_unit(S, C, rows, unit):
    from atlas import decomp_pron as DP
    l0 = unit['l0']
    variants_spec = [(lbl, ed_map, fro) for lbl, ed_map, fro, _, _, _ in unit['variants']]

    for _, ed_map, _ in variants_spec:
        for ll, eds in ed_map.items():
            cols_l = C['wcols'].setdefault(ll, {})
            Wd = None
            for neu, _ in eds:
                neu = int(neu)
                if neu not in cols_l:
                    if Wd is None:
                        Wd = get_wd(unit['model'], ll)
                    cols_l[neu] = Wd[:, neu].clone()

    t = time.time()
    M, chk, cap = run_group_multi(S, C, rows, l0, variants_spec, CHUNK_ROWS, TOL)
    sec = time.time() - t
    d_mat = (M - C['margin_base'][None]).numpy()

    a_base = np.zeros((len(variants_spec), len(rows)), dtype=np.float64)
    dfull_base = np.zeros((len(variants_spec), len(rows)), dtype=np.float64)
    a_l2_joint = np.full((len(variants_spec), len(rows)), np.nan, dtype=np.float64)
    act_l2_base = np.full((len(variants_spec), len(rows)), np.nan, dtype=np.float64)
    act_l2_joint = np.full((len(variants_spec), len(rows)), np.nan, dtype=np.float64)

    rs = torch.rsqrt(C['var_fin'] + S.eps)
    gdu = S.g[None] * C['du']
    for vi, (_, ed_map, _) in enumerate(variants_spec):
        a_sum = torch.zeros(len(rows), dtype=torch.float32)
        dv_sum = torch.zeros((len(rows), S.d), dtype=torch.float32)
        for ll, eds in sorted(ed_map.items()):
            a_part, _ = DP.direct_terms(S, C, dict(layer=ll, edit=eds))
            a_sum = a_sum + a_part
            A_ll = C['act'][ll]
            cols_ll = C['wcols'][ll]
            dv_sum = dv_sum + sum(
                (A_ll[:, int(n)][:, None] * float(f) * cols_ll[int(n)][None] for n, f in eds),
                torch.zeros_like(C['hfin']),
            )
            if ll > l0 and len(eds) == 1:
                neu = int(eds[0][0])
                act_b = A_ll[:, neu].numpy()
                act_j = cap[(vi, ll, neu)].numpy()
                act_l2_base[vi] = act_b
                act_l2_joint[vi] = act_j
                wcol = cols_ll[neu]
                a_j = (-(cap[(vi, ll, neu)][:, None] * wcol[None] * gdu).sum(-1) * rs).numpy()
                a_l2_joint[vi] = a_j
        a_base[vi] = a_sum.numpy()
        dfull_base[vi] = (S.margin(C['hfin'] - dv_sum, C['du']) - C['margin_base']).numpy()

    labels = np.array([lbl for lbl, _, _, _, _, _ in unit['variants']])
    pair_ids = np.array([pid for _, _, _, pid, _, _ in unit['variants']])
    roles = np.array([role for _, _, _, _, role, _ in unit['variants']])
    cls_arr = np.array([r['cls'] for r in rows])
    blk_arr = np.array([r['block'] for r in rows])
    chk_max = max([c['max_abs_diff'] for c in chk], default=0.0)

    tmp = unit['file'].with_name(unit['file'].stem + '.tmp.npz')
    np.savez_compressed(
        tmp,
        labels=labels,
        pair_ids=pair_ids,
        roles=roles,
        cls=cls_arr,
        block=blk_arr,
        d=d_mat,
        a=a_base,
        direct_full=dfull_base,
        margin_base=C['margin_base'].numpy(),
        act_l2_base=act_l2_base,
        act_l2_joint=act_l2_joint,
        a_l2_joint=a_l2_joint,
        kv_check_max=np.array(chk_max, dtype=np.float64),
    )
    os.replace(tmp, unit['file'])
    return sec, chk_max


def run_real_sham_check(model_name, task, rows, pair, tlayers, real_sham_dict):
    """Dodatkowy szybki test sham (factor=0.0) na prawdziwych wagach Mistral-7B-v0.1 / SOLAR-10.7B-v1.0."""
    key = f'{model_name}_{task}'
    if key in real_sham_dict:
        return
    l = pair['L']
    n = pair['n']
    if model_name == PARENT:
        tl = sorted(set(tlayers) | {l})
        ed_map = {l: [(n, 0.0)]}
    else:
        l2 = l + 16
        tl = sorted(set(tlayers) | {l, l2})
        ed_map = {l: [(n, 0.0)], l2: [(n, 0.0)]}
    S, C = get_task_cache(model_name, task, rows, tl)
    for ll in ed_map:
        Wd = get_wd(model_name, ll)
        C['wcols'].setdefault(ll, {})[n] = Wd[:, n].clone()
    M, chk, _ = run_group_multi(S, C, rows, l, [('real_sham', ed_map, False)], CHUNK_ROWS, TOL)
    max_d = float((M[0] - C['margin_base']).abs().max())
    kv_max = max([c['max_abs_diff'] for c in chk], default=0.0)
    passed = max_d <= 1e-4
    real_sham_dict[key] = dict(
        model=model_name, task=task, L=l, n=n,
        kind='single' if model_name == PARENT else 'joint_L_plus_L16',
        max_abs_d=max_d, kv_check_max=kv_max, PASS=bool(passed),
    )
    jdump(REAL_SHAM_PATH, real_sham_dict)
    log(f"REAL SHAM {model_name} {'PASS' if passed else 'FAIL'} max_abs_d={max_d:.2e} kv_max={kv_max:.2e}")
    assert passed, f'Real sham failed for {model_name}: {max_d}'


class Progress:
    def __init__(self, total_units, total_weight):
        self.total_units = total_units
        self.total_weight = float(max(total_weight, 1e-9))
        self.done_units = 0
        self.done_weight = 0.0
        self.work_weight = 0.0
        self.sec_work = 0.0

    def tick(self, weight, sec, label, already_done=False):
        self.done_units += 1
        self.done_weight += float(weight)
        if not already_done:
            self.work_weight += float(weight)
            self.sec_work += float(sec)
        pct = 100.0 * self.done_weight / self.total_weight
        rem_s = (
            max(self.total_weight - self.done_weight, 0.0) * (self.sec_work / max(self.work_weight, 1e-9))
            if self.sec_work > 0 and self.work_weight > 0 else 0.0
        )
        st = proc_stats()
        if not already_done:
            log(f'{self.done_units}/{self.total_units} ({pct:.1f}%) ETA {rem_s / 60:.1f} min | {label} {sec:.1f}s | rss={st["rss_gib"]:.2f} peak={st["peak_gib"]:.2f} GiB')
        jdump(ETA_PATH, dict(
            elapsed_s=time.time() - T0,
            eta_s=rem_s,
            units_done=self.done_units,
            units_total=self.total_units,
            pct=pct,
            rss_gib=st['rss_gib'],
            peak_gib=st['peak_gib'],
            free_ram_gib=st['free_ram_gib'],
            time=time.strftime('%F %T'),
        ))


def unit_weight(unit, n_rows, n_layers):
    v = len(unit['variants'])
    return float(n_rows * v * max(n_layers - unit['l0'], 1))


def run_all():
    lowprio()
    install_nommap()
    UNITS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log('Start midblock_solar_pilot PID=', os.getpid(), 'threads=', THREADS, 'free_ram=', f'{free_gb():.2f} GiB')

    # 1) Preflight sham + parytet dwuwarstwowej ablacji (mini-model FP32 < 1e-5) PRZED startem TEST
    run_preflight_mini_model()

    # 2) Weryfikacja zamrożenia (konfiguracje/tokenizery/rozmiary shardów/kod/źródła natychmiast; spójność z BOS)
    fz = verify_freeze(check_models=())
    pairs = fz['pairs']
    all_target_n_by_l = {}
    all_rand_by_l = {}
    for p in pairs:
        all_target_n_by_l.setdefault(p['L'], set()).add(p['n'])
        all_rand_by_l.setdefault(p['L'], set()).add(p['ctrl_L_random'])
        all_rand_by_l.setdefault(p['L'] + 16, set()).add(p['ctrl_L16_random'])

    rows_by_task, _, all_rows_sha, _ = build_verified_task_rows(TASKS)
    rows_meta = {
        t: [dict(text=r['text'], ids=r['ids'], pos_id=r['pos_id'], neg_id=r['neg_id'], cls=r['cls'], block=r['block']) for r in rows_by_task[t]]
        for t in TASKS
    }
    assert sha_obj(rows_meta) == fz['test_rows_sha256'], 'test_rows_sha256 niezgodny z FROZEN_Z1_MIDBLOCK_SOLAR.json'
    assert all_rows_sha == fz['all_rows_sha256'], 'all_rows_sha256 niezgodny z FROZEN_Z1_MIDBLOCK_SOLAR.json'

    by_task_pairs = {t: [p for p in pairs if p['task'] == t] for t in TASKS}
    est_units = []
    for m in (PARENT, CHILD):
        Lm = N_LAYERS_MAP[m]
        for t in TASKS:
            ps = by_task_pairs[t]
            ls = sorted({p['L'] for p in ps})
            for l in ls:
                n_p = sum(1 for p in ps if p['L'] == l)
                if m == PARENT:
                    est_units.append((m, t, l, len(rows_by_task[t]) * (3 * n_p) * max(Lm - l, 1)))
                else:
                    est_units.append((m, t, l, len(rows_by_task[t]) * (5 * n_p) * max(Lm - l, 1)))
                    est_units.append((m, t, l + 16, len(rows_by_task[t]) * (3 * n_p) * max(Lm - (l + 16), 1)))
    pg = Progress(len(est_units), sum(x[3] for x in est_units))

    real_sham_dict = jload(REAL_SHAM_PATH) if REAL_SHAM_PATH.exists() else {}

    for model_name in (PARENT, CHILD):
        L_total = N_LAYERS_MAP[model_name]
        weights_verified = False
        sham_done_for_model = any(k.startswith(f'{model_name}_') and real_sham_dict[k].get('PASS') for k in real_sham_dict)
        for task in TASKS:
            ps = by_task_pairs[task]
            if not ps:
                continue
            rows = rows_by_task[task]
            tlayers = sorted({p['L'] for p in ps} | ({p['L'] + 16 for p in ps} if model_name == CHILD else set()))

            rs_existing = jload(RUNTIME_SEL_PATH) if RUNTIME_SEL_PATH.exists() else {}
            msel_existing = rs_existing.get(model_name, {}).get(task)
            all_done = False
            if msel_existing and all(p['pair_id'] in msel_existing for p in ps):
                u_check = build_units_for_task(model_name, task, ps, msel_existing)
                if all(u['file'].exists() for u in u_check):
                    all_done = True
                    for u in u_check:
                        pg.tick(unit_weight(u, len(rows), L_total), 0.0, f'{model_name} {task} (cached)', already_done=True)
                    log(f'Pominięto ukończone jednostki: {model_name} {task} ({len(u_check)} jedn.)')

            if all_done:
                continue

            if not weights_verified:
                verify_freeze(check_models=(model_name,))
                weights_verified = True

            if not sham_done_for_model:
                run_real_sham_check(model_name, task, rows, ps[0], tlayers, real_sham_dict)
                sham_done_for_model = True
            S, C = get_task_cache(model_name, task, rows, tlayers)
            matched_map = select_matched_controls(C, ps, model_name, all_target_n_by_l, all_rand_by_l)
            units = build_units_for_task(model_name, task, ps, matched_map)

            for u in units:
                w = unit_weight(u, len(rows), L_total)
                if u['file'].exists():
                    pg.tick(w, 0.0, f'{u["file"].name} (skip)', already_done=True)
                    continue
                guard()
                sec, kv_max = run_and_save_unit(S, C, rows, u)
                pg.tick(w, sec, f'{model_name} {task} L{u["l0"]:02d} {u["kind"]} x{len(u["variants"])} (kv={kv_max:.1e})')

            (CACHE_DIR / f'{model_name}_TEST_{task}.pt').unlink(missing_ok=True)
        release_streams()

    res = analyze()
    log('KONIEC run_all | rozkład scenariuszy:', res['summary']['scenario_counts'], f'czas={(time.time() - T0) / 60:.1f} min')
    return res


# ------------------------------------------------------------------ analiza końcowa i klasyfikacja
def classify_pair(d1, d2, d_joint, tau_single, tau_joint, other_d1=None, other_d2=None):
    """Klasyfikuje parę do jednego z 3 scenariuszy (+ flaga braku sygnału w dziecku)."""
    a1, a2, aJ = abs(float(d1)), abs(float(d2)), abs(float(d_joint))
    s12 = a1 + a2
    active1 = a1 > tau_single
    active2 = a2 > tau_single
    activeJ = aJ > tau_joint
    active_any = active1 or active2 or activeJ

    sgn_j = 1.0 if d_joint >= 0.0 else -1.0
    synergy_dir = sgn_j * (float(d_joint) - (float(d1) + float(d2))) if aJ > 1e-12 else 0.0
    dom = max(a1, a2)
    mn = min(a1, a2)
    dom_share = dom / max(s12, 1e-12)
    backup_ratio = aJ / max(s12, 1e-12)
    silenced_which = None

    cross_split = False
    if other_d1 is not None and other_d2 is not None:
        oa1, oa2 = abs(float(other_d1)), abs(float(other_d2))
        if ((a1 > tau_single and oa2 > tau_single and a1 > 2.0 * a2 and oa2 > 2.0 * oa1) or
                (a2 > tau_single and oa1 > tau_single and a2 > 2.0 * a1 and oa1 > 2.0 * oa2)):
            cross_split = True

    if synergy_dir > max(0.03, 0.25 * aJ) and dom < 0.70 * aJ:
        forced = 'Redundancja kompensacyjna'
    elif (mn <= tau_single or mn < 0.20 * dom) and (not activeJ or dom >= 0.70 * aJ) and not cross_split:
        forced = 'Wyciszenie jednego klonu'
        silenced_which = 'clone_1_silenced' if a2 >= a1 else 'clone_2_silenced'
    else:
        forced = 'Podział funkcji'

    scenario = forced if active_any else 'brak_sygnalu_w_dziecku'
    if scenario == 'Wyciszenie jednego klonu' and silenced_which is None:
        silenced_which = 'clone_1_silenced' if a2 >= a1 else 'clone_2_silenced'

    return dict(
        scenario=scenario,
        scenario_3way_forced=forced,
        active_in_child=bool(active_any),
        active_clone_1=bool(active1),
        active_clone_2=bool(active2),
        active_joint=bool(activeJ),
        silenced_which=silenced_which if scenario == 'Wyciszenie jednego klonu' else None,
        cross_class_split=bool(cross_split),
        metrics=dict(
            d_add=float(d1 + d2),
            interaction=float(d_joint - (d1 + d2)),
            synergy_directed=float(synergy_dir),
            synergy_ratio=float(backup_ratio) if s12 > 1e-12 else None,
            dominance_ratio=float(dom_share) if s12 > 1e-12 else None,
            min_over_max=float(mn / dom) if dom > 1e-12 else None,
        ),
    )


def _r_val(d, a):
    return None if abs(a) < R_MIN_A else float(1.0 - d / a)


def _load_records():
    recs = {}  # (model, pair_id, role) -> dict
    kv_max = 0.0
    for npz_path in sorted(UNITS_DIR.glob('*.npz')):
        model = npz_path.name.split('__')[0]
        z = np.load(npz_path, allow_pickle=False)
        kv_max = max(kv_max, float(z['kv_check_max']))
        labels = [str(x) for x in z['labels']]
        pids = [str(x) for x in z['pair_ids']]
        roles = [str(x) for x in z['roles']]
        cls_arr = np.array([str(x) for x in z['cls']])
        d_mat = z['d']
        a_mat = z['a']
        df_mat = z['direct_full']
        act2_b = z['act_l2_base']
        act2_j = z['act_l2_joint']
        a2_j = z['a_l2_joint']

        assert np.all(np.isfinite(d_mat)) and np.all(np.isfinite(a_mat)), f'niefinitywne dane w {npz_path.name}'
        classes = sorted(set(cls_arr))
        for vi, (lbl, pid, role) in enumerate(zip(labels, pids, roles)):
            by_cls = {}
            for c in classes:
                m = cls_arr == c
                dm = float(d_mat[vi, m].mean())
                am = float(a_mat[vi, m].mean())
                dfm = float(df_mat[vi, m].mean())
                entry = dict(
                    n_rows=int(m.sum()),
                    d=dm,
                    d_se=float(d_mat[vi, m].std(ddof=1) / np.sqrt(max(int(m.sum()), 1))),
                    a=am,
                    direct_full=dfm,
                    r=_r_val(dm, am),
                )
                if np.isfinite(act2_b[vi, m]).any():
                    entry['act_l2_base_mean'] = float(np.nanmean(act2_b[vi, m]))
                    entry['act_l2_joint_mean'] = float(np.nanmean(act2_j[vi, m]))
                    entry['a_l2_joint_mean'] = float(np.nanmean(a2_j[vi, m]))
                by_cls[c] = entry
            recs[(model, pid, role)] = dict(
                label=lbl,
                all_rows=dict(
                    n_rows=int(len(cls_arr)),
                    d=float(d_mat[vi].mean()),
                    a=float(a_mat[vi].mean()),
                ),
                by_class=by_cls,
            )
    return recs, kv_max


def analyze():
    fz = jload(FROZEN_PATH)
    pairs = fz['pairs']
    recs, kv_max = _load_records()

    req_parent = ('target', 'ctrl_matched', 'ctrl_random')
    req_child = ('clone_1', 'clone_2', 'joint', 'ctrl1_matched', 'ctrl1_random', 'ctrl2_matched', 'ctrl2_random', 'ctrl_joint')
    for p in pairs:
        pid = p['pair_id']
        for role in req_parent:
            assert (PARENT, pid, role) in recs, f'brak {PARENT} {pid} {role}'
        for role in req_child:
            assert (CHILD, pid, role) in recs, f'brak {CHILD} {pid} {role}'

    ctrl_p_abs = []
    ctrl_c_single_abs = []
    ctrl_c_joint_abs = []
    for p in pairs:
        pid, tc = p['pair_id'], p['target_cls']
        for role in ('ctrl_matched', 'ctrl_random'):
            ctrl_p_abs.append(abs(recs[(PARENT, pid, role)]['by_class'][tc]['d']))
        for role in ('ctrl1_matched', 'ctrl1_random', 'ctrl2_matched', 'ctrl2_random'):
            ctrl_c_single_abs.append(abs(recs[(CHILD, pid, role)]['by_class'][tc]['d']))
        ctrl_c_joint_abs.append(abs(recs[(CHILD, pid, 'ctrl_joint')]['by_class'][tc]['d']))

    tau_single = max(0.02, float(np.percentile(ctrl_c_single_abs, 95)))
    tau_joint = max(0.02, float(np.percentile(ctrl_c_joint_abs, 95)))

    rs = jload(RUNTIME_SEL_PATH) if RUNTIME_SEL_PATH.exists() else {}
    pair_results = []
    for p in pairs:
        pid, tc = p['pair_id'], p['target_cls']
        other_cls = [c for c in recs[(PARENT, pid, 'target')]['by_class'] if c != tc]
        oc = other_cls[0] if other_cls else None

        rp_t = recs[(PARENT, pid, 'target')]['by_class'][tc]
        rc1 = recs[(CHILD, pid, 'clone_1')]['by_class'][tc]
        rc2 = recs[(CHILD, pid, 'clone_2')]['by_class'][tc]
        rcj = recs[(CHILD, pid, 'joint')]['by_class'][tc]

        od1 = recs[(CHILD, pid, 'clone_1')]['by_class'][oc]['d'] if oc else None
        od2 = recs[(CHILD, pid, 'clone_2')]['by_class'][oc]['d'] if oc else None
        cl = classify_pair(rc1['d'], rc2['d'], rcj['d'], tau_single, tau_joint, od1, od2)

        ctrls_p = {r: recs[(PARENT, pid, r)]['by_class'][tc] for r in ('ctrl_matched', 'ctrl_random')}
        ctrls_c = {r: recs[(CHILD, pid, r)]['by_class'][tc] for r in ('ctrl1_matched', 'ctrl1_random', 'ctrl2_matched', 'ctrl2_random', 'ctrl_joint')}

        pair_results.append(dict(
            pair_id=pid,
            task=p['task'],
            target_cls=tc,
            other_cls=oc,
            L=p['L'],
            clone_1_L=p['clone_1_L'],
            clone_2_L=p['clone_2_L'],
            n=p['n'],
            a_sel_mistral7b=p['a_sel_target_cls'],
            parent_test=rp_t,
            child_clone_1=rc1,
            child_clone_2=rc2,
            child_joint=rcj,
            controls_parent=ctrls_p,
            controls_child=ctrls_c,
            other_class_d=None if oc is None else dict(
                parent=recs[(PARENT, pid, 'target')]['by_class'][oc]['d'],
                clone_1=od1,
                clone_2=od2,
                joint=recs[(CHILD, pid, 'joint')]['by_class'][oc]['d'],
            ),
            runtime_matched_info=dict(
                parent=rs.get(PARENT, {}).get(p['task'], {}).get(pid),
                child=rs.get(CHILD, {}).get(p['task'], {}).get(pid),
            ),
            retention_joint_vs_parent=float(rcj['d'] / rp_t['d']) if abs(rp_t['d']) >= 0.02 else None,
            **cl,
        ))

    sc_counts = {}
    sc_forced_counts = {}
    silenced_dir_counts = {}
    by_task = {t: {} for t in TASKS}
    for pr in pair_results:
        sc = pr['scenario']
        scf = pr['scenario_3way_forced']
        sc_counts[sc] = sc_counts.get(sc, 0) + 1
        sc_forced_counts[scf] = sc_forced_counts.get(scf, 0) + 1
        by_task[pr['task']][sc] = by_task[pr['task']].get(sc, 0) + 1
        if pr['silenced_which']:
            sw = pr['silenced_which']
            silenced_dir_counts[sw] = silenced_dir_counts.get(sw, 0) + 1

    out = dict(
        label='TEST',
        experiment='Pilotaż przyczynowy w zduplikowanym bloku środkowym Mistral-7B-v0.1 -> SOLAR-10.7B-v1.0 (L in 8..23)',
        frozen_z1_sha256=fz['manifest_sha256'],
        pairs_sha256=fz['pairs_sha256'],
        preflight_checks=jload(PREFLIGHT_PATH) if PREFLIGHT_PATH.exists() else None,
        real_sham_checks=jload(REAL_SHAM_PATH) if REAL_SHAM_PATH.exists() else None,
        kv_check_max_abs_diff=kv_max,
        thresholds=dict(
            tau_single=tau_single,
            tau_joint=tau_joint,
            note='tau = max(0.02, p95(|d_ctrl|) w SOLAR-10.7B-v1.0)',
            control_summary=dict(
                parent_single=dict(n=len(ctrl_p_abs), median=float(np.median(ctrl_p_abs)), p95=float(np.percentile(ctrl_p_abs, 95)), max=float(max(ctrl_p_abs))),
                child_single=dict(n=len(ctrl_c_single_abs), median=float(np.median(ctrl_c_single_abs)), p95=float(np.percentile(ctrl_c_single_abs, 95)), max=float(max(ctrl_c_single_abs))),
                child_joint=dict(n=len(ctrl_c_joint_abs), median=float(np.median(ctrl_c_joint_abs)), p95=float(np.percentile(ctrl_c_joint_abs, 95)), max=float(max(ctrl_c_joint_abs))),
            ),
        ),
        summary=dict(
            n_pairs=len(pair_results),
            active_in_child=sum(1 for pr in pair_results if pr['active_in_child']),
            scenario_counts=sc_counts,
            scenario_3way_forced_counts=sc_forced_counts,
            silenced_direction_counts=silenced_dir_counts,
            by_task=by_task,
        ),
        pairs=pair_results,
        completed_at=time.strftime('%F %T'),
    )
    jdump(RESULT_PATH, out)
    log('Zapisano WYNIK_MIDBLOCK_SOLAR.json')
    return out


# ------------------------------------------------------------------ selftest
def selftest():
    lowprio()
    log('=== SELFTEST midblock_solar_pilot ===')
    # 1) Mini-model FP32 sham + two-layer joint parity (< 1e-5) + adapter Mistral
    pf = run_preflight_mini_model()
    assert pf['PASS'], pf

    # 2) Klasyfikacja wszystkich 3 scenariuszy + brak sygnału + podział międzyklasowy
    tau_s, tau_j = 0.025, 0.030
    c_red = classify_pair(-0.04, -0.05, -0.45, tau_s, tau_j)
    assert c_red['scenario'] == 'Redundancja kompensacyjna', c_red

    c_sil1 = classify_pair(-0.01, -0.48, -0.49, tau_s, tau_j)
    assert c_sil1['scenario'] == 'Wyciszenie jednego klonu' and c_sil1['silenced_which'] == 'clone_1_silenced', c_sil1

    c_sil2 = classify_pair(-0.42, 0.01, -0.41, tau_s, tau_j)
    assert c_sil2['scenario'] == 'Wyciszenie jednego klonu' and c_sil2['silenced_which'] == 'clone_2_silenced', c_sil2

    c_div = classify_pair(-0.24, -0.22, -0.45, tau_s, tau_j)
    assert c_div['scenario'] == 'Podział funkcji', c_div

    c_cross = classify_pair(-0.25, -0.01, -0.26, tau_s, tau_j, other_d1=0.01, other_d2=0.22)
    assert c_cross['scenario'] == 'Podział funkcji' and c_cross['cross_class_split'], c_cross

    c_none = classify_pair(-0.01, 0.005, -0.015, tau_s, tau_j)
    assert c_none['scenario'] == 'brak_sygnalu_w_dziecku' and not c_none['active_in_child'], c_none

    # 3) Weryfikacja selekcji 15 par bez podglądania SOLAR-10.7B-v1.0
    pairs, cnt, _, _ = select_15_pairs_from_mistral_dla()
    assert len(pairs) == 15
    assert len({(p['L'], p['n']) for p in pairs}) == 15
    assert all(8 <= p['L'] <= 23 and p['clone_2_L'] == p['L'] + 16 for p in pairs)
    assert all(cnt[t] <= 5 for t in TASKS)

    # 4) Jeśli zamrożenie Z1 już istnieje, zweryfikuj spójność par i kodów (lekko, bez hashów shardów)
    if FROZEN_PATH.exists():
        fz = verify_freeze(check_models=())
        assert fz['pairs_sha256'] == sha_obj(pairs), 'zamrożone pary != bieżąca selekcja'

    log('SELFTEST OK:', dict(
        pairs=len(pairs),
        counts=cnt,
        parity_joint_diff=pf['metrics']['joint_max_abs_d_diff'],
        mistral_diff=pf['metrics']['mistral_single_max_abs_d_diff'],
    ))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default='run', choices=['run'])
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--update-code-sha', action='store_true')
    ap.add_argument('--verify-freeze', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--log', type=str, default=None)
    args = ap.parse_args()

    log_target = args.log or (str(HERE / 'midblock_solar.log') if sys.stdout is None else None)
    if log_target:
        lp = Path(log_target)
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lp, 'a', buffering=1, encoding='utf-8', errors='replace')
        sys.stdout = fh
        sys.stderr = fh

    if args.freeze:
        freeze_z1(update_code_only=False)
        return 0
    if args.update_code_sha:
        freeze_z1(update_code_only=True)
        return 0
    if args.verify_freeze:
        verify_freeze(check_models=())
        return 0
    if args.selftest:
        return 0 if selftest() else 1
    if args.analyze_only:
        res = analyze()
        print(json.dumps(res['summary'], indent=1, ensure_ascii=False))
        return 0

    try:
        run_all()
        return 0
    except StopRun as exc:
        log('ZATRZYMANO czysto (wznawialne):', exc)
        return 4


if __name__ == '__main__':
    sys.exit(main())
