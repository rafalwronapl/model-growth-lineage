"""E3 (PREREG_E3_Yi.md): Yi-6B (rodzic) -> Yi-9B (dziecko, DUS), mapa analysis/families_20261118/dus_map_Yi.json (pole best_parent = zmierzone; NIE hyp — MAPA_YI_DIAGNOZA.md).
Kod = modyfikacja run.py E0 (freeze/lineage_E0_code/20261121); zmiany wobec E0 (PREREG_E3 §11):
  * Stream Llama: atlas.decomp_pron_llama.StreamL (decomp_pron bez zmian; a/d/r: decomp_pron + heavy_F_comp.rr — import);
  * mapa z dwiema kopiami: COPIES[l] = warstwy dziecka z best_parent == l (L8-23: l i l+16; L24-31: l+16); cele tylko w L16-31;
  * zadania: e3_tasks (v3 + warianty utrudnione), kolejność listy; bramka E7 „po jednym na typ” wg listy, max 6;
  * cele P2: do 8 na komórkę wg |a|, łącznie <= 40 (nadmiar: round-robin po zadaniach wg listy, w zadaniu wg max |a|);
  * partner C-M P3: przydział wg malejącego NAJWIĘKSZEGO |a| celu (komórki jednego celu liczą się raz), <= 2 cele na partnera;
  * trzy zamrożenia: Z1 = freeze_e3.py (przed jakimkolwiek forwardem na wierszach zadań), Z2 = po rodzicu (pred_E3.json),
    Z3 = po C1 (selection_child.json); każde = plik sha + (poza DRY) commit tylko tych plików + tag freeze/lineage_E3_Yi/<n>;
  * C1 (bez ablacji, DLA dziecka na SEL) i C2 (ablacje: partnerzy dziecka PRED, kopie TEST, kontrole dziecka) rozdzielone Z3;
  * pilot zasobów na wejściach technicznych (losowe ciągi tokenów, długości jak w zadaniach) PRZED Z1: szczyt RSS, ETA całości;
  * kontrola HF fp32 pełnego modelu niewykonalna (Yi-6B fp32 ~24 GB): zastąpiona mini-modelem Llama (mini_model_check_e3.py) +
    PASS adaptera v2 (StreamerL vs niezależna referencja HF) + parytet E3-Stream vs StreamerL na Yi-6B (stage checks);
  * cache przebiegu bazowego usuwany po każdym zadaniu (dysk), odtwarzany deterministycznie przy wznowieniu.
Etapy: python run_e3.py <etap>: tasks | pilot | gate | parent | z2 | checks | c1 | z3 | c2 | valid2 | all
  (all = gate..c2 + analyze_e3; 'tasks' i 'pilot' nie czytają wierszy zadań do forwardu i są dozwolone przed Z1).
Zapis: jednostka = (model, zbiór, zadanie, warstwa, porcja <= 32 wariantów) -> E3/units/*.npz atomowo; wznowienie pomija gotowe;
  log E3/log.txt i/N, %, ETA; E3/eta.json (sonda etajson pilot_gate). STOP w E3/ -> rc=4 po bieżącej jednostce.
DRY: E3_DRY=1 (katalog E3_dry) — mniej wierszy/celów; E3_TEST_CFG=<json> (tylko z E3_DRY=1): mini-modele do testu wznowienia."""
import os, sys, json, time, hashlib, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE)); os.chdir(ROOT)
import numpy as np
if (HERE / 'NOMMAP_E3_ON').exists(): os.environ['ATLAS_WEIGHTS_NOMMAP'] = '1'   # znacznik: działający czekacz (start sprzed 25.11) nie ma flagi env
from atlas import nommap_e3 as _NM; NOMMAP = _NM.install()   # 25.11 ANEKS_NOMMAP_E3: tylko przy ATLAS_WEIGHTS_NOMMAP=1

DRY = os.environ.get('E3_DRY') == '1'
TCFG = json.loads(Path(os.environ['E3_TEST_CFG']).read_text(encoding='utf-8')) if os.environ.get('E3_TEST_CFG') else None
assert TCFG is None or DRY, 'E3_TEST_CFG tylko z E3_DRY=1'
PARENT, CHILD = 'Yi-6B', 'Yi-9B'
MODEL_DIR = {PARENT: ROOT / 'models' / PARENT, CHILD: ROOT / 'models' / CHILD}
if TCFG: MODEL_DIR = {PARENT: Path(TCFG['parent_dir']), CHILD: Path(TCFG['child_dir'])}
MAP_FILE = ROOT / 'analysis/families_20261118/dus_map_Yi.json'
OUT = Path(os.environ.get('E3_OUT') or (HERE / ('E3_dry' if DRY else 'E3'))); OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'units').mkdir(exist_ok=True); (OUT / 'cache').mkdir(exist_ok=True)
THREADS = min(4, max(2, int(os.environ.get('ATLAS_THREADS', '3'))))
RAM_PAUSE = float(os.environ.get('RAM_PAUSE_GB', '1.0')); DISK_PAUSE = float(os.environ.get('DISK_PAUSE_GB', '4.0'))
CAP = 8 if DRY else 48                     # wierszy na (zadanie, klasa, zbiór) — parametr wykonawczy (>= 24 wymagane w puli)
MAX_TASKS = 2 if DRY else 6
N_TARGETS = 4 if DRY else 40; PER_CELL = 8
TARGET_LAYERS = list(range(16, 32))
N_CAL = 2 if DRY else 20; N_VAL = 3 if DRY else 60; N_CCAL = 2 if DRY else 20; N_CVAL = 3 if DRY else 60
if TCFG:
    TARGET_LAYERS = TCFG['target_layers']; N_TARGETS = TCFG.get('n_targets', N_TARGETS); CAP = TCFG.get('cap', CAP); MAX_TASKS = TCFG.get('max_tasks', MAX_TASKS)
VCHUNK = 32; CHUNK_ROWS = int(os.environ.get('STREAM_CHUNK_ROWS', '1536')); TOL = 2e-3
SEED_CAL, SEED_VAL1, SEED_VAL2, SEED_CCAL, SEED_CVAL1, SEED_CVAL2, SEED_PILOT = 20261122, 20261123, 20261124, 20261125, 20261126, 20261127, 20261128
WIN, WIN2 = (0.55, 0.90), (0.50, 0.95)
LIMIT_H = 21.0; PEAK_GIB = 12.0            # PREREG §8: jeden limit 21 h liczenia; szczyt <= 12 GiB
STOP_AFTER = int(os.environ.get('E3_STOP_AFTER_UNITS', '0')); _UNITS_THIS_RUN = [0]
T0 = time.time()
ZTAG = {1: 'freeze/lineage_E3/20261122', 2: 'freeze/lineage_E3_Yi/Z2', 3: 'freeze/lineage_E3_Yi/Z3'}


class Stop(Exception): pass


def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(map(str, a))
    print(s, flush=True)
    with open(OUT / 'log.txt', 'a', encoding='utf-8') as f: f.write(s + '\n')


def jdump(p, o):
    p = Path(p); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(o, indent=1, ensure_ascii=False, sort_keys=True, default=float), encoding='utf-8'); os.replace(tmp, p)


def jload(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha_obj(o): return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lowprio():
    import torch; torch.set_num_threads(THREADS); os.environ['ATLAS_THREADS'] = str(THREADS)
    try:
        import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e: log('nice failed', e)


def free_gb():
    import psutil; return psutil.virtual_memory().available / 2**30


def disk_gb():
    import shutil; return shutil.disk_usage(OUT).free / 2**30


def peak_gib():
    import psutil
    m = psutil.Process().memory_info(); return getattr(m, 'peak_wset', m.rss) / 2**30


def guard():
    if (OUT / 'STOP').exists(): raise Stop('plik STOP')
    if STOP_AFTER and _UNITS_THIS_RUN[0] >= STOP_AFTER: raise Stop(f'E3_STOP_AFTER_UNITS={STOP_AFTER}')
    while free_gb() < RAM_PAUSE or disk_gb() < DISK_PAUSE:
        log(f'RAM {free_gb():.1f} GiB / dysk {disk_gb():.1f} GiB poniżej progu — pauza'); time.sleep(60)
        if (OUT / 'STOP').exists(): raise Stop('plik STOP')


# ------------------------------------------------------------------ mapa
def load_map():
    if TCFG: m = {int(k): v for k, v in TCFG['copies'].items()}; return m, None
    D = jload(MAP_FILE)  # pole 'hyp' = hipoteza a priori skryptu (blok od 28, obalona dla L24-27); mapa = zmierzone best_parent (MAPA_YI_DIAGNOZA.md)
    assert all(x['gate_cos'] - x['gate_cos2'] >= 0.5 for x in D['layers']), 'mapa: słaby margines best_parent'
    par = {x['child']: x['best_parent'] for x in D['layers']}
    copies = {}
    for c in sorted(par): copies.setdefault(par[c], []).append(c)
    want = {l: ([l] if l < 24 else []) + ([l + 16] if 8 <= l <= 31 else []) for l in range(32)}
    assert {l: copies.get(l, []) for l in range(32)} == want, ('mapa != PREREG §2', copies)
    return copies, dict(file=str(MAP_FILE.relative_to(ROOT)), sha=sha_file(MAP_FILE), R=D.get('R'), agree=D.get('agree'), n=D.get('n'))
COPIES, MAPINFO = load_map()


# ------------------------------------------------------------------ postęp / ETA (wiersz×wariant×warstwa)
class Progress:
    def __init__(s): s.total = 0.0; s.done = 0.0; s.sec = 0.0; s.n = 0; s.N = 0
    def plan(s, w, n=1): s.total += w; s.N += n
    def tick(s, w, sec, label):
        s.done += w; s.sec += sec; s.n += 1; _UNITS_THIS_RUN[0] += 1
        spu = s.sec / max(s.done, 1e-9); rem = max(s.total - s.done, 0) * spu
        pct = 100 * s.done / max(s.total, 1e-9)
        log(f'{s.n}/{s.N} ({pct:.1f}%) ETA {rem / 60:.1f} min | {label} {sec:.1f}s | peak {peak_gib():.2f} GiB')
        jdump(OUT / 'eta.json', dict(elapsed_s=time.time() - T0, eta_s=rem, units_done=s.n, units_total=s.N, pct=pct, sec_per_rowlayer=spu,
                                     peak_gib=peak_gib(), time=time.strftime('%F %T')))
PG = Progress()


# ------------------------------------------------------------------ wiersze
def shim(model):
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    return Shim(AutoTokenizer.from_pretrained(MODEL_DIR[model]))


_ROWS = {}
def rows_for(model):
    if model not in _ROWS:
        import e3_tasks as ET
        rr, info = ET.build_rows(shim(model), cap=CAP); _ROWS[model] = (rr, info)
    return _ROWS[model]


def task_rows(model, task, st):
    return [r for r in rows_for(model)[0] if r['task'] == task and r['set'] == st]


def tok_files(m): return {f: sha_file(MODEL_DIR[m] / f) for f in ('tokenizer.json', 'tokenizer.model', 'tokenizer_config.json') if (MODEL_DIR[m] / f).exists()}


def stage_tasks():
    import e3_tasks as ET
    rr, info = rows_for(PARENT); rc, ic = rows_for(CHILD)
    same = [(r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in rr] == [(r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in rc]
    if not same: raise SystemExit('STOP: identyfikatory tokenów rodzic != dziecko')
    sh = shim(PARENT); bos = dict(add_bos_token=getattr(sh.tok, 'add_bos_token', None), bos_in_ids=any(r['ids'][0] == sh.tok.bos_token_id for r in rr))
    assert not bos['bos_in_ids'], 'BOS w wejściu (PREREG §2: bez BOS)'
    cand = [t for t in ET.task_order(info) if info[t]['candidate']]
    from transformers import AutoConfig
    rope = {m: getattr(AutoConfig.from_pretrained(MODEL_DIR[m]), 'rope_theta', None) for m in (PARENT, CHILD)}
    jdump(OUT / 'tasks_E3_Yi.json', dict(candidates=cand, order_rule='HARD (sva_long, pronoun_distract, truefalse_neg, num_close), potem v3 alfabetycznie',
                                         info=info, cap_per_class_set=CAP, rows_sha=sha_obj([(r['task'], r['set'], r['block'], r['text'], r['ids']) for r in rr]),
                                         split='sha256(blok) mod 3 -> SEL/PRED/TEST (lineage_v5_common.block_set)',
                                         tokenizer_files={m: tok_files(m) for m in (PARENT, CHILD)}, ids_equal=same, bos=bos, rope_theta=rope, map=MAPINFO,
                                         copies={str(k): v for k, v in COPIES.items()}))
    log('tasks: kandydaci', len(cand), cand, 'rope', rope)


# ------------------------------------------------------------------ przebieg bazowy (cache) i jednostki ablacji
_S = {}
def stream(model):
    if model not in _S:
        from atlas import decomp_pron as DP, decomp_pron_llama as DL
        DP.log = lambda *a: None
        _S.clear(); _WD.clear(); import gc; gc.collect(); _S[model] = DL.make_stream(MODEL_DIR[model])
    return _S[model]


def cache_path(model, st, task): return OUT / 'cache' / f'{model}_{st}_{task}.pt'


def get_cache(model, st, task, rows=None):
    import torch
    from atlas import decomp_pron as DP
    S = stream(model); rows = task_rows(model, task, st) if rows is None else rows
    spec = dict(n_ctrl=0, _key=sha_obj([(r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in rows]), _model=model)
    cf = cache_path(model, st, task)
    if cf.exists():
        try:
            C = torch.load(cf, weights_only=False)
            if C['key'] == spec['_key'] and C.get('model') == model: return S, C, rows
        except Exception as e: log('cache nieczytelny', cf.name, e)
    guard(); t = time.time()
    C = DP.base_pass(S, rows, list(range(S.L)), {l: [] for l in range(S.L)}, spec, cf)
    log('base', model, st, task, len(rows), 'wierszy', f'{time.time() - t:.1f}s', f'peak {peak_gib():.2f} GiB')
    return S, C, rows


def drop_cache(model, st, task): cache_path(model, st, task).unlink(missing_ok=True)


_WD = {}
def wd(model, l):
    k = (model, l)
    if k not in _WD:
        if len(_WD) > 4: _WD.clear()
        _WD[k] = stream(model).W.get(f'model.layers.{l}.mlp.down_proj.weight')
    return _WD[k]


def a_all(S, C, model, layers=None):
    """a (ablacja, człon bezpośredni, zamrożony mianownik) dla wszystkich neuronów wskazanych warstw: {l: (P, ff)}."""
    rs = __import__('torch').rsqrt(C['var_fin'] + S.eps); gdu = S.g[None] * C['du']; out = {}
    for l in (range(S.L) if layers is None else layers):
        out[l] = (-C['act'][l] * (gdu @ wd(model, l)) * rs[:, None]).numpy()
    return out


def _h(ns): return hashlib.sha256(','.join(map(str, ns)).encode()).hexdigest()[:8]
def unit_name(model, st, task, l0, k, ns, tag=''): return OUT / 'units' / f"{tag + '__' if tag else ''}{model}__{st}__{task}__L{l0:02d}__{k:03d}_{_h(ns)}.npz"


def plan_variants(neurons):
    by = {}
    for l, n in sorted(set(neurons)): by.setdefault(l, []).append(n)
    return {l: [ns[i:i + VCHUNK] for i in range(0, len(ns), VCHUNK)] for l, ns in by.items()}


def nlayers(model):
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(MODEL_DIR[model]).num_hidden_layers


def plan_weight(model, st, task, neurons):
    P = len(task_rows(model, task, st)); L = nlayers(model); w = 0; n = 0
    for l, chunks in plan_variants(neurons).items():
        for k, ch in enumerate(chunks):
            if not unit_name(model, st, task, l, k, ch).exists(): w += P * len(ch) * max(L - l, 1); n += 1
    return w, n


def measure(model, st, task, neurons, factor=1.0, tag='', rows=None):
    """Ablacja (zerowanie, factor=1) wariantów pojedynczych neuronów; {(l,n): dict(a=[P], d=[P])}."""
    from atlas import decomp_pron as DP
    plan = plan_variants(neurons); res = {}; S = C = None
    for l0, chunks in plan.items():
        for k, ns in enumerate(chunks):
            f = unit_name(model, st, task, l0, k, ns, tag)
            if not f.exists():
                guard()
                if C is None: S, C, rows = get_cache(model, st, task, rows)
                t = time.time(); W = wd(model, l0)
                C['wcols'][l0] = {int(n): W[:, n].clone() for n in ns}
                var = [(f'N{n}', [(int(n), factor)], False) for n in ns]
                M, chk = DP.run_group(S, C, rows, l0, var, CHUNK_ROWS, TOL)
                d = (M - C['margin_base'][None]).numpy()
                a = np.stack([DP.direct_terms(S, C, dict(layer=l0, edit=[(int(n), factor)]))[0].numpy() for n in ns])
                tmp = f.with_name(f.stem + '.tmp.npz'); np.savez(tmp, n=np.array(ns), a=a, d=d, check_max=np.array(max([c['max_abs_diff'] for c in chk], default=0.0)))
                os.replace(tmp, f); PG.tick(len(rows) * len(ns) * max(S.L - l0, 1), time.time() - t, f'{model} {st} {task} L{l0} x{len(ns)}')
            z = np.load(f)
            assert list(z['n']) == list(ns), ('jednostka: inna lista neuronów', f.name)
            for j, n in enumerate(ns): res[(l0, int(n))] = dict(a=z['a'][j], d=z['d'][j])
    return res


def row_meta(model, st, task):
    rr = task_rows(model, task, st); return [r['cls'] for r in rr], [r['block'] for r in rr]


def cls_mean(x, cls, c): x = np.asarray(x); m = np.array(cls) == c; return float(x[m].mean())


# ------------------------------------------------------------------ pilot zasobów (wejścia techniczne, przed Z1)
def tech_rows(model, n_rows, seed):
    """Losowe ciągi tokenów o rozkładzie długości jak wiersze zadań (z tokenizera, bez forwardu); żadnych wierszy zadań."""
    rr = rows_for(model)[0]; lens = sorted({len(r['ids']) for r in rr}); rng = np.random.default_rng(seed)
    V = shim(model).tok.vocab_size; L = [int(lens[int(rng.integers(len(lens)))]) for _ in range(n_rows)]
    return [dict(ids=[int(x) for x in rng.integers(1000, V - 1000, l)], pos_id=int(rng.integers(1000, V)), neg_id=int(rng.integers(1000, V)), cls='x', block=f'tech{i}', text=f'tech{i}')
            for i, l in enumerate(L)], lens


def stage_pilot():
    """Najcięższy wariant E3: jednostka 32 wariantów w najniższej warstwie celów (rodzic L16, dziecko L16 -> do L47), wiersze jak w
    zadaniu (2 klasy × CAP). Pomiar: czas bazy, s / (wiersz×wariant×warstwa), szczyt RSS procesu. ETA całości = model kosztu planu
    nominalnego (górne granice liczebności z PREREG/kodu). PASS: szczyt <= 12 GiB i ETA <= 21 h."""
    res = {}; P = 2 * CAP
    for model in (PARENT, CHILD):
        rows, lens = tech_rows(model, P, SEED_PILOT); t = time.time()
        S, C, _ = get_cache(model, 'TECH', 'tech', rows); base_s = time.time() - t; L = S.L
        l0 = min(TARGET_LAYERS); ns = list(range(VCHUNK)); t = time.time()
        measure(model, 'TECH', 'tech', [(l0, n) for n in ns], rows=rows, tag='PILOT')
        unit_s = time.time() - t; spu = unit_s / (P * VCHUNK * (L - l0))
        res[model] = dict(L=L, rows=P, lens=lens, base_s=base_s, unit_s=unit_s, sec_per_rowvarlayer=spu, peak_gib_after=peak_gib(), free_gib=free_gb())
        drop_cache(model, 'TECH', 'tech'); log('pilot', model, res[model])
    nc = len(jload(OUT / 'tasks_E3_Yi.json')['candidates']); T = MAX_TASKS
    Lp, Lc = res[PARENT]['L'], res[CHILD]['L']; sp, sc = res[PARENT]['sec_per_rowvarlayer'], res[CHILD]['sec_per_rowvarlayer']
    # plan nominalny (górne granice): komórki = 1,5 × cele, partner na komórkę; kopie = 1,5 × komórki; 3 partnerów dziecka na kopię;
    # kontrole: kalibracyjne N_CAL × 16 warstw × zadania (SEL), walidacyjne N_VAL × zadania × (SEL+TEST); dziecko: 24 warstwy kopii.
    # wariant kosztuje P × (L − l); l = środek zakresu warstw celów (rodzic 16-31, kopie 16-47).
    cells = 1.5 * N_TARGETS; copies = 1.5 * cells
    w_par = (2 * cells + N_CAL * 16 * T + 2 * N_VAL * T) * P * (Lp - 23.5)
    w_chi = (4 * copies + N_CCAL * 24 * T + 2 * N_CVAL * T) * P * (Lc - 31.5)
    w_chk = 10 * P * (Lp - 13)                                   # atrapa + własny pomiar 5 neuronów (parytet: 1 pełny forward)
    base = (nc + 3 * T + 1) * (res[PARENT]['base_s'] + res[CHILD]['base_s'])   # bramka + PRED/SEL/TEST na zadanie (+ checks)
    eta_h = (base + w_par * sp + w_chi * sc + w_chk * sp) / 3600
    peak = max(r['peak_gib_after'] for r in res.values())
    out = dict(models=res, plan=dict(candidates=nc, tasks=T, targets=N_TARGETS, cells_ub=cells, copies_ub=copies, weight_parent=w_par, weight_child=w_chi),
               eta_h=eta_h, peak_gib=peak, limit_h=LIMIT_H, limit_peak_gib=PEAK_GIB, PASS=bool(peak <= PEAK_GIB and eta_h <= LIMIT_H),
               threads=THREADS, note='wejścia techniczne (losowe tokeny), bez wierszy zadań; PREREG §8', time=time.strftime('%F %T'))
    jdump(OUT / 'pilot_E3.json', out); log('PILOT E3', dict(eta_h=round(eta_h, 2), peak=round(peak, 2), PASS=out['PASS']))
    for f in (OUT / 'units').glob('PILOT__*'): f.unlink()
    if not out['PASS']: raise SystemExit(5)


# ------------------------------------------------------------------ gate (E7)
def stage_gate():
    T = jload(OUT / 'tasks_E3_Yi.json'); cand = T['candidates']; G = jload(OUT / 'gate_partial.json') if (OUT / 'gate_partial.json').exists() else {}
    for model in (PARENT, CHILD):
        for t in cand:
            k = f'{model}|{t}'
            if k in G: continue
            guard(); tt = time.time(); S, C, rows = get_cache(model, 'SEL', t)
            A = a_all(S, C, model); cls = [r['cls'] for r in rows]
            np.savez_compressed(OUT / f'dla_{model}_{t}.tmp.npz', **{f'a_{c}': np.stack([A[l][np.array(cls) == c].mean(0) for l in range(S.L)]).astype(np.float32) for c in sorted(set(cls))})
            os.replace(OUT / f'dla_{model}_{t}.tmp.npz', OUT / f'dla_{model}_{t}.npz')
            G[k] = dict(acc=float(np.mean(C['margin_base'].numpy() > 0)), n=len(rows)); jdump(OUT / 'gate_partial.json', G)
            drop_cache(model, 'SEL', t); _UNITS_THIS_RUN[0] += 1; log('gate', k, G[k], f'{time.time() - tt:.1f}s')
    acc = {t: (G[f'{PARENT}|{t}']['acc'], G[f'{CHILD}|{t}']['acc']) for t in cand}
    cat = {t: T['info'][t]['cat'] for t in cand}
    sel, rule, sat = gate_select(cand, acc, cat)
    jdump(OUT / 'gate_E3.json', dict(accuracy_SEL=acc, cat=cat, selected=sel, rule=rule, saturated=sat, n_selected=len(sel), table=[dict(task=t, cat=cat[t], acc_parent=acc[t][0], acc_child=acc[t][1]) for t in cand]))
    log('gate: wybrane', sel, rule)


def gate_select(cand, acc, cat, max_tasks=None):
    """§3: okno 0,55-0,90 w obu; < 3 -> 0,50-0,95; < 3 -> do 4 najbliższych oknu (odległość = większa z dwóch modeli od końca
    okna 0,55-0,90; remis -> kolejność listy), „nasycone”. Max 6, po jednym na typ, wg listy (licznik po regule typu)."""
    mx = MAX_TASKS if max_tasks is None else max_tasks
    def per_type(ts, k):
        out, seen = [], set()
        for t in ts:
            if cat[t] in seen: continue
            out.append(t); seen.add(cat[t])
            if len(out) >= k: break
        return out
    inw = lambda t, w: all(w[0] <= a <= w[1] for a in acc[t])
    sel = per_type([t for t in cand if inw(t, WIN)], mx); rule = 'okno 0,55-0,90'; sat = []
    if len(sel) < 3: sel = per_type([t for t in cand if inw(t, WIN2)], mx); rule = 'okno rozszerzone 0,50-0,95'
    if len(sel) < 3:
        dist = lambda t: max(max(WIN[0] - a, a - WIN[1], 0) for a in acc[t])
        rest = sorted((t for t in cand if t not in sel and cat[t] not in {cat[s] for s in sel}), key=lambda t: (dist(t), cand.index(t)))
        extra = per_type(rest, max(0, 4 - len(sel))); sat = extra
        sel = [t for t in cand if t in set(sel) | set(extra)]; rule = 'awaryjna: najbliższe oknu do 4 (nasycone)'
    return sel, rule, sat


def dla(model, t):
    z = np.load(OUT / f'dla_{model}_{t}.npz'); return {k[2:]: z[k].astype(np.float64) for k in z.files}


def ucols(model, l):
    from atlas import lineage_v5_common as LC
    return LC.unit_cols(wd(model, l).numpy())


# ------------------------------------------------------------------ rodzic
def random_neurons(rng, layers, k, excl, ff):
    out = []; seen = set(excl)
    while len(out) < k:
        l = int(layers[int(rng.integers(len(layers)))]); n = int(rng.integers(ff))
        if (l, n) in seen: continue
        seen.add((l, n)); out.append((l, n))
    return out


def select_targets_e3(A, tasks, max_total=None, per_cell=PER_CELL, thr=None, layers=None):
    """P2: w komórce (zadanie, klasa) neurony z |a| >= 0,3 w warstwach celów, do 8 na komórkę wg |a|; łącznie <= 40:
    nadmiar -> round-robin po zadaniach (kolejność listy), w zadaniu wg max |a| neuronu w tym zadaniu; remis -> (l, n)."""
    from atlas import lineage_v5_common as LC
    thr = LC.A_MIN if thr is None else thr; max_total = N_TARGETS if max_total is None else max_total; layers = TARGET_LAYERS if layers is None else layers
    cells = {}
    for (t, c), M in A.items():
        cand = [(abs(M[l, n]), l, n) for l in layers for n in np.nonzero(np.abs(M[l]) >= thr)[0]]
        cand.sort(key=lambda x: (-x[0], x[1], x[2]))
        cells[(t, c)] = [(int(l), int(n), float(M[l, n])) for _, l, n in cand[:per_cell]]
    best = {}
    for (t, c), lst in cells.items():
        for l, n, a in lst: best.setdefault((l, n), []).append((t, c, a))
    pertask = {t: sorted({k for k, v in best.items() if any(x[0] == t for x in v)}, key=lambda k: (-max(abs(x[2]) for x in best[k] if x[0] == t), k)) for t in tasks}
    chosen = []
    if len(best) <= max_total: chosen = sorted(best, key=lambda k: (-max(abs(x[2]) for x in best[k]), k))
    else:
        ptr = {t: 0 for t in tasks}
        while len(chosen) < max_total and any(ptr[t] < len(pertask[t]) for t in tasks):
            for t in tasks:
                while ptr[t] < len(pertask[t]) and pertask[t][ptr[t]] in chosen: ptr[t] += 1
                if ptr[t] < len(pertask[t]) and len(chosen) < max_total: chosen.append(pertask[t][ptr[t]]); ptr[t] += 1
    return [dict(l=l, n=n, cells=sorted(best[(l, n)]), a_max=max(abs(x[2]) for x in best[(l, n)])) for l, n in chosen]


def parent_partners_e3(targets, A, cols_by_layer):
    """P3: jak LC.parent_partners, ale przydział wg malejącego NAJWIĘKSZEGO |a| celu (komórki jednego celu kolejno, wg |a| komórki)."""
    from atlas import lineage_v5_common as LC
    tset = {(x['l'], x['n']) for x in targets}; amax = {(x['l'], x['n']): x['a_max'] for x in targets}
    cells = [dict(l=x['l'], n=x['n'], task=t, cls=c, a=a) for x in targets for t, c, a in x['cells']]
    cells.sort(key=lambda z: (-amax[(z['l'], z['n'])], z['l'], z['n'], -abs(z['a']), z['task'], z['cls']))
    used = {}
    for z in cells:
        l, n = z['l'], z['n']; U = cols_by_layer[l]; cos = U[:, n] @ U
        excl = [j for (ll, j) in tset if ll == l]
        cand = LC.candidates(A[(z['task'], z['cls'])][l], z['a'], excl)
        cand = [int(j) for j in cand if n in used.get((l, int(j)), set()) or len(used.get((l, int(j)), set())) < LC.PARTNER_MAX_TARGETS]
        cand.sort(key=lambda j: (-cos[j], j))
        if not cand: z.update(partner=None, cos=None, rank=None, cd=False, n_candidates=0); continue
        j = cand[0]; used.setdefault((l, j), set()).add(n)
        z.update(partner=j, cos=float(cos[j]), rank=1, cd=bool(cos[j] >= LC.CD_COS), n_candidates=len(cand))
    for j, s in used.items(): assert len(s) <= LC.PARTNER_MAX_TARGETS
    assert not any(z['partner'] is not None and (z['l'], z['partner']) in tset for z in cells), 'partner jest celem'
    return cells


def stage_parent_select():
    f = OUT / 'selection_parent.json'
    if f.exists(): return jload(f)
    sel = jload(OUT / 'gate_E3.json')['selected']
    A = {(t, c): M for t in sel for c, M in dla(PARENT, t).items()}     # wyłącznie DLA rodzica (SEL)
    targets = select_targets_e3(A, sel)
    layers = sorted({x['l'] for x in targets})
    cols = {l: ucols(PARENT, l) for l in layers}
    cells = parent_partners_e3(targets, A, cols); ff = next(iter(A.values())).shape[1]
    used = {(x['l'], x['n']) for x in targets} | {(z['l'], z['partner']) for z in cells if z['partner'] is not None}
    cal = []
    for l in layers: cal += random_neurons(np.random.default_rng([SEED_CAL, l]), [l], N_CAL, used | set(cal), ff)
    val = random_neurons(np.random.default_rng(SEED_VAL1), [x['l'] for x in targets], N_VAL, used | set(cal), ff) if targets else []
    cm = [z for z in cells if z['partner'] is not None]
    out = dict(targets=targets, cells=cells, layers=layers, calib=cal, valid1=val, tasks=sel, ff=ff,
               counts=dict(targets=len(targets), cells=len(cells), cells_CM=len(cm), neurons_CM=len({(z['l'], z['n']) for z in cm}),
                           tasks_CM=len({z['task'] for z in cm}), neurons_CD=len({(z['l'], z['n']) for z in cells if z['cd']}),
                           unique_partners=len({(z['l'], z['partner']) for z in cm}),
                           partners_shared=sum(1 for j in {(z['l'], z['partner']) for z in cm} if len({z['n'] for z in cm if (z['l'], z['partner']) == j}) > 1),
                           neurons_CM_dup_block=len({(z['l'], z['n']) for z in cm if z['l'] < 24}), neurons_CM_shift_block=len({(z['l'], z['n']) for z in cm if z['l'] >= 24})))
    jdump(f, out); log('selekcja rodzica', out['counts']); return out


def ctrl_jobs(model, tasks, P, keys, cal_key='calib'):
    J = []
    for t in tasks:
        sel = ([tuple(x) for x in P[cal_key]] if keys and keys[0].endswith('1') else []) + [tuple(x) for k in keys for x in P[k]]
        J += [(model, 'SEL', t, sel), (model, 'TEST', t, [tuple(x) for k in keys for x in P[k]])]
    return J


def parent_jobs(P):
    J = []
    for t in P['tasks']:
        tg = [(z['l'], z['n']) for z in P['cells'] if z['task'] == t]
        pr = [(z['l'], z['partner']) for z in P['cells'] if z['task'] == t and z['partner'] is not None]
        J.append((PARENT, 'PRED', t, tg + pr))
    return J + ctrl_jobs(PARENT, P['tasks'], P, ['valid1'])


def records(model, st, t, res):
    cls, bl = row_meta(model, st, t)
    return {f'L{l}N{n}': dict(by_class={c: dict(a=cls_mean(v['a'], cls, c), d=cls_mean(v['d'], cls, c)) for c in sorted(set(cls))},
                              d_rows=[float(x) for x in v['d']]) for (l, n), v in sorted(res.items())}


def run_jobs(J, R=None, tag=''):
    R = R or {}
    for m, st, t, ns in J:
        R.setdefault(st, {}).setdefault(t, {}).update(records(m, st, t, measure(m, st, t, ns, tag=tag))); drop_cache(m, st, t)
    if J: R['meta'] = {st: {t: dict(zip(('cls', 'block'), row_meta(J[0][0], st, t))) for t in R[st]} for st in R if st in ('SEL', 'PRED', 'TEST')}
    return R


def revisions(full=True):
    out = {}
    for m in (PARENT, CHILD):
        fs = sorted(p.name for p in MODEL_DIR[m].glob('*.safetensors')) + ['config.json'] + list(tok_files(m))
        out[m] = {f: (sha_file(MODEL_DIR[m] / f) if full or not f.endswith('.safetensors') else (MODEL_DIR[m] / f).stat().st_size) for f in fs}
    return out


def stage_parent():
    P = stage_parent_select(); J = parent_jobs(P)
    if P['counts']['neurons_CM'] < 12 or P['counts']['tasks_CM'] < 3:
        log('LICZNIK po P3 < 12 neuronów / 3 zadań -> wynik 1, ablacje i dziecko nie ruszają', P['counts'])
        jdump(OUT / 'parent_records.json', dict(skipped='licznik po P3 < 12 neuronów lub < 3 zadania', counts=P['counts'])); return
    for m, st, t, ns in J: PG.plan(*plan_weight(m, st, t, ns))
    est_child(P)
    R = run_jobs(J); R['revisions_light'] = revisions(full=False)
    jdump(OUT / 'parent_records.json', R); log('rodzic gotowy')


def _an():
    import importlib.util
    sp = importlib.util.spec_from_file_location('e3_analyze', HERE / 'analyze_e3.py'); AN = importlib.util.module_from_spec(sp); sp.loader.exec_module(AN); return AN


# ------------------------------------------------------------------ zamrożenia Z2/Z3 (plik sha + commit + tag)
def git_freeze(n, files, msg):
    """Commit TYLKO wskazanych plików + tag (poza DRY). Błąd gita nie przerywa biegu (plik sha jest blokadą), ale jest logowany
    i zapisany w pliku zamrożenia (commit=None)."""
    if DRY: return None
    try:
        rel = [str(Path(f).resolve().relative_to(ROOT)) for f in files]
        subprocess.run(['git', 'add', '-f', '--', *rel], cwd=ROOT, check=True, capture_output=True)
        subprocess.run(['git', 'commit', '-m', msg + '\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>', '--only', '--', *rel], cwd=ROOT, check=True, capture_output=True)
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
        subprocess.run(['git', 'tag', ZTAG[n], h], cwd=ROOT, check=True, capture_output=True); return h
    except Exception as e:
        log('git_freeze błąd', n, repr(e), getattr(e, 'stderr', b'')[-500:] if hasattr(e, 'stderr') else ''); return None


def stage_z2():
    from atlas.heavy_F_comp import rr
    P = jload(OUT / 'selection_parent.json'); R = jload(OUT / 'parent_records.json')
    fp = OUT / 'FROZEN_Z2_E3.json'
    if fp.exists(): log('FROZEN_Z2_E3.json już istnieje — bez zmian'); return
    ch = [p.name for p in (OUT / 'units').glob(f'{CHILD}__*')]
    assert not ch, ('istnieją jednostki dziecka — Z2 po fakcie niedozwolone', ch[:3])
    cells = []
    for z in ([] if 'skipped' in R else P['cells']):
        g = R['PRED'][z['task']][f"L{z['l']}N{z['n']}"]['by_class'][z['cls']]
        e = dict(z, a_pred=g['a'], d_pred=g['d'], r_parent=rr(g))
        if z['partner'] is not None:
            gp = R['PRED'][z['task']][f"L{z['l']}N{z['partner']}"]['by_class'][z['cls']]; e.update(a_partner=gp['a'], d_partner=gp['d'], r_partner=rr(gp))
        cells.append(e)
    pred = dict(cells=cells, targets=P['targets'], counts=P['counts'], skipped=R.get('skipped'), selection_sha=sha_file(OUT / 'selection_parent.json'))
    pred['sha256'] = sha_obj(cells); jdump(OUT / 'pred_E3.json', pred)
    jdump(fp, dict(sha256=pred['sha256'], n_cells=len(cells), counts=P['counts'], time=time.strftime('%F %T')))
    h = git_freeze(2, [OUT / 'pred_E3.json', fp, OUT / 'selection_parent.json'], 'LINEAGE E3 Yi: Z2 (cele, partnerzy rodzica, r na PRED, licznik)')
    d = jload(fp); d['commit'] = h; jdump(fp, d); log('Z2', pred['sha256'][:16], len(cells), 'commit', h)


def load_frozen():
    pred = jload(OUT / 'pred_E3.json'); fz = jload(OUT / 'FROZEN_Z2_E3.json')
    assert sha_obj(pred['cells']) == fz['sha256'] == pred['sha256'], 'pred_E3 != FROZEN_Z2_E3'; return pred


# ------------------------------------------------------------------ dziecko C1 (bez ablacji) -> Z3 -> C2
def child_select(pred):
    """C1: kopie (warstwy dziecka z mapy), kwalifikacja z DLA dziecka na SEL, partnerzy dziecka (3, <= 2 cele), kontrole dziecka."""
    from atlas import lineage_v5_common as LC
    f = OUT / 'selection_child.json'
    if f.exists(): return jload(f)
    tasks = sorted({z['task'] for z in pred['cells']})
    if pred.get('skipped'):
        out = dict(model=CHILD, cells=[], frozen_sha=pred['sha256'], tasks=[], layers=[], calib=[], valid1=[], ff=0, skipped=pred['skipped'],
                   counts=dict(cells=0, copies=0, copies_qualify=0, sign_change=0, triples=0, neurons_triples=0, tasks_triples=0, neurons_CD=0, unique_child_partners=0))
        jdump(f, out); log('C1 pominięte:', pred['skipped']); return out
    A = {(t, c): M for t in tasks for c, M in dla(CHILD, t).items()}
    src = {(x['l'], x['n']) for x in pred['targets']} | {(z['l'], z['partner']) for z in pred['cells'] if z['partner'] is not None}
    excl = {}
    for l, n in src:
        for lc in COPIES.get(l, []): excl.setdefault(lc, set()).add(n)
    amax = {(x['l'], x['n']): x['a_max'] for x in pred['targets']}
    cells = []; cols = {}; usedL = {}
    for z in sorted(pred['cells'], key=lambda z: (-amax[(z['l'], z['n'])], z['l'], z['n'], -abs(z['a']), z['task'], z['cls'])):
        l, n = z['l'], z['n']; e = dict(z, copies=[])
        for lc in COPIES.get(l, []):
            ac = float(A[(z['task'], z['cls'])][lc, n])
            c = dict(lc=lc, a_child_sel=ac, copy_qualifies=bool(abs(ac) >= LC.A_MIN and np.sign(ac) == np.sign(z['a'])),
                     sign_change=bool(abs(ac) >= LC.A_MIN and np.sign(ac) != np.sign(z['a'])), child_partners=None, child_partner_cos=None)
            if c['copy_qualifies'] and z['partner'] is not None:
                if lc not in cols: cols[lc] = ucols(CHILD, lc)
                cr = cols[lc][:, n] @ cols[lc]
                c['child_partners'] = LC.child_partners(A[(z['task'], z['cls'])][lc], ac, n, cr, sorted(excl.get(lc, set())), used=usedL.setdefault(lc, {}))
                if c['child_partners']:
                    assert not set(c['child_partners']) & excl.get(lc, set()); c['child_partner_cos'] = [float(cr[j]) for j in c['child_partners']]
            e['copies'].append(c)
        cells.append(e)
    for lc, u in usedL.items(): assert all(len(s) <= LC.PARTNER_MAX_TARGETS for s in u.values())
    # kontrole dziecka (E0 §6, tylko E4): kalibracyjne 20/warstwę kopii (SEL), walidacyjne 60 (SEL+TEST), warstwy wg liczby kopii
    clayers = sorted({c['lc'] for z in cells for c in z['copies']}); ff = next(iter(A.values())).shape[1]
    used = {(lc, n) for lc, s in excl.items() for n in s} | {(c['lc'], j) for z in cells for c in z['copies'] for j in (c['child_partners'] or [])}
    cal = []
    for lc in clayers: cal += random_neurons(np.random.default_rng([SEED_CCAL, lc]), [lc], N_CCAL, used | set(cal), ff)
    prop = [c['lc'] for z in cells for c in z['copies']]
    val = random_neurons(np.random.default_rng(SEED_CVAL1), prop, N_CVAL, used | set(cal), ff) if prop else []
    trip = [(z['task'], z['cls'], z['l'], z['n'], c['lc']) for z in cells if z['partner'] is not None for c in z['copies'] if c['copy_qualifies'] and c['child_partners']]
    counts = dict(cells=len(cells), copies=sum(len(z['copies']) for z in cells), copies_qualify=sum(c['copy_qualifies'] for z in cells for c in z['copies']),
                  sign_change=sum(c['sign_change'] for z in cells for c in z['copies']), triples=len(trip),
                  neurons_triples=len({(x[2], x[3]) for x in trip}), tasks_triples=len({x[0] for x in trip}),
                  neurons_CD=len({(z['l'], z['n']) for z in cells if z.get('cd') for c in z['copies'] if c['copy_qualifies'] and c['child_partners']}),
                  unique_child_partners=len({(c['lc'], j) for z in cells for c in z['copies'] for j in (c['child_partners'] or [])}))
    out = dict(model=CHILD, cells=cells, frozen_sha=pred['sha256'], tasks=tasks, layers=clayers, calib=cal, valid1=val, ff=ff, counts=counts)
    jdump(f, out); log('C1', counts)
    if counts['neurons_triples'] < 12 or counts['tasks_triples'] < 3: log('LICZNIK po C1 < 12 neuronów / 3 zadań -> wynik 1; C2 nie rusza (tylko kontrole E4 nie są potrzebne)')
    return out


def stage_c1():
    pred = load_frozen()
    if (OUT / 'selection_child.json').exists(): return
    assert not list((OUT / 'units').glob(f'{CHILD}__*')), 'jednostki ablacji dziecka przed C1/Z3'
    child_select(pred)


def stage_z3():
    fp = OUT / 'FROZEN_Z3_E3.json'
    if fp.exists(): log('FROZEN_Z3_E3.json już istnieje — bez zmian'); return
    CS = jload(OUT / 'selection_child.json'); pred = load_frozen(); assert CS['frozen_sha'] == pred['sha256']
    assert not list((OUT / 'units').glob(f'{CHILD}__*')), 'jednostki ablacji dziecka przed Z3'
    jdump(fp, dict(sha256=sha_file(OUT / 'selection_child.json'), counts=CS['counts'], time=time.strftime('%F %T')))
    h = git_freeze(3, [OUT / 'selection_child.json', fp], 'LINEAGE E3 Yi: Z3 (kopie, partnerzy dziecka, wspólne trójki, licznik)')
    d = jload(fp); d['commit'] = h; jdump(fp, d); log('Z3', d['sha256'][:16], 'commit', h)


def load_z3():
    fz = jload(OUT / 'FROZEN_Z3_E3.json'); assert sha_file(OUT / 'selection_child.json') == fz['sha256'], 'selection_child != FROZEN_Z3'
    return jload(OUT / 'selection_child.json')


def child_jobs(CS):
    J = []
    for t in CS['tasks']:
        cp = [(c['lc'], j) for z in CS['cells'] if z['task'] == t and z['partner'] is not None for c in z['copies'] if c['copy_qualifies'] and c['child_partners'] for j in c['child_partners']]
        co = [(c['lc'], z['n']) for z in CS['cells'] if z['task'] == t and z['partner'] is not None for c in z['copies'] if c['copy_qualifies']]
        J += [(CHILD, 'PRED', t, cp), (CHILD, 'TEST', t, co)]
    return [j for j in J if j[3]]


def est_child(P):
    """Szacunek planu dziecka (przed C1) do ETA: kopie ~1,5 × komórki, partnerzy 3 × kopie, kontrole jak u rodzica."""
    Lc = nlayers(CHILD)
    for t in P['tasks']:
        c = [z for z in P['cells'] if z['task'] == t]; Pn = len(task_rows(PARENT, t, 'PRED'))
        PG.plan(sum(Pn * 1.5 * 4 * max(Lc - (z['l'] + 8), 1) for z in c), 0)
        PG.plan(2 * Pn * (N_CCAL * len(P['layers']) * 1.5 + 2 * N_CVAL) * max(Lc - 32, 1), 0)


def stage_c2():
    CS = load_z3()
    if CS['counts']['neurons_triples'] < 12 or CS['counts']['tasks_triples'] < 3:
        log('C2 nie rusza (licznik po C1 < 12/3) -> wynik 1'); jdump(OUT / 'child_records.json', dict(skipped='licznik po C1', counts=CS['counts'])); return
    J = child_jobs(CS) + ctrl_jobs(CHILD, CS['tasks'], CS, ['valid1'])
    if PG.N == 0:
        for m, st, t, ns in J: PG.plan(*plan_weight(m, st, t, ns))
    R = run_jobs(J); R['revisions_light'] = revisions(full=False); jdump(OUT / 'child_records.json', R); log('dziecko gotowe')


def stage_valid2():
    """E0 §6: tylko gdy walidacja 1 (m=5) nie przeszła w rodzicu lub dziecku: nowe 60 w obu modelach (ziarna osobne)."""
    P = jload(OUT / 'selection_parent.json'); CS = load_z3()
    if 'valid2' not in P:
        used = {(x['l'], x['n']) for x in P['targets']} | {(z['l'], z['partner']) for z in P['cells'] if z['partner'] is not None} | {tuple(x) for x in P['calib']} | {tuple(x) for x in P['valid1']}
        P['valid2'] = random_neurons(np.random.default_rng(SEED_VAL2), [x['l'] for x in P['targets']], N_VAL, used, P['ff']); jdump(OUT / 'selection_parent.json', P)
    v2 = OUT / 'selection_child_valid2.json'
    if not v2.exists():
        used = {(c['lc'], z['n']) for z in CS['cells'] for c in z['copies']} | {(c['lc'], j) for z in CS['cells'] for c in z['copies'] for j in (c.get('child_partners') or [])} | {tuple(x) for x in CS['calib']} | {tuple(x) for x in CS['valid1']}
        jdump(v2, dict(valid2=random_neurons(np.random.default_rng(SEED_CVAL2), [c['lc'] for z in CS['cells'] for c in z['copies']], N_CVAL, used, CS['ff'])))
    CSv = dict(CS, valid2=jload(v2)['valid2'])
    for model, fn, PP in ((PARENT, 'parent_records.json', P), (CHILD, 'child_records.json', CSv)):
        J = ctrl_jobs(model, PP['tasks'], PP, ['valid2'])
        for m, st, t, ns in J: PG.plan(*plan_weight(m, st, t, ns))
        R = run_jobs(J, jload(OUT / fn)); jdump(OUT / fn, R)
    log('walidacja 2 zmierzona')


# ------------------------------------------------------------------ kontrole: atrapa + parytet z StreamerL (adapter v2)
def stage_checks():
    P = jload(OUT / 'selection_parent.json'); t = P['tasks'][0]; rows = task_rows(PARENT, t, 'PRED')
    D = dla(PARENT, t); mx = np.max(np.stack([np.abs(v) for v in D.values()]), 0)
    Lp = nlayers(PARENT); probe = [l for l in (4, 12, 20, 26, Lp - 1) if l < Lp]
    tg = [(l, int(np.argmax(mx[l]))) for l in probe]; out = dict(task=t, neurons=[f'L{l}N{n}' for l, n in tg])
    dm = measure(PARENT, 'PRED', t, tg, factor=0.0, tag='DUMMY')
    out['dummy_max_abs_d'] = float(max(np.abs(v['d']).max() for v in dm.values())); out['dummy_max_abs_a'] = float(max(np.abs(v['a']).max() for v in dm.values()))
    out['dummy_pass'] = bool(out['dummy_max_abs_d'] <= 1e-4 and out['dummy_max_abs_a'] <= 1e-5)
    mine = measure(PARENT, 'PRED', t, tg)
    from atlas import stream_atlas_llama as SAL
    _S.clear(); _WD.clear(); SA = SAL.install(); S2 = SA.Streamer(MODEL_DIR[PARENT])
    import run as E0run   # parytet: ta sama funkcja co w E0 (zamrożona), Streamer = StreamerL
    out['stream_atlas_parity'] = E0run.parity_stream_atlas(S2, rows, tg, mine); del S2
    out['hf_ref'] = 'zastąpione: mini_model_check_e3.json (mini-Llama vs HF fp32) + PASS adaptera v2 (StreamerL vs HF) + parytet powyżej'
    jdump(OUT / 'checks.json', out); drop_cache(PARENT, 'PRED', t); log('checks', {k: v for k, v in out.items() if k != 'stream_atlas_parity'}, 'parity', out['stream_atlas_parity']['max_abs_d'])


# ------------------------------------------------------------------ main
CODE_FILES = ('run_e3.py', 'analyze_e3.py', 'e3_tasks.py', 'waiter_e3.py', 'freeze_e3.py', 'mini_model_check_e3.py', 'run.py', 'analyze.py',
              '../../atlas/lineage_v5_common.py', '../../atlas/decomp_pron_llama.py', '../../atlas/decomp_pron.py', '../../atlas/stream_atlas_llama.py',
              '../../atlas/heavy_F_comp.py', '../../atlas/tasks.py', 'PREREG_E3_Yi.md', '../../atlas/nommap_e3.py', '../../atlas/weights_nommap.py')
PRE_Z1 = ('tasks', 'pilot')


def check_code(stage):
    """Bieg na wierszach zadań (poza DRY) tylko z kodem i PREREG zgodnym z FROZEN_E3.json (Z1)."""
    if DRY or stage in PRE_Z1: return
    F = HERE / 'FROZEN_E3.json'
    if not F.exists(): raise SystemExit('brak FROZEN_E3.json (Z1) — bieg na wierszach zadań niedozwolony')
    fz = jload(F)
    for f, h in fz['files'].items(): assert sha_file(HERE / f) == h, ('plik != FROZEN_E3 (Z1)', f)
    tf = OUT / 'tasks_E3_Yi.json'; assert sha_file(tf) == fz['tasks_sha'], 'tasks_E3_Yi.json != Z1'
    for m, d in fz['revisions'].items():
        for f, h in d.items():
            assert sha_file(MODEL_DIR[m] / f) == h, ('plik modelu/wag != Z1 (sha)', m, f)


def main(stage):
    check_code(stage); lowprio(); log('start', stage, 'DRY' if DRY else '', 'threads', THREADS, 'pid', os.getpid(), 'nommap', NOMMAP)
    if stage in ('tasks', 'pilot', 'all') and not (OUT / 'tasks_E3_Yi.json').exists(): stage_tasks()
    if stage == 'pilot': stage_pilot()
    if stage in ('gate', 'all') and not (OUT / 'gate_E3.json').exists(): stage_gate()
    if stage in ('parent', 'all') and not (OUT / 'parent_records.json').exists(): stage_parent()
    if stage in ('z2', 'all'): stage_z2()
    if stage in ('checks', 'all') and not (OUT / 'checks.json').exists() and 'skipped' not in jload(OUT / 'parent_records.json'): stage_checks()
    if stage in ('c1', 'all'): stage_c1()
    if stage in ('z3', 'all'): stage_z3()
    if stage in ('c2', 'all') and not (OUT / 'child_records.json').exists(): stage_c2()
    if stage == 'valid2' or (stage == 'all' and _an().need_valid2(OUT)): stage_valid2()
    if stage == 'all':
        rc = subprocess.call([sys.executable, str(HERE / 'analyze_e3.py'), str(OUT)]); assert rc == 0, f'analyze rc={rc}'
    log('koniec', stage, f'{(time.time() - T0) / 60:.1f} min', f'peak {peak_gib():.2f} GiB')


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    try: main(st)
    except Stop as e: log('zatrzymane:', e, '(jednostki zapisane; wznowienie tą samą komendą)'); sys.exit(4)
