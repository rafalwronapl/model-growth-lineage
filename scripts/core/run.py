"""E0 (PREREG_E0_sufit_Qwen25_05B.md, SZKIC — kod NIEZAMROŻONY): Qwen2.5-0.5B -> Qwen2.5-0.5B-Instruct, mapa tożsamościowa.

Maszyneria (reużyta, bez kopii reguł):
  * wiersze/zbiory/dobór: atlas.lineage_v5_common (SEL/PRED/TEST = sha256(blok) mod 3, cele, partnerzy C-M/C-D, partnerzy dziecka);
  * a, d: atlas.decomp_pron (Stream.base_pass + run_group + direct_terms = maszyneria A3): a = człon bezpośredni ablacji
    (zamrożony mianownik końcowej normy), d = pełny efekt zerowania wejścia down_proj na ostatnim tokenie;
  * r = atlas.heavy_F_comp.rr (1 - d/a, definicja A3) — import.
Etapy (python run.py <etap>):  tasks | gate | parent | valid2 | freeze | checks | child | identity | all
  tasks   : lista kandydatów (alfabetycznie) -> E0/tasks_E0.json (przed przebiegiem bazowym), równość tokenizerów
  gate    : przebieg bazowy SEL obu modeli (trafność + a wszystkich neuronów) -> gate_E0.json (bramka E7, <= 6 zadań)
  parent  : cele, partnerzy, kontrole (kalibracyjne 20/warstwę, walidacyjne 60); ablacje rodzica: SEL (kontrole), PRED (cele+partnerzy),
            TEST (walidacyjne) -> parent_records.json + licznik §8
  valid2  : tylko gdy walidacja 1 FAIL (analyze.validation): nowe 60 kontroli (m=10)
  freeze  : pred_E0.json + FROZEN_pred_E0.json (sha); odmawia, gdy istnieją jednostki TEST dziecka
  checks  : atrapa (czynnik 0), referencja HF fp32 (5 neuronów, a i d do 1e-4), parytet z atlas.stream_atlas.Streamer (d)
  child   : C1 (kwalifikacja kopii z SEL dziecka, partnerzy dziecka) + C2 (partnerzy PRED, kopie TEST, kontrole 20/warstwę TEST)
  identity: to samo co child z „dzieckiem” = rodzic (kontrola 1)
Zapis: jednostka = (model, zbiór, zadanie, warstwa wejścia, porcja <= VCHUNK wariantów) -> E0/units/*.npz (tmp -> os.replace);
  wznowienie pomija gotowe jednostki; przerwana jednostka liczona od nowa (deterministycznie). Log E0/log.txt: i/N, %, ETA;
  E0/eta.json (elapsed_s, eta_s) dla tools/pilot_gate.py (sonda etajson). STOP w E0/ -> wyjście rc=4 po bieżącej jednostce.
Środowisko: BelowNormal, ATLAS_THREADS (domyślnie 3, zakres 2-4), RAM_PAUSE_GB.
DRY: E0_DRY=1 -> katalog E0_dry, 8 wierszy/klasę/zbiór, 2 zadania, 4 cele, mało kontroli (test maszynerii i pomiar czasu).
E0_STOP_AFTER_UNITS=k -> Stop po k jednostkach (test wznowienia)."""
import os, sys, json, time, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np

PARENT, CHILD = 'Qwen2.5-0.5B', 'Qwen2.5-0.5B-Instruct'
DRY = os.environ.get('E0_DRY') == '1'
OUT = Path(os.environ.get('E0_OUT') or (HERE / ('E0_dry' if DRY else 'E0'))); OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'units').mkdir(exist_ok=True); (OUT / 'cache').mkdir(exist_ok=True)
THREADS = min(4, max(2, int(os.environ.get('ATLAS_THREADS', '3'))))
RAM_PAUSE = float(os.environ.get('RAM_PAUSE_GB', '1.0'))
CAP = 8 if DRY else 48                     # wierszy na (zadanie, klasa, zbiór) — parametr wykonawczy (PREREG nie ustala; >= 24 wymagane)
MAX_TASKS = 2 if DRY else 6
N_TARGETS = 4 if DRY else 30; PER_LAYER = 8
N_CAL = 2 if DRY else 20; N_VAL = 3 if DRY else 60; N_CHILD_CTRL = 2 if DRY else 20
VCHUNK = 32; CHUNK_ROWS = int(os.environ.get('STREAM_CHUNK_ROWS', '1536')); TOL = 2e-3
SEED_CAL, SEED_VAL1, SEED_VAL2, SEED_CCTRL = 20261121, 20261122, 20261123, 20261124
WIN, WIN2 = (0.55, 0.90), (0.50, 0.95)
STOP_AFTER = int(os.environ.get('E0_STOP_AFTER_UNITS', '0')); _UNITS_THIS_RUN = [0]
T0 = time.time()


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


def guard():
    if (OUT / 'STOP').exists(): raise Stop('plik STOP')
    if STOP_AFTER and _UNITS_THIS_RUN[0] >= STOP_AFTER: raise Stop(f'E0_STOP_AFTER_UNITS={STOP_AFTER}')
    while free_gb() < RAM_PAUSE:
        log(f'RAM < {RAM_PAUSE} GiB — pauza'); time.sleep(60)
        if (OUT / 'STOP').exists(): raise Stop('plik STOP')


# ------------------------------------------------------------------ postęp / ETA (wiersz×warstwa)
class Progress:
    def __init__(s): s.total = 0.0; s.done = 0.0; s.sec = 0.0; s.n = 0; s.N = 0
    def plan(s, w, n=1): s.total += w; s.N += n
    def tick(s, w, sec, label):
        s.done += w; s.sec += sec; s.n += 1; _UNITS_THIS_RUN[0] += 1
        spu = s.sec / max(s.done, 1e-9); rem = max(s.total - s.done, 0) * spu
        pct = 100 * s.done / max(s.total, 1e-9)
        log(f'{s.n}/{s.N} ({pct:.1f}%) ETA {rem / 60:.1f} min | {label} {sec:.1f}s')
        jdump(OUT / 'eta.json', dict(elapsed_s=time.time() - T0, eta_s=rem, units_done=s.n, units_total=s.N, pct=pct, sec_per_rowlayer=spu, time=time.strftime('%F %T')))
PG = Progress()


# ------------------------------------------------------------------ wiersze
def shim(model):
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    return Shim(AutoTokenizer.from_pretrained(ROOT / 'models' / model))


_ROWS = {}
def rows_for(model):
    if model not in _ROWS:
        from atlas import lineage_v5_common as LC
        rr, info = LC.build_rows(shim(model), cap=CAP); _ROWS[model] = (rr, info)
    return _ROWS[model]


def task_rows(model, task, st):
    return [r for r in rows_for(model)[0] if r['task'] == task and r['set'] == st]


def stage_tasks():
    rr, info = rows_for(PARENT); rc, ic = rows_for(CHILD)
    same = [(r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in rr] == [(r['text'], r['ids'], r['pos_id'], r['neg_id']) for r in rc]
    if not same: raise SystemExit('STOP: identyfikatory tokenów rodzic != dziecko')
    tf = {m: {f: sha_file(ROOT / 'models' / m / f) for f in ('tokenizer.json', 'vocab.json', 'merges.txt')} for m in (PARENT, CHILD)}
    cand = sorted(t for t, v in info.items() if v['candidate'])
    jdump(OUT / 'tasks_E0.json', dict(candidates=cand, info=info, cap_per_class_set=CAP, rows_sha=sha_obj([(r['task'], r['set'], r['text']) for r in rr]),
                                      tokenizer_files=tf, tokenizer_files_equal=tf[PARENT] == tf[CHILD], ids_equal=same, time=time.strftime('%F %T')))
    log('tasks: kandydaci', len(cand), cand)


# ------------------------------------------------------------------ przebieg bazowy (cache) i jednostki ablacji
_S = {}
def stream(model):
    if model not in _S:
        from atlas import decomp_pron as DP
        DP.log = lambda *a: None
        _S.clear(); _S[model] = DP.Stream(ROOT / 'models' / model)
    return _S[model]


def cache_path(model, st, task): return OUT / 'cache' / f'{model}_{st}_{task}.pt'


def get_cache(model, st, task):
    import torch
    from atlas import decomp_pron as DP
    S = stream(model); rows = task_rows(model, task, st)
    spec = dict(n_ctrl=0, _key=sha_obj([(r['text'], r['pos_id'], r['neg_id']) for r in rows]), _model=model)
    cf = cache_path(model, st, task)
    if cf.exists():
        try:
            C = torch.load(cf, weights_only=False)
            if C['key'] == spec['_key'] and C.get('model') == model: return S, C, rows
        except Exception as e: log('cache nieczytelny', cf.name, e)
    guard(); t = time.time()
    C = DP.base_pass(S, rows, list(range(S.L)), {l: [] for l in range(S.L)}, spec, cf)
    log('base', model, st, task, len(rows), 'wierszy', f'{time.time() - t:.1f}s')
    return S, C, rows


_WD = {}
def wd(model, l):
    k = (model, l)
    if k not in _WD:
        if len(_WD) > 4: _WD.clear()
        _WD[k] = stream(model).W.get(f'model.layers.{l}.mlp.down_proj.weight')
    return _WD[k]


def a_all(S, C, model):
    """a (ablacja, człon bezpośredni, zamrożony mianownik) dla WSZYSTKICH neuronów: (L, P, ff)."""
    import torch
    rs = torch.rsqrt(C['var_fin'] + S.eps); gdu = S.g[None] * C['du']
    out = []
    for l in range(S.L):
        proj = gdu @ wd(model, l)              # (P, ff)
        out.append((-C['act'][l] * proj * rs[:, None]).numpy())
    return np.stack(out)


def _h(ns): return hashlib.sha256(','.join(map(str, ns)).encode()).hexdigest()[:8]
def unit_name(model, st, task, l0, k, ns, tag=''): return OUT / 'units' / f"{tag + '__' if tag else ''}{model}__{st}__{task}__L{l0:02d}__{k:03d}_{_h(ns)}.npz"


def plan_variants(neurons):
    """neurons: lista (l, n) -> {l0: [porcje]} (unikalne, posortowane)."""
    by = {}
    for l, n in sorted(set(neurons)): by.setdefault(l, []).append(n)
    return {l: [ns[i:i + VCHUNK] for i in range(0, len(ns), VCHUNK)] for l, ns in by.items()}


def plan_weight(model, st, task, neurons, L=24):
    P = len(task_rows(model, task, st)); w = 0; n = 0
    for l, chunks in plan_variants(neurons).items():
        for ch in chunks:
            if not unit_name(model, st, task, l, chunks.index(ch), ch).exists(): w += P * len(ch) * max(L - l, 1); n += 1
    return w, n


def measure(model, st, task, neurons, factor=1.0, tag=''):
    """Ablacja (zerowanie, factor=1) wariantów pojedynczych neuronów; zwraca {(l,n): dict(a=[P], d=[P])} + meta."""
    import torch
    from atlas import decomp_pron as DP
    plan = plan_variants(neurons); res = {}; S = C = rows = None
    for l0, chunks in plan.items():
        for k, ns in enumerate(chunks):
            f = unit_name(model, st, task, l0, k, ns, tag)
            if not f.exists():
                guard()
                if C is None: S, C, rows = get_cache(model, st, task)
                t = time.time(); W = wd(model, l0)
                C['wcols'][l0] = {int(n): W[:, n].clone() for n in ns}
                var = [(f'N{n}', [(int(n), factor)], False) for n in ns]
                M, chk = DP.run_group(S, C, rows, l0, var, CHUNK_ROWS, TOL)
                d = (M - C['margin_base'][None]).numpy()
                a = np.stack([DP.direct_terms(S, C, dict(layer=l0, edit=[(int(n), factor)]))[0].numpy() for n in ns])
                tmp = f.with_name(f.stem + '.tmp.npz'); np.savez(tmp, n=np.array(ns), a=a, d=d, check_max=np.array(max([c['max_abs_diff'] for c in chk], default=0.0)))
                os.replace(tmp, f); PG.tick(len(rows) * len(ns) * max(S.L - l0, 1), time.time() - t, f'{model[-8:]} {st} {task} L{l0} x{len(ns)}')
            z = np.load(f)
            assert list(z['n']) == list(ns), ('jednostka: inna lista neuronów', f.name)
            for j, n in enumerate(ns): res[(l0, int(n))] = dict(a=z['a'][j], d=z['d'][j])
    return res


def row_meta(model, st, task):
    rr = task_rows(model, task, st); return [r['cls'] for r in rr], [r['block'] for r in rr]


def cls_mean(x, cls, c): x = np.asarray(x); m = np.array(cls) == c; return float(x[m].mean())


# ------------------------------------------------------------------ gate (E7)
def stage_gate():
    T = jload(OUT / 'tasks_E0.json'); cand = T['candidates']; G = jload(OUT / 'gate_partial.json') if (OUT / 'gate_partial.json').exists() else {}
    for model in (PARENT, CHILD):
        for t in cand:
            k = f'{model}|{t}'
            if k in G: continue
            guard(); tt = time.time(); S, C, rows = get_cache(model, 'SEL', t)
            A = a_all(S, C, model); cls = [r['cls'] for r in rows]
            np.savez_compressed(OUT / f'dla_{model}_{t}.tmp.npz', **{f'a_{c}': A[:, np.array(cls) == c].mean(1).astype(np.float32) for c in sorted(set(cls))})
            os.replace(OUT / f'dla_{model}_{t}.tmp.npz', OUT / f'dla_{model}_{t}.npz')
            G[k] = dict(acc=float(np.mean(C['margin_base'].numpy() > 0)), n=len(rows)); jdump(OUT / 'gate_partial.json', G)
            _UNITS_THIS_RUN[0] += 1; log('gate', k, G[k], f'{time.time() - tt:.1f}s')
    acc = {t: (G[f'{PARENT}|{t}']['acc'], G[f'{CHILD}|{t}']['acc']) for t in cand}
    def inw(t, w): return all(w[0] <= a <= w[1] for a in acc[t])
    sel = [t for t in cand if inw(t, WIN)]; rule = 'okno 0,55-0,90'; sat = []
    if len(sel) < 3: sel = [t for t in cand if inw(t, WIN2)]; rule = 'okno rozszerzone 0,50-0,95'
    if len(sel) < 3:
        dist = lambda t: max(max(WIN[0] - a, a - WIN[1], 0) for a in acc[t])
        extra = sorted((t for t in cand if t not in sel), key=lambda t: (dist(t), t))[:max(0, 4 - len(sel))]
        sat = extra; sel = sorted(sel + extra); rule = 'awaryjna: najbliższe oknu do 4 (nasycone)'
    sel = sorted(sel)[:MAX_TASKS]
    jdump(OUT / 'gate_E0.json', dict(accuracy_SEL=acc, selected=sel, rule=rule, saturated=sat, n_selected=len(sel)))
    for t in cand:   # cache SEL dziecka niepotrzebny; rodzica tylko dla wybranych
        if t not in sel: cache_path(PARENT, 'SEL', t).unlink(missing_ok=True)
        cache_path(CHILD, 'SEL', t).unlink(missing_ok=True)
    log('gate: wybrane', sel, rule)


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


def stage_parent_select():
    from atlas import lineage_v5_common as LC
    f = OUT / 'selection_parent.json'
    if f.exists(): return jload(f)
    sel = jload(OUT / 'gate_E0.json')['selected']
    A = {(t, c): M for t in sel for c, M in dla(PARENT, t).items()}
    targets = LC.select_targets(A, N_TARGETS, PER_LAYER)
    layers = sorted({x['l'] for x in targets})
    cols = {l: ucols(PARENT, l) for l in layers}
    cells = LC.parent_partners(targets, A, cols); ff = next(iter(A.values())).shape[1]
    used = {(x['l'], x['n']) for x in targets} | {(z['l'], z['partner']) for z in cells if z['partner'] is not None}
    cal = []
    for l in layers: cal += random_neurons(np.random.default_rng([SEED_CAL, l]), [l], N_CAL, used | set(cal), ff)
    prop = [x['l'] for x in targets]   # §6: warstwa losowana proporcjonalnie do liczby celów w warstwie
    val = random_neurons(np.random.default_rng(SEED_VAL1), prop, N_VAL, used | set(cal), ff)
    out = dict(targets=targets, cells=cells, layers=layers, calib=cal, valid1=val, tasks=sel,
               counts=dict(targets=len(targets), cells=len(cells), cells_CM=sum(z['partner'] is not None for z in cells),
                           neurons_CM=len({(z['l'], z['n']) for z in cells if z['partner'] is not None}),
                           tasks_CM=len({z['task'] for z in cells if z['partner'] is not None}),
                           neurons_CD=len({(z['l'], z['n']) for z in cells if z['cd']}),
                           partners_shared=sum(1 for j in {(z['l'], z['partner']) for z in cells if z['partner'] is not None}
                                               if len({z['n'] for z in cells if (z['l'], z['partner']) == j}) > 1)))
    jdump(f, out); log('selekcja rodzica', out['counts']); return out


def ctrl_jobs(model, P, keys):
    """kalibracyjne (SEL) + walidacyjne (SEL i TEST) — te same indeksy w rodzicu i w dziecku (§6)."""
    J = []
    for t in P['tasks']:
        sel = ([tuple(x) for x in P['calib']] if 'valid1' in keys else []) + [tuple(x) for k in keys for x in P[k]]
        J += [(model, 'SEL', t, sel), (model, 'TEST', t, [tuple(x) for k in keys for x in P[k]])]
    return J


def parent_jobs(P):
    J = []
    for t in P['tasks']:
        tg = [(z['l'], z['n']) for z in P['cells'] if z['task'] == t]
        pr = [(z['l'], z['partner']) for z in P['cells'] if z['task'] == t and z['partner'] is not None]
        J.append((PARENT, 'PRED', t, tg + pr))
    return J + ctrl_jobs(PARENT, P, ['valid1'])


def records(model, st, t, res):
    cls, bl = row_meta(model, st, t)
    return {f'L{l}N{n}': dict(by_class={c: dict(a=cls_mean(v['a'], cls, c), d=cls_mean(v['d'], cls, c)) for c in sorted(set(cls))},
                              d_rows=[float(x) for x in v['d']]) for (l, n), v in sorted(res.items())}


def run_jobs(J, R=None, tag=''):
    R = R or {}
    for m, st, t, ns in J: R.setdefault(st, {}).setdefault(t, {}).update(records(m, st, t, measure(m, st, t, ns, tag=tag)))
    R['meta'] = {st: {t: dict(zip(('cls', 'block'), row_meta(J[0][0], st, t))) for t in R[st]} for st in R if st in ('SEL', 'PRED', 'TEST')}
    return R


def revisions():
    return {m: {f: sha_file(ROOT / 'models' / m / f) for f in ('config.json', 'tokenizer.json', 'model.safetensors')} for m in (PARENT, CHILD)}


def stage_parent():
    P = stage_parent_select(); J = parent_jobs(P)
    for m, st, t, ns in J: PG.plan(*plan_weight(m, st, t, ns))
    est_child(P)
    R = run_jobs(J); R['revisions'] = revisions()
    jdump(OUT / 'parent_records.json', R); log('rodzic gotowy')


def _an():
    import importlib.util
    sp = importlib.util.spec_from_file_location('e0_analyze', HERE / 'analyze.py'); AN = importlib.util.module_from_spec(sp); sp.loader.exec_module(AN); return AN


def stage_valid2():
    """§6: tylko gdy podejście 1 (m=5) nie przeszło w rodzicu lub w dziecku: nowe 60 (ziarno 20261123), oba modele."""
    P = jload(OUT / 'selection_parent.json')
    if 'valid2' not in P:
        used = {(x['l'], x['n']) for x in P['targets']} | {(z['l'], z['partner']) for z in P['cells'] if z['partner'] is not None} | {tuple(x) for x in P['calib']} | {tuple(x) for x in P['valid1']}
        P['valid2'] = random_neurons(np.random.default_rng(SEED_VAL2), [x['l'] for x in P['targets']], N_VAL, used, 4864); jdump(OUT / 'selection_parent.json', P)
    for model, fn in ((PARENT, 'parent_records.json'), (CHILD, 'child_records.json')):
        J = ctrl_jobs(model, P, ['valid2'])
        for m, st, t, ns in J: PG.plan(*plan_weight(m, st, t, ns))
        R = run_jobs(J, jload(OUT / fn)); jdump(OUT / fn, R)
    log('walidacja 2 zmierzona')


# ------------------------------------------------------------------ zamrożenie prognoz
def stage_freeze():
    from atlas.heavy_F_comp import rr
    P = jload(OUT / 'selection_parent.json'); R = jload(OUT / 'parent_records.json')
    ch = [p.name for p in (OUT / 'units').glob(f'{CHILD}__*')]
    assert not ch, ('istnieją jednostki dziecka — zamrożenie po fakcie niedozwolone', ch[:3])
    fp = OUT / 'FROZEN_pred_E0.json'
    if fp.exists(): log('FROZEN_pred_E0.json już istnieje — bez zmian'); return
    cells = []
    for z in P['cells']:
        g = R['PRED'][z['task']][f"L{z['l']}N{z['n']}"]['by_class'][z['cls']]
        e = dict(z, a_pred=g['a'], d_pred=g['d'], r_parent=rr(g))
        if z['partner'] is not None:
            gp = R['PRED'][z['task']][f"L{z['l']}N{z['partner']}"]['by_class'][z['cls']]; e.update(a_partner=gp['a'], d_partner=gp['d'], r_partner=rr(gp))
        cells.append(e)
    pred = dict(cells=cells, targets=P['targets'], selection_sha=sha_file(OUT / 'selection_parent.json'))
    pred['sha256'] = sha_obj(cells); jdump(OUT / 'pred_E0.json', pred)
    jdump(fp, dict(sha256=pred['sha256'], n_cells=len(cells)))
    log('FROZEN_pred_E0', pred['sha256'][:16], len(cells))


def load_frozen():
    pred = jload(OUT / 'pred_E0.json'); fz = jload(OUT / 'FROZEN_pred_E0.json')
    assert sha_obj(pred['cells']) == fz['sha256'] == pred['sha256'], 'pred_E0 != FROZEN_pred_E0'; return pred


# ------------------------------------------------------------------ dziecko (C1 + C2)
def child_select(model, pred, tag):
    from atlas import lineage_v5_common as LC
    f = OUT / f'selection_{tag}.json'
    if f.exists(): return jload(f)
    tasks = sorted({z['task'] for z in pred['cells']})
    A = {(t, c): M for t in tasks for c, M in dla(model, t).items()}
    excl_all = {(x['l'], x['n']) for x in pred['targets']} | {(z['l'], z['partner']) for z in pred['cells'] if z['partner'] is not None}
    cells = []; cols = {}; usedL = {}
    for z in sorted(pred['cells'], key=lambda z: (-abs(z['a']), z['l'], z['n'], z['task'], z['cls'])):
        l, n = z['l'], z['n']; ac = float(A[(z['task'], z['cls'])][l, n]); e = dict(z, a_child_sel=ac)
        e['copy_qualifies'] = bool(abs(ac) >= LC.A_MIN and np.sign(ac) == np.sign(z['a']))
        e['sign_change'] = bool(abs(ac) >= LC.A_MIN and np.sign(ac) != np.sign(z['a']))
        e['child_partners'] = None; e['child_partner_cos'] = None
        if e['copy_qualifies']:
            if l not in cols: cols[l] = ucols(model, l)
            cr = cols[l][:, n] @ cols[l]
            e['child_partners'] = LC.child_partners(A[(z['task'], z['cls'])][l], ac, n, cr, [j for (ll, j) in excl_all if ll == l], used=usedL.setdefault(l, {}))
            if e['child_partners']:
                assert not set(e['child_partners']) & {j for (ll, j) in excl_all if ll == l}; e['child_partner_cos'] = [float(cr[j]) for j in e['child_partners']]
        cells.append(e)
    for l, u in usedL.items(): assert all(len(s) <= LC.PARTNER_MAX_TARGETS for s in u.values())
    out = dict(model=model, cells=cells, frozen_sha=pred['sha256'])
    jdump(f, out); log('C1', tag, dict(copies=sum(z['copy_qualifies'] for z in cells), with_partners=sum(bool(z['child_partners']) for z in cells), sign_change=sum(z['sign_change'] for z in cells)))
    return out


def child_jobs(model, CS):
    J = []
    for t in sorted({z['task'] for z in CS['cells']}):
        cp = [(z['l'], j) for z in CS['cells'] if z['task'] == t and z['child_partners'] for j in z['child_partners']]
        co = [(z['l'], z['n']) for z in CS['cells'] if z['task'] == t and z['copy_qualifies']]
        J += [(model, 'PRED', t, cp), (model, 'TEST', t, co)]
    return J


def est_child(P):
    """Szacunek planu dziecka i tożsamości (przed C1) do ETA: kopie ~ cele, partnerzy ~ 3x, kontrole jak u rodzica."""
    for t in P['tasks']:
        c = [z for z in P['cells'] if z['task'] == t]; Pn = len(task_rows(PARENT, t, 'PRED'))
        PG.plan(sum(Pn * 4 * max(24 - z['l'], 1) for z in c), 0)
        PG.plan(sum(Pn * 2 * max(24 - z['l'], 1) for z in c), 0)
        for m, st, tt, ns in ctrl_jobs(CHILD, P, ['valid1']):
            if tt == t: PG.plan(plan_weight(PARENT, st, t, ns)[0], 0)


def stage_identity():
    """Kontrola 1a (parytet: „dziecko” = rodzic, te same bloki PRED) i 1b (cele rodzica na TEST)."""
    load_frozen(); P = jload(OUT / 'selection_parent.json'); J = []
    for t in P['tasks']:
        tg = sorted({(z['l'], z['n']) for z in P['cells'] if z['task'] == t})
        J += [(PARENT, 'PRED', t, tg), (PARENT, 'TEST', t, tg)]
    R = run_jobs(J, tag='ID'); jdump(OUT / 'identity_records.json', R); log('tożsamość gotowa')


def stage_child():
    pred = load_frozen(); P = jload(OUT / 'selection_parent.json')
    CS = child_select(CHILD, pred, 'child'); J = child_jobs(CHILD, CS) + ctrl_jobs(CHILD, P, ['valid1'])
    if PG.N == 0:
        for m, st, t, ns in J: PG.plan(*plan_weight(m, st, t, ns))
    R = run_jobs(J); R['revisions'] = revisions(); jdump(OUT / 'child_records.json', R); log('dziecko gotowe')


# ------------------------------------------------------------------ kontrole 2, 3 + parytet
def stage_checks():
    import torch
    P = jload(OUT / 'selection_parent.json'); t = P['tasks'][0]; rows = task_rows(PARENT, t, 'PRED')
    D = dla(PARENT, t); mx = np.max(np.stack([np.abs(v) for v in D.values()]), 0)   # §5.3: max |a| na SEL w L4,9,14,19,23
    tg = [(l, int(np.argmax(mx[l]))) for l in (4, 9, 14, 19, 23)]; out = dict(task=t, neurons=[f'L{l}N{n}' for l, n in tg])
    # 2. atrapa: czynnik 0 (aktywacja zastąpiona tą samą wartością)
    dm = measure(PARENT, 'PRED', t, tg, factor=0.0, tag='DUMMY')
    out['dummy_max_abs_d'] = float(max(np.abs(v['d']).max() for v in dm.values())); out['dummy_max_abs_a'] = float(max(np.abs(v['a']).max() for v in dm.values()))
    out['dummy_pass'] = bool(out['dummy_max_abs_d'] <= 1e-5 and out['dummy_max_abs_a'] <= 1e-5)
    mine = measure(PARENT, 'PRED', t, tg)
    # 3. referencja HF fp32 (pełny model)
    while not DRY and free_gb() < 3.0:
        guard(); log('referencja HF czeka na >= 3 GiB'); time.sleep(60)
    if free_gb() < 3.0: out['hf_ref'] = f'POMINIĘTE: wolne {free_gb():.1f} GiB < 3'; log(out['hf_ref'])
    else:
        from transformers import AutoModelForCausalLM
        M = AutoModelForCausalLM.from_pretrained(ROOT / 'models' / PARENT, torch_dtype=torch.float32, attn_implementation='eager').eval()
        g = M.model.norm.weight.detach(); eps = M.config.rms_norm_eps; st = {}
        def fin_hook(m, a): st['h'] = a[0][:, -1].detach().clone()
        M.model.norm.register_forward_pre_hook(fin_hook)
        def run(l=None, n=None):
            hs = []
            if l is not None:
                def pre(m, a):
                    h = a[0].clone(); st['act'] = float(0); st['act_v'] = h[:, -1, n].clone(); h[:, -1, n] = 0; return (h,)
                hs.append(M.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre))
            m_ = []; hf = []; av = []
            with torch.inference_mode():
                for r in rows:
                    lo = M(torch.tensor([r['ids']])).logits[0, -1]; m_.append(float(lo[r['pos_id']] - lo[r['neg_id']])); hf.append(st['h'][0])
                    if l is not None: av.append(float(st['act_v'][0]))
            for h in hs: h.remove()
            return np.array(m_), torch.stack(hf), np.array(av)
        mb, hb, _ = run(); E = M.get_output_embeddings().weight.detach()
        du = torch.stack([E[r['pos_id']] - E[r['neg_id']] for r in rows]); rs = torch.rsqrt(hb.pow(2).mean(-1) + eps)
        diffs = []
        for l, n in tg:
            ma, _, av = run(l, n); col = M.model.layers[l].mlp.down_proj.weight.detach()[:, n]
            a_ref = -(torch.tensor(av)[:, None] * col[None] * g[None] * du).sum(-1) * rs
            diffs.append(dict(neuron=f'L{l}N{n}', max_abs_d=float(np.abs((ma - mb) - mine[(l, n)]['d']).max()), max_abs_a=float(np.abs(a_ref.numpy() - mine[(l, n)]['a']).max())))
        out['hf_ref'] = diffs; out['hf_ref_max'] = max(max(x['max_abs_d'], x['max_abs_a']) for x in diffs); out['hf_ref_pass'] = bool(out['hf_ref_max'] <= 1e-4)
        del M
    # parytet z istniejącym potokiem atlas.stream_atlas.Streamer (pełna sekwencja, zerowanie na ostatnim tokenie)
    from atlas import stream_atlas as SA
    S2 = SA.Streamer(ROOT / 'models' / PARENT)
    out['stream_atlas_parity'] = parity_stream_atlas(S2, rows, tg, mine)
    jdump(OUT / 'checks.json', out); log('checks', {k: v for k, v in out.items() if k not in ('hf_ref',)})


def parity_stream_atlas(S2, rows, tg, mine):
    """d z istniejącego Streamera stream_atlas (warstwa po warstwie, wszystkie warianty w jednym batchu, S2.zero) vs d z DP."""
    import torch
    by = {}
    for i, r in enumerate(rows): by.setdefault(len(r['ids']), []).append(i)
    V = len(tg); res = np.zeros((V, len(rows))); base = np.zeros(len(rows))
    with torch.inference_mode():
        H = {T: torch.cat([S2.emb(torch.tensor([rows[i]['ids'] for i in idx]))] * (V + 1), 0) for T, idx in by.items()}
        for l in range(S2.L):
            S2.layer.load_state_dict(S2.W.layer_sd(l), strict=False); S2.cur = l
            for T, idx in by.items():
                P = len(idx); S2.zero = [(slice((j + 1) * P, (j + 2) * P), {tl: [tn]}) for j, (tl, tn) in enumerate(tg)]
                H[T] = S2.step(H[T]); S2.zero = []
        for T, idx in by.items():
            P = len(idx); h = S2.norm(H[T][:, -1]); lo = h @ S2.head.T
            for j in range(V + 1):
                m = np.array([float(lo[j * P + k, rows[i]['pos_id']] - lo[j * P + k, rows[i]['neg_id']]) for k, i in enumerate(idx)])
                if j == 0: base[idx] = m
                else: res[j - 1, idx] = m
    out = []
    for j, (l, n) in enumerate(tg): out.append(dict(neuron=f'L{l}N{n}', max_abs_d=float(np.abs((res[j] - base) - mine[(l, n)]['d']).max())))
    mx = max(x['max_abs_d'] for x in out)
    return dict(per_neuron=out, max_abs_d=mx, tol=1e-3, pass_=bool(mx <= 1e-3))


# ------------------------------------------------------------------ main
CODE_FILES = ('run.py', 'analyze.py', 'waiter_e0.py', 'mini_model_check.py', '../../atlas/lineage_v5_common.py')


def check_code():
    """Bieg właściwy (nie DRY) tylko z kodem zgodnym z FROZEN_code.json (drugie zamrożenie); E0_ALLOW_UNFROZEN=1 tylko testy."""
    if DRY or os.environ.get('E0_ALLOW_UNFROZEN') == '1': return
    F = HERE / 'FROZEN_code.json'
    if not F.exists(): raise SystemExit('brak FROZEN_code.json — bieg właściwy niedozwolony')
    for f, h in jload(F)['files'].items(): assert sha_file(HERE / f) == h, ('plik kodu != FROZEN_code', f)


def main(stage):
    check_code(); lowprio(); log('start', stage, 'DRY' if DRY else '', 'threads', THREADS, 'pid', os.getpid())
    if stage in ('tasks', 'all') and not (OUT / 'tasks_E0.json').exists(): stage_tasks()
    if stage in ('gate', 'all') and not (OUT / 'gate_E0.json').exists(): stage_gate()
    if stage in ('parent', 'all'): stage_parent()
    if stage in ('freeze', 'all'): stage_freeze()
    if stage in ('checks', 'all'): stage_checks()
    if stage in ('identity', 'all'): stage_identity()
    if stage in ('child', 'all'): stage_child()
    if stage == 'valid2' or (stage == 'all' and _an().need_valid2(OUT)): stage_valid2()
    if stage == 'all':
        import subprocess
        rc = subprocess.call([sys.executable, str(HERE / 'analyze.py'), str(OUT)]); assert rc == 0, f'analyze rc={rc}'
    log('koniec', stage, f'{(time.time() - T0) / 60:.1f} min')


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    try: main(st)
    except Stop as e: log('zatrzymane:', e, '(jednostki zapisane; wznowienie tą samą komendą)'); sys.exit(4)
