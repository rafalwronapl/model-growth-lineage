"""Prospective test "old copy vs width twin" (Qwen2.5-14B -> Qwen2.5-32B) -- PREDICTION ONLY, 0 forward passes.
Protocol: analysis/twin_vs_old_prospective_20261118/PREREG.md (read it first; thresholds live there and in RULES below).

Modes (each writes into this directory; nothing is ever run on a model):
  python analysis/twin_vs_old_prospective_20261118/predict.py            -> candidates.json (pairs, cached cos, cost estimate)
  ... predict.py --weights   reads safetensors slices of 14B/32B (gate rows, down columns; layers 54-63 of 32B only) to fill
                             missing cos and to pick cos-matched fake twins (seed 20261118). No forward, no .pt.
  ... predict.py --rows      loads ONLY the 32B tokenizer, reconstructs every row used by the 14B/32B v3 atlases and Test I
                             (digests checked against the stored ones), and selects FRESH rows (text-disjoint, see PREREG §2).
  ... predict.py --freeze    requires --weights and --rows outputs; writes prediction.json + prediction.sha256 (never overwritten).
Run --weights/--rows at low priority and only when no other heavy job is on the machine (I/O ~3 GB for the down matrices).
"""
import sys, os, json, hashlib, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get('TWIN_OUT') or Path(__file__).resolve().parent)  # TWIN_OUT=<tmp> for dry runs
A = ROOT / 'analysis' / 'atlas'
SRC = {  # parent screens (Qwen2.5-14B), all confirmed entries are candidates
    'stream_v2': A / 'stream_atlas' / 'Qwen2.5-14B.json',
    'stream_v3': A / 'stream_atlas' / 'Qwen2.5-14B_v3.json',
    'atlasI': A / 'heavy_1110' / 'I' / 'Qwen2.5-14B_atlasI.json',
}
CHILD_ATLAS = [A / 'stream_atlas' / 'Qwen2.5-32B_v3.json', A / 'heavy_1110' / 'I' / 'Qwen2.5-32B_atlasI.json']
TEST_I_PRED = A / 'heavy_1110' / 'I' / 'prediction.json'
FF_PARENT, FF_CHILD, N_LAYERS_CHILD = 13824, 27648, 64
SEED = 20261118
N_FAKE = 3          # fake twins per pair, matched on the PREDICTOR measure (gate cos), round 2 (M2)
FAKE_TOL = 0.05     # |cos_gate(parent,fake) - cos_gate(parent,twin)|; if < N_FAKE inside -> the N_FAKE nearest, labelled 'nearest_similar'
MIN_ROWS, MIN_BLOCKS = 24, 5            # evaluable cell, multi-row-per-block tasks
MIN_ROWS_1PB, MIN_BLOCKS_1PB = 15, 10   # tasks with one row per block (pronoun_so, reflexive): round 2 (B2a)
# round 2 (H1): twins already ablated in Qwen2.5-32B anywhere in the program (from the Fable review table + automatic check)
TWIN_PRIOR_ABLATION = {
    'reflexive|L40N4937': 'atlas 32B v2/v3, decomp_pron, T5, M3', 'reflexive|L46N3194': 'decomp_pron, T5, M3',
    'reflexive|L41N3998': 'A3 decomp_copy_reflexive (control)', 'yesno|L43N10074': 'atlas 32B v2/v3, A3 (control)',
    'yesno|L45N2127': 'A3 decomp_copy_yesno (control)', 'sva_was|L44N11620': 'atlas 32B v2',
    'pronoun_so|L40N1814': 'Test I (gender_noun_pronoun), E2/L5, E3v2', 'pronoun_so|L47N8413': 'Test I (gender_noun_pronoun), E3v2',
}
RULES = dict(
    predictor=('PRIMARY (round 2, B3): one-sided permutation Spearman rho(dgate, u), dgate = cos_gate_twin - cos_gate_old, u = twin share; '
               'sign classification (dgate>0; and dgate>-0.07) and AUC DESCRIPTIVE only; cos_down = secondary. Round 3 (R2-H1): '
               'GATE_PREDICTS_SHARE additionally needs rho>=0.40 within group A (n_u>=8); all-19 passes but A fails -> REPLICATES_TEST_I_ONLY; '
               'A n_u<8 -> A_UNDERPOWERED'),
    variants_per_pair=['old', 'twin', 'both(old+twin)', 'fake1', 'fake2', 'fake3'],
    per_task_extra=['baseline (no ablation)'],
    parent_side='14B: ablation of the parent neuron on the same fresh rows (1 variant per pair) for the additivity ratio Q',
)
# cost model (from run logs, user-confirmed range): one 32B variant ablated at layer 0 over the cell's rows = 4.5-6 min;
# with the residual cached at the ablation layer only layers L..63 are recomputed -> t(L) = t0 * (64-L)/64.
T0_MIN = (4.5, 6.0)


def lay(s):
    l, n = s[1:].split('N'); return int(l), int(n)


def child_layer(l):  # copy_fate map '0-15:0;16-31:0,16;32-47:16' -- confirmed parents are all in L>=32
    assert l >= 32, l; return l + 16


def candidates():
    seen = {}
    for src, f in SRC.items():
        d = json.load(open(f, encoding='utf-8'))
        for k, v in d['results'].items():
            if not v.get('confirmed'): continue
            t, neu, _ = k.split('|'); key = (t, neu)
            # prefer v3 / atlas I values over the legacy v2 battery; keep all sources
            if key in seen:
                seen[key]['sources'].append(src)
                if src != 'stream_v2': seen[key]['parent_effect'] = v['effect']; seen[key]['by_class'] = v.get('by_class')
                continue
            seen[key] = dict(task=t, parent=neu, parent_effect=v['effect'], sources=[src], by_class=v.get('by_class'))
    child_keys = set()
    for f in CHILD_ATLAS:
        child_keys |= {k.split('|')[0] + '|' + k.split('|')[1] for k in json.load(open(f, encoding='utf-8'))['results']}
    P = json.load(open(TEST_I_PRED, encoding='utf-8'))
    wcache = {(p['parent'], p['slot']): p['weights'] for p in P['predictions'] + P['secondary']}  # weights depend on the neuron only
    out = []
    for (t, neu), c in sorted(seen.items()):
        l, n = lay(neu); cl = child_layer(l)
        old, tw = f'L{cl}N{n}', f'L{cl}N{n + FF_PARENT}'
        wo, wt = wcache.get((neu, 'old')), wcache.get((neu, 'twin'))
        if c.get('by_class'):
            ec = eval_cls(c)
            if ec: c['parent_effect_eval'] = c['by_class'][ec]
        c.update(child_layer=cl, old=old, twin=tw, sign=1 if c.get('parent_effect_eval', c['parent_effect']) > 0 else -1,
                 group='A_prospective' if 'atlasI' not in c['sources'] else 'B_twin_seen_in_TestI',
                 old_seen_in_child_atlas=f'{t}|{old}' in child_keys, twin_seen_in_child_atlas=f'{t}|{tw}' in child_keys,
                 twin_prior_ablation=TWIN_PRIOR_ABLATION.get(f'{t}|{neu}') or ('Test I secondary' if 'atlasI' in c['sources'] else
                                     ('child atlas' if f'{t}|{tw}' in child_keys else None)),
                 eval_cls=eval_cls(c),
                 cos=dict(old_down=wo['down']['cos'] if wo else None, old_gate=wo['gate']['cos'] if wo else None,
                          twin_down=wt['down']['cos'] if wt else None, twin_gate=wt['gate']['cos'] if wt else None))
        c['stratum'] = 'clean' if c['twin_prior_ablation'] is None else 'twin_seen'
        out.append(c)
    return out


def eval_cls(c):
    """Round 2 (H2), frozen: if the parent's per-class effects (atlas by_class) have opposite signs, or one class has >= 2x the |effect|
    of the other, evaluate on the dominant class only (largest |effect|), sign = sign of that class effect; else all rows, class-balanced mean."""
    bc = c.get('by_class') or {}
    if len(bc) < 2: return None
    (k1, v1), (k2, v2) = sorted(bc.items(), key=lambda kv: -abs(kv[1]))[:2]
    if v1 * v2 < 0 or abs(v1) >= 2 * abs(v2): return k1
    return None


def predict_slot(c):
    k = c['cos']
    if None in k.values(): return None, None
    d = k['twin_gate'] - k['old_gate']
    return ('TWIN' if d > 0 else 'OLD'), d


def cost(cands):
    """Round 2 (M1): heavy_I_test.ablate computes the base once up to L0 = lowest ablation layer of the run and runs EVERY variant from L0.
    Here L0 = min child layer (54) -> each variant costs (64-L0)/64 of a full pass, plus one base pass per task.
    Cross-check: Test I measured 259 variants x 384 rows in 10 070 s at L0=54."""
    if any('evaluable' in c for c in cands): cands = [c for c in cands if c.get('evaluable')]   # run only evaluable pairs
    L0 = min(c['child_layer'] for c in cands); frac = (N_LAYERS_CHILD - L0) / N_LAYERS_CHILD
    tasks = {c['task'] for c in cands}
    nvar = len(RULES['variants_per_pair']) * len(cands)
    v_eq = nvar * frac + len(tasks)
    return dict(n_variants_32B=nvar, L0=L0, layer0_equivalent_variants=round(v_eq, 1),
                hours=[round(v_eq * t / 60, 2) for t in T0_MIN], parent_14B_variants=len(cands) + len(tasks),
                testI_crosscheck_s_per_variant_384rows=round(10070 / 259, 1),
                note='t0 = 4.5-6 min per full-depth variant (lab logs); 14B side extra (<1 h); evaluable tasks only would be cheaper')


def weights_mode(cands):
    import numpy as np, torch
    from safetensors import safe_open
    def index(path):
        m = {}
        for f in sorted(Path(path).glob('*.safetensors')):
            with safe_open(str(f), 'pt') as h:
                for k in h.keys(): m[k] = f
        return m
    P14, P32 = ROOT / 'models' / 'Qwen2.5-14B', ROOT / 'models' / 'Qwen2.5-32B'
    I14, I32 = index(P14), index(P32)
    def get(I, k):
        with safe_open(str(I[k]), 'pt') as h: return h.get_tensor(k).float()
    def cos(a, b): return float((a @ b) / (a.norm() * b.norm() + 1e-12))
    rng = np.random.default_rng(SEED)
    child_cands = {}
    for f in CHILD_ATLAS:
        for t, lst in json.load(open(f, encoding='utf-8'))['candidates'].items():
            for _, neu, _ in lst:
                l, n = lay(neu); child_cands.setdefault((t, l), set()).add(n)
    all_twins = {}
    for c in cands: all_twins.setdefault(c['child_layer'], set()).add(int(c['twin'].split('N')[1]))
    by_pl = {}
    for c in cands: by_pl.setdefault((lay(c['parent'])[0], c['child_layer']), []).append(c)
    for (pl, cl), cs in sorted(by_pl.items()):
        Gp, Dp = get(I14, f'model.layers.{pl}.mlp.gate_proj.weight'), get(I14, f'model.layers.{pl}.mlp.down_proj.weight')
        Gc, Dc = get(I32, f'model.layers.{cl}.mlp.gate_proj.weight'), get(I32, f'model.layers.{cl}.mlp.down_proj.weight')
        newhalf = torch.arange(FF_PARENT, FF_CHILD)
        for c in cs:
            n = lay(c['parent'])[1]; tw = n + FF_PARENT
            k = c['cos']; gp, dp = Gp[n], Dp[:, n]
            k_w = dict(old_down=cos(dp, Dc[:, n]), old_gate=cos(gp, Gc[n]), twin_down=cos(dp, Dc[:, tw]), twin_gate=cos(gp, Gc[tw]))
            c['cos_recomputed'] = k_w
            for kk, vv in k_w.items():
                if k[kk] is None: k[kk] = vv
            cg = (Gc[newhalf] @ gp) / (Gc[newhalf].norm(dim=1) * gp.norm() + 1e-12)
            cd = (Dc[:, newhalf].T @ dp) / (Dc[:, newhalf].norm(dim=0) * dp.norm() + 1e-12)
            excl = all_twins[cl] | child_cands.get((c['task'], cl), set()) | {n}
            gap = (cg - k_w['twin_gate']).abs()
            pool = [int(newhalf[i]) for i in torch.nonzero(gap <= FAKE_TOL).flatten().tolist() if int(newhalf[i]) not in excl]
            if len(pool) >= N_FAKE: pick = sorted(rng.choice(pool, N_FAKE, replace=False).tolist()); mode = 'matched_gate_cos'
            else:
                pick = [int(newhalf[i]) for i in torch.argsort(gap).tolist() if int(newhalf[i]) not in excl][:N_FAKE]; mode = 'nearest_similar'
            c['fakes'] = [dict(child=f'L{cl}N{i}', cos_gate=float(cg[i - FF_PARENT]), cos_down=float(cd[i - FF_PARENT]),
                               gate_gap=float(gap[i - FF_PARENT])) for i in pick]
            c['fake_pool_size'] = len(pool); c['fake_mode'] = mode
        del Gp, Dp, Gc, Dc


def rows_mode(cands):
    """Fresh rows = v3-battery rows of the candidate's task whose text was NOT used by any Qwen2.5 14B/32B v3 atlas, Test I,
    or the legacy v2 battery; for pronoun_so/reflexive additionally prefer blocks never used (v3 has 30 unused blocks each)."""
    import numpy as np
    from transformers import AutoTokenizer
    from atlas import tasks as T, stream_atlas as SA, heavy_I_common as IC
    from atlas.stream_redundancy import Shim
    sh = Shim(AutoTokenizer.from_pretrained(ROOT / 'models' / 'Qwen2.5-32B'))
    used = {e['text'] for e in T.generate()}  # whole legacy v2 battery excluded (conservative)
    saved = dict(SA.CONTRAST)          # round 2 (B1): IC.rows overwrites the global SA.CONTRAST
    try: fit, test, _ = IC.rows(sh)
    finally: SA.CONTRAST = saved
    used |= {r['text'] for r in SA.attractor_rows(sh, 2)}   # round 2 (H3): legacy v2 attractor pool
    assert IC.rows_digest(fit, test) == json.load(open(TEST_I_PRED, encoding='utf-8'))['rows']['digest'], 'Test I rows mismatch'
    used |= {r['text'] for r in fit + test}
    rr = [r for r in T.build(sh, max_per_task=96, tasks=[t for t in SA.CONTRAST if t != 'attractor'], version=3)]
    att = SA.attractor_rows(sh, 3); sp = T.split_v3(att)
    for r in att: r['split'] = sp[('attractor', r['block'])]
    rr += att
    for r in rr: r['ids'] = sh.ids([r['text']])[0]
    f2, t2, info = SA.select_rows(rr, 48, np.random.default_rng(11), 'hash', 3)
    ref = json.load(open(SRC['stream_v3'], encoding='utf-8'))['split_info']
    key = lambda v: (v['n_fit'], v['n_test'], sorted(v.get('fit_blocks', [])), sorted(v.get('test_blocks', [])))
    assert {t: key(v) for t, v in info.items()} == {t: key(v) for t, v in ref.items()}, 'stream v3 rows mismatch'
    used |= {r['text'] for r in f2 + t2}
    used_blocks = {}
    for f in [SRC['stream_v3'], SRC['atlasI']] + CHILD_ATLAS:
        for t, v in json.load(open(f, encoding='utf-8'))['split_info'].items():
            used_blocks.setdefault(t, set()).update(v.get('fit_blocks', []) + v.get('test_blocks', []) + v.get('shared_blocks', []))
    gen = [dict(r) for r in T.build(sh, max_per_task=10**6, tasks=sorted({c['task'] for c in cands} - {'attractor'}), version=3)] + att
    rng = np.random.default_rng(SEED); res = {}
    for t in sorted({c['task'] for c in cands}):
        pool = [r for r in gen if r['task'] == t and r['text'] not in used]
        newb = [r for r in pool if r['block'] not in used_blocks.get(t, set())]
        src = newb if len({r['block'] for r in newb}) >= 10 else pool
        # block-balanced pick of up to 64 rows (round robin over blocks in seeded order)
        bl = {}
        for r in src: bl.setdefault(r['block'], []).append(r)
        order = sorted(bl); rng.shuffle(order); pick = []
        for i in range(max((len(v) for v in bl.values()), default=0)):
            for b in order:
                if i < len(bl[b]): pick.append(bl[b][i])
            if len(pick) >= 64: break
        pick = pick[:64]
        nb = len({r['block'] for r in pick}); one_pb = nb == len(pick)
        ok = (len(pick) >= MIN_ROWS_1PB and nb >= MIN_BLOCKS_1PB) if one_pb else (len(pick) >= MIN_ROWS and nb >= MIN_BLOCKS)
        res[t] = dict(n_rows=len(pick), n_blocks=nb, one_row_per_block=one_pb, evaluable=ok, new_blocks=src is newb,
                      classes=sorted({r['cls'] for r in pick}), texts=[r['text'] for r in pick],
                      blocks=[r['block'] for r in pick], cls=[r['cls'] for r in pick])
    json.dump(res, open(OUT / 'fresh_rows.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return res


def main():
    cands = candidates()
    if '--weights' in sys.argv:
        try: os.nice(10)
        except Exception: pass
        weights_mode(cands)
    for c in cands:
        c['predicted_carrier'], c['dgate'] = predict_slot(c)
        c['ddown'] = None if None in c['cos'].values() else c['cos']['twin_down'] - c['cos']['old_down']
        c['predicted_carrier_secondary_down'] = None if c['ddown'] is None else ('TWIN' if c['ddown'] > 0 else 'OLD')
    rows = rows_mode(cands) if '--rows' in sys.argv else None
    if rows is not None:
        for c in cands:
            r = rows[c['task']]
            if c['eval_cls']:   # H2: evaluability on the rows of the evaluation class only
                ix = [i for i, k in enumerate(r['cls']) if k == c['eval_cls']]; nb = len({r['blocks'][i] for i in ix})
                one_pb = nb == len(ix)
                c['evaluable'] = (len(ix) >= MIN_ROWS_1PB and nb >= MIN_BLOCKS_1PB) if one_pb else (len(ix) >= MIN_ROWS and nb >= MIN_BLOCKS)
                c['eval_rows'] = len(ix)
            else: c['evaluable'] = r['evaluable']; c['eval_rows'] = r['n_rows']
    ev = [c for c in cands if c.get('evaluable')]
    summ = dict(n_pairs=len(cands), n_evaluable=len(ev) if rows else None,
                n_evaluable_clean=sum(c['stratum'] == 'clean' for c in ev) if rows else None,
                n_clean=sum(c['stratum'] == 'clean' for c in cands),
                evaluable_by_task={t: sum(c['task'] == t for c in ev) for t in sorted({c['task'] for c in ev})} if rows else None,
                fresh_rows={t: {k: v for k, v in r.items() if k not in ('texts', 'blocks', 'cls')} for t, r in rows.items()} if rows else None, n_A=sum(c['group'] == 'A_prospective' for c in cands),
                n_B=sum(c['group'] != 'A_prospective' for c in cands),
                twin_already_ablated_in_child_atlas=[c['task'] + '|' + c['twin'] for c in cands if c['twin_seen_in_child_atlas']],
                n_with_cached_cos=sum(c['predicted_carrier'] is not None for c in cands),
                cached_predictions={c['task'] + '|' + c['parent']: c['predicted_carrier'] for c in cands if c['predicted_carrier']},
                cost=None, rules=RULES)
    summ['cost'] = cost(cands)
    doc = dict(summary=summ, pairs=cands)
    if '--freeze' in sys.argv:
        assert '--weights' in sys.argv and rows is not None and all(c['predicted_carrier'] for c in cands), 'freeze needs --weights --rows'
        f = OUT / 'prediction.json'; assert not f.exists(), 'prediction.json exists -- never overwritten'
        doc['fresh_rows_sha256'] = hashlib.sha256((OUT / 'fresh_rows.json').read_bytes()).hexdigest()
        s = json.dumps(doc, sort_keys=True, ensure_ascii=False, default=str)
        f.write_text(s, encoding='utf-8'); (OUT / 'prediction.sha256').write_text(hashlib.sha256(s.encode()).hexdigest())
    else:
        json.dump(doc, open(OUT / 'candidates.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
