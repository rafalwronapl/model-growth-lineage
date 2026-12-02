"""Aneksy EKSPLORACYJNE E0 (A1 znak z DLA dziecka, A2 blok dup wzgledem szumu, A3 wykonalnosc) do biegu starych par
Qwen2.5-14B->32B (analysis/atlas_transfer_prospective_old_20261119). Definicje: ANEKS.md (zamrozone przed analyze.py).

Uzycie:
  python annex_explo.py --selftest              # dane syntetyczne
  python annex_explo.py --feasibility Qwen2.5   # A3: tylko pliki rodzica (pred_*), dozwolone przed koncem biegu
  python annex_explo.py Qwen2.5                 # A1+A2+A3 PO biegu: wymaga child_Qwen2.5_N.json -> WYNIK_annex_Qwen2.5.json
Bez forwardow, bez modeli. Nie modyfikuje plikow biegu.
"""
import sys, json, math, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / 'atlas_transfer_prospective_old_20261119'
REDUCED_TASKS = ['sva_that', 'animal_sound', 'add1', 'copy_seq']   # = analyze.REDUCED_TASKS
TH, MULT = 0.25, 10                                                 # = analyze.TH/MULT (tylko do statusu potwierdzenia)
A1_MIN_DISC = 10; A1_ALPHA = 0.05
A2_K_PRIMARY, A2_K_SECOND = 5.0, 3.0; A2_MIN_N = 15; A2_RATE = 0.8; A2_LO = 0.5


# ------------------------------------------------------------------ narzedzia
def confirmed(rec):   # kopia analyze.confirmed (analyze.py nie jest importowany, by nie dotykac zamrozonego kodu)
    e = rec['effect']; c = rec['ctrl_max']; bc = rec.get('by_class') or {}
    g = abs(e) >= TH and abs(e) >= MULT * c and rec.get('sign_agree', 0) >= 0.8
    k = bool(bc) and max(abs(v) for v in bc.values()) >= max(TH, MULT * c)
    return bool(g or k)

def wilson(k, n, z=1.959963984540054):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def prop(k, n): return dict(k=k, n=n, rate=(k / n if n else None), wilson95=wilson(k, n))

def binom_upper(k, n):  # P(X>=k), X~Bin(n,1/2)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else None

def mcnemar(b, c):
    """b = rodowod trafia, DLA dziecka nie; c = odwrotnie. Dokladny: jednostronne p (b>c), (c>b), dwustronne."""
    n = b + c
    if n == 0: return dict(b=b, c=c, n_disc=0, p_lineage_better=None, p_dla_better=None, p_two=None)
    pb = binom_upper(b, n); pc = binom_upper(c, n)
    return dict(b=b, c=c, n_disc=n, p_lineage_better=pb, p_dla_better=pc, p_two=min(1.0, 2 * min(pb, pc)))

def sgn(x): return 0 if x is None or x == 0 else (1 if x > 0 else -1)

def parse(name):
    l, n = name[1:].split('N'); return int(l), int(n)

def med(v):
    v = sorted(x for x in v if x is not None)
    if not v: return None
    m = len(v) // 2; return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2

def main_eff(u, rec):
    if rec is None: return None
    k = u.get('eval_cls')
    if not k: return rec['effect']
    return (rec.get('by_class') or {}).get(k)

def child_noise(u, random_recs):
    """Szum dziecka ta sama statystyka co eff_main (analogicznie do parent_noise, H5): max po losowych neuronach zadania
    |efekt w eval_cls| (eval_cls=None -> |efekt ogolny|)."""
    rs = [r for r in random_recs if r['task'] == u['task']]
    vals = [abs(v) for v in (main_eff(u, r) for r in rs) if v is not None]
    return max(vals) if vals else None

def ratio(x, noise):
    if x is None or noise is None: return None
    return abs(x) / noise if noise > 0 else math.inf


# ------------------------------------------------------------------ A3 wykonalnosc (tylko rodzic)
def feasibility(units_N, units_D, task_set='FULL'):
    if task_set == 'REDUCED':
        units_N = [u for u in units_N if u['task'] in REDUCED_TASKS]; units_D = [u for u in units_D if u['task'] in REDUCED_TASKS]
    pos = [u for u in units_N if u['parent_confirmed']]
    above3 = [u for u in units_N if abs(u['eff_main']) >= 3 * u['parent_noise']]
    by = {}
    for u in above3: by.setdefault(u['task'], []).append(u)
    l3_ub = sum(len(v) for v in by.values() if len(v) >= 4)
    base = [u for u in above3 if abs(u['eff_main']) >= 0.1]
    sing = [u for u in base if not u['dup_layer']]
    dupg = [u for u in units_N if u['dup_layer']] + list(units_D)
    def row(name, n, need, note, upper=True):
        return dict(arm=name, n_available=n, n_required=need, feasible=(None if n is None else n >= need), n_is_upper_bound=upper, note=note)
    r = [
        row('H-N1 (|C| atlasu dziecka)', None, 8, '|C| znane dopiero z atlasu dziecka; rodzic nie ogranicza', upper=False),
        row('H-N1 info: |A| potwierdzonych rodzica', sum(u['parent_confirmed'] for u in units_N if u['stratum'] == 'A'), 0, 'opisowo (P)', upper=False),
        row('H-N1r info: |A| potwierdzonych odpornie', sum(bool(u.get('parent_confirmed_robust')) for u in units_N if u['stratum'] == 'A'), 0, 'opisowo', upper=False),
        row('L1 znak', len(pos), 10, 'potwierdzeni rodzica A∪S; gorna granica (brak klasy u dziecka odpada)'),
        row('L2 PPV', len(pos), 8, 'potwierdzeni rodzica A∪S', upper=False),
        row('L3 stopniowanie', l3_ub, 20, '|eff_main|>=3·noise w zadaniach z >=4; gorna granica (filtr zgodnego znaku u dziecka)'),
        row('L4 bliźniak: z bliźniakiem', sum(u['has_twin'] for u in sing), 10, 'warstwy pojedyncze, base'),
        row('L4 bliźniak: bez bliźniaka', sum(not u['has_twin'] for u in sing), 10, 'Qwen2.5: kazdy n ma bliźniaka -> 0 z konstrukcji'),
        row('L5 joint', sum(u['dup_layer'] for u in base), 10, 'gorna granica (pary niezerowe)'),
        row('D-L2 (aneks DUP)', sum(u['parent_confirmed'] for u in dupg), 8, 'grupa dup A∪S∪D', upper=False),
        row('D-L1 (aneks DUP)', sum(u['parent_confirmed'] for u in dupg), 10, 'grupa dup; gorna granica'),
        row('H-R1/H-R2 (ramie R)', 0 if not (RUN / 'pred_Qwen2.5_R.json').exists() else None, 5, 'brak pred_Qwen2.5_R.json -> ramie R niewykonane w tym biegu', upper=False),
        row('A1 (rodowod vs DLA dziecka), P1', len(pos) + sum(u['parent_confirmed'] for u in units_D), A1_MIN_DISC,
            'n jednostek; werdykt wymaga >=10 PAR NIEZGODNYCH (zwykle << n) -> realnie NIEROZSTRZYGNIETE gdy oba ~0,9'),
        row('A2 dup >=5x szumu rodzica', sum(abs(u['eff_main']) >= A2_K_PRIMARY * u['parent_noise'] for u in dupg), A2_MIN_N, 'gorna granica (zero u dziecka odpada)'),
        row('A2 dup >=3x szumu rodzica', sum(abs(u['eff_main']) >= A2_K_SECOND * u['parent_noise'] for u in dupg), A2_MIN_N, 'wtorne'),
    ]
    for x in r:
        if x['n_available'] is None: x['feasible'] = None
    per_task = {t: dict(n_units=sum(u['task'] == t for u in units_N), parent_confirmed=sum(u['parent_confirmed'] for u in units_N if u['task'] == t),
                        dup_units=sum(u['task'] == t for u in dupg),
                        dup_ge5x=sum(abs(u['eff_main']) >= 5 * u['parent_noise'] for u in dupg if u['task'] == t))
                for t in sorted({u['task'] for u in units_N})}
    return dict(task_set=task_set, rows=r, per_task=per_task, n_units_N=len(units_N), n_units_D=len(units_D))


# ------------------------------------------------------------------ A1
def a1(units, M, dla_child, dla_parent):
    """units: A∪S∪D (pole stratum). M: measured dziecka. dla_child[task][l][n], dla_parent[task][l][n]."""
    def key(u, s): return f"{u['task']}|{s['neuron']}"
    rows = []
    for u in units:
        olds = [s for s in u['child_slots'] if s['slot'] == 'old']
        recs = [M.get(key(u, s)) for s in olds]
        if any(r is None for r in recs): return dict(verdict='INCOMPLETE', missing=[key(u, s) for s, r in zip(olds, recs) if r is None])
        effs = [main_eff(u, r) for r in recs]
        bi = max(range(len(olds)), key=lambda i: abs(effs[i]) if effs[i] is not None else -1)   # M8: kopia o wiekszym |e_c|
        copies = []
        for i, s in enumerate(olds):
            l, n = parse(s['neuron']); d = float(dla_child[u['task']][l][n])
            copies.append(dict(neuron=s['neuron'], dup_index=s['dup_index'], truth=sgn(effs[i]), dla_child=d,
                               pred_dla_child=-sgn(d), confirmed_child=confirmed(recs[i]), e_c=effs[i], rec=recs[i]))
        lp, np_ = parse(u['parent_neuron'])
        rows.append(dict(u=u, best=copies[bi], copies=copies, pred_lineage=sgn(u['eff_main']),
                         pred_dla_parent=-sgn(float(dla_parent[u['task']][lp][np_]))))
    def evaluate(rs, sel=lambda r: r['best']):
        L = D = P = 0; b = c = 0; n = 0
        for r in rs:
            cp_ = sel(r); t = cp_['truth']
            if t == 0: continue
            n += 1; okL = r['pred_lineage'] == t; okD = cp_['pred_dla_child'] == t; okP = r['pred_dla_parent'] == t
            L += okL; D += okD; P += okP; b += okL and not okD; c += okD and not okL
        return dict(n=n, lineage=prop(L, n), dla_child=prop(D, n), dla_parent=prop(P, n), mcnemar_lineage_vs_dla_child=mcnemar(b, c))
    P1 = [r for r in rows if r['u']['parent_confirmed']]
    P1_AS = [r for r in P1 if r['u']['stratum'] in ('A', 'S')]
    P3 = rows
    out = dict(
        P1_primary=evaluate(P1), P1_A_S_only=evaluate(P1_AS), P3_all_units=evaluate(P3),
        P2_child_confirmed_best=evaluate([r for r in rows if r['best']['confirmed_child']]),
        per_copy_all=_per_copy(rows),
        dla_agreement_parent_child=prop(sum(r['pred_dla_parent'] == r['best']['pred_dla_child'] for r in rows if r['pred_dla_parent'] and r['best']['pred_dla_child']),
                                        sum(1 for r in rows if r['pred_dla_parent'] and r['best']['pred_dla_child'])))
    m = out['P1_primary']['mcnemar_lineage_vs_dla_child']
    if m['n_disc'] < A1_MIN_DISC: v = 'NIEROZSTRZYGNIETE'
    elif m['b'] > m['c'] and m['p_lineage_better'] < A1_ALPHA: v = 'WSPARTE: rodowod lepszy od DLA dziecka'
    elif m['c'] > m['b'] and m['p_dla_better'] < A1_ALPHA: v = 'WSPARTE: DLA dziecka lepsze od rodowodu'
    else: v = 'NIEROZSTRZYGNIETE'
    pl = out['P1_primary']; note = None
    if pl['n'] and pl['dla_child']['rate'] is not None and pl['dla_child']['rate'] >= 0.9 and v == 'NIEROZSTRZYGNIETE':
        note = 'DLA dziecka >=0,9 na kopiach: zgodnosc znaku rodzic->dziecko NIE odroznia dziedziczenia od wlasnego przesiewu dziecka'
    out['verdict'] = 'EKSPLORACYJNE / ' + v; out['note'] = note
    return out

def _per_copy(rows):
    n = L = D = 0; b = c = 0
    for r in rows:
        if not r['u']['parent_confirmed']: continue
        for cp_ in r['copies']:
            t = cp_['truth']
            if t == 0: continue
            n += 1; okL = r['pred_lineage'] == t; okD = cp_['pred_dla_child'] == t; L += okL; D += okD; b += okL and not okD; c += okD and not okL
    return dict(population='P1, kazda kopia old osobno (kopie zalezne)', n=n, lineage=prop(L, n), dla_child=prop(D, n), mcnemar=mcnemar(b, c))


# ------------------------------------------------------------------ A2
def a2(units, M, random_recs, dla_child=None):
    def key(u, s): return f"{u['task']}|{s['neuron']}"
    dup = [u for u in units if u['dup_layer']]
    res = {}
    for K in (A2_K_PRIMARY, A2_K_SECOND):
        sel = [u for u in dup if u['parent_noise'] > 0 and abs(u['eff_main']) >= K * u['parent_noise'] or (u['parent_noise'] == 0 and u['eff_main'] != 0)]
        acc = {k: [0, 0] for k in ('copy0', 'copy1', 'best', 'joint', 'dla_child_best')}
        mag = {k: [] for k in ('copy0', 'copy1', 'best', 'joint')}
        above = {k: [0, 0] for k in ('copy0', 'copy1', 'any', 'joint')}
        for u in sel:
            olds = sorted([s for s in u['child_slots'] if s['slot'] == 'old'], key=lambda s: s['dup_index'])
            recs = [M.get(key(u, s)) for s in olds]; jr = M.get(f"{u['task']}|joint|{u['parent_neuron']}")
            if any(r is None for r in recs) or jr is None: return dict(verdict='INCOMPLETE', unit=u['parent_neuron'])
            es = [main_eff(u, r) for r in recs]; ej = main_eff(u, jr); bi = max(range(len(es)), key=lambda i: abs(es[i] or 0))
            cn = child_noise(u, random_recs); ps = sgn(u['eff_main'])
            for name, e in (('copy0', es[0]), ('copy1', es[1] if len(es) > 1 else None), ('best', es[bi]), ('joint', ej)):
                if e is None or sgn(e) == 0: continue
                acc[name][1] += 1; acc[name][0] += sgn(e) == ps; mag[name].append(e / u['eff_main'])
            if dla_child is not None and sgn(es[bi]):
                l, n = parse(olds[bi]['neuron']); acc['dla_child_best'][1] += 1; acc['dla_child_best'][0] += -sgn(float(dla_child[u['task']][l][n])) == sgn(es[bi])
            rr = [ratio(e, cn) for e in es]
            for name, x in (('copy0', rr[0]), ('copy1', rr[1] if len(rr) > 1 else None), ('any', max((v for v in rr if v is not None), default=None)), ('joint', ratio(ej, cn))):
                if x is None: continue
                above[name][1] += 1; above[name][0] += x >= K
        block = dict(threshold_x_parent_noise=K, n_units=len(sel),
                     sign_agreement={k: prop(*v) for k, v in acc.items()},
                     median_ratio_child_over_parent={k: med(v) for k, v in mag.items()},
                     child_above_same_multiple_of_child_noise={k: prop(*v) for k, v in above.items()})
        p = block['sign_agreement']['best']
        if p['n'] < A2_MIN_N: v = 'NIEROZSTRZYGNIETE (n<15)'
        elif p['rate'] >= A2_RATE and p['wilson95'][0] > A2_LO: v = 'WSPARTE: znak w bloku dup przechodzi'
        elif p['wilson95'][1] < A2_RATE: v = 'OBALONE: zgodnosc znaku w bloku dup < 0,8'
        else: v = 'NIEROZSTRZYGNIETE'
        block['verdict'] = 'EKSPLORACYJNE / ' + v
        res[f'K{int(K)}'] = block
    res['primary'] = 'K5'
    return res


# ------------------------------------------------------------------ uruchomienie na danych biegu
def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_pred(pair, arm):
    p = RUN / f'pred_{pair}_{arm}.json'; fz = json.loads((RUN / f'FROZEN_pred_{pair}_{arm}.json').read_text(encoding='utf-8'))
    d = json.loads(p.read_text(encoding='utf-8'))
    s = hashlib.sha256(json.dumps(d['units'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert s == fz['sha256'], ('sha prognoz != FROZEN', arm); return d['units']

def run_feasibility(pair):
    N = load_pred(pair, 'N'); D = load_pred(pair, 'Ndup')
    out = feasibility(N, D, 'FULL'); out['label'] = 'EKSPLORACYJNE (A3, tylko dane rodzica)'
    (HERE / f'A3_feasibility_{pair}.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8'); print(json.dumps(out['rows'], indent=1, ensure_ascii=False))

def run_full(pair):
    import numpy as np
    cf = RUN / f'child_{pair}_N.json'
    if not cf.exists(): sys.exit(f'BRAK {cf.name}: bieg dziecka nieukonczony — aneks uruchamiac dopiero po biegu')
    N = load_pred(pair, 'N'); D = load_pred(pair, 'Ndup'); ch = json.loads(cf.read_text(encoding='utf-8'))
    ts = ch.get('task_set', 'FULL')
    if ts == 'REDUCED': N = [u for u in N if u['task'] in REDUCED_TASKS]; D = [u for u in D if u['task'] in REDUCED_TASKS]
    zc = np.load(RUN / f'run_{pair}' / 'scores_childN.npz'); zp = np.load(RUN / f'run_{pair}' / 'scores_parentN.npz')
    tasks = sorted({u['task'] for u in N + D})
    dc = {t: zc[f'dla_{t}'] for t in tasks}; dp = {t: zp[f'dla_{t}'] for t in tasks}
    out = dict(label='EKSPLORACYJNE', pair=pair, task_set=ts,
               inputs={k: sha_file(v) for k, v in dict(child=cf, scores_childN=RUN / f'run_{pair}' / 'scores_childN.npz',
                                                       scores_parentN=RUN / f'run_{pair}' / 'scores_parentN.npz').items()},
               A1=a1(N + D, ch['measured'], dc, dp), A2=a2(N + D, ch['measured'], ch['random'], dc), A3=feasibility(N, D, ts))
    (HERE / f'WYNIK_annex_{pair}.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print(json.dumps(dict(A1=out['A1'].get('verdict'), A1_note=out['A1'].get('note'), A2=out['A2'].get('K5', out['A2']).get('verdict')), ensure_ascii=False))


# ------------------------------------------------------------------ selftest (syntetyczny)
def selftest():
    import random
    rng = random.Random(7); L, FF = 8, 50; tasks = ['tA', 'tB']
    def mk_units(n, dup_frac, flip_lineage, flip_dla):
        units, M, rnd = [], {}, []; dc = {t: [[0.0] * FF for _ in range(L)] for t in tasks}; dp = {t: [[0.0] * FF for _ in range(L)] for t in tasks}
        for t in tasks:
            for j in range(5): rnd.append(dict(task=t, name=f'r{j}', effect=0.01, by_class={'x': 0.01 * (j - 2)}, sign_agree=0.5, ctrl_max=0.01))
        for i in range(n):
            t = tasks[i % 2]; l = i % (L // 2); nn = i % FF; dup = rng.random() < dup_frac
            true_s = rng.choice([1, -1]); ep = 0.5 * true_s if rng.random() >= flip_lineage else -0.5 * true_s
            slots = [dict(neuron=f'L{l}N{nn}', slot='old', dup_index=0)] + ([dict(neuron=f'L{l + L // 2}N{nn}', slot='old', dup_index=1)] if dup else [])
            u = dict(task=t, parent_neuron=f'L{l}N{nn}', stratum='S', eval_cls='x', eff_main=ep, parent_noise=0.02, parent_confirmed=True,
                     dup_layer=dup, has_twin=True, child_slots=slots, rank_band='R1')
            for s in slots:
                lc, nc = parse(s['neuron']); ec = 0.4 * true_s
                M[f"{t}|{s['neuron']}"] = dict(effect=ec, by_class={'x': ec}, sign_agree=1.0, ctrl_max=0.01)
                dc[t][lc][nc] = (-1 if rng.random() >= flip_dla else 1) * true_s * 0.3
            if dup: M[f"{t}|joint|{u['parent_neuron']}"] = dict(effect=0.8 * true_s, by_class={'x': 0.8 * true_s}, sign_agree=1.0, ctrl_max=0.01)
            dp[t][l][nn] = -sgn(ep) * 0.3; units.append(u)
        return units, M, rnd, dc, dp
    # 1) rodowod zawsze trafia, DLA dziecka myli 40% -> WSPARTE rodowod lepszy
    u, M, r, dc, dp = mk_units(60, 0.4, 0.0, 0.4); a = a1(u, M, dc, dp)
    assert a['verdict'].endswith('rodowod lepszy od DLA dziecka'), a['verdict']; assert a['P1_primary']['lineage']['rate'] == 1.0
    # 2) oba idealne -> 0 niezgodnych -> NIEROZSTRZYGNIETE + nota
    u, M, r, dc, dp = mk_units(40, 0.4, 0.0, 0.0); a = a1(u, M, dc, dp)
    assert a['verdict'].endswith('NIEROZSTRZYGNIETE') and a['note'], a
    # 3) rodowod myli 40%, DLA idealne -> DLA lepsze
    u, M, r, dc, dp = mk_units(60, 0.4, 0.4, 0.0); a = a1(u, M, dc, dp); assert a['verdict'].endswith('DLA dziecka lepsze od rodowodu'), a['verdict']
    # 4) A2: dup ze zgodnym znakiem -> WSPARTE; z odwroconym -> OBALONE; malo -> NIEROZSTRZYGNIETE
    u, M, r, dc, dp = mk_units(80, 0.6, 0.0, 0.0); b = a2(u, M, r, dc); assert b['K5']['verdict'].endswith('przechodzi'), b['K5']
    assert b['K5']['child_above_same_multiple_of_child_noise']['any']['rate'] == 1.0
    u, M, r, dc, dp = mk_units(80, 0.6, 1.0, 0.0); b = a2(u, M, r, dc); assert 'OBALONE' in b['K5']['verdict'], b['K5']
    u, M, r, dc, dp = mk_units(10, 0.6, 0.0, 0.0); b = a2(u, M, r, dc); assert 'n<15' in b['K5']['verdict']
    # 5) prog szumu: jednostki ponizej 5x szumu rodzica wypadaja z K5, zostaja w K3
    u, M, r, dc, dp = mk_units(80, 1.0, 0.0, 0.0)
    for x in u: x['parent_noise'] = 0.125   # 0,5/0,125 = 4x
    b = a2(u, M, r, dc); assert b['K5']['n_units'] == 0 and b['K3']['n_units'] == 80
    # 6) INCOMPLETE przy braku pomiaru kopii
    u, M, r, dc, dp = mk_units(20, 0.5, 0.0, 0.0); M.pop(next(iter(M))); assert a1(u, M, dc, dp)['verdict'] == 'INCOMPLETE'
    # 7) A3 + REDUCED + statystyka
    f = feasibility([dict(task='sva_that', stratum='A', parent_confirmed=True, parent_confirmed_robust=True, eff_main=1, parent_noise=0.1, dup_layer=False, has_twin=True),
                     dict(task='ioi', stratum='S', parent_confirmed=True, parent_confirmed_robust=False, eff_main=1, parent_noise=0.1, dup_layer=True, has_twin=True)], [], 'REDUCED')
    assert f['n_units_N'] == 1 and next(x for x in f['rows'] if x['arm'] == 'L1 znak')['n_available'] == 1
    lo, hi = wilson(15, 15); assert abs(lo - 0.796) < 0.002 and hi == 1.0
    m = mcnemar(10, 0); assert abs(m['p_lineage_better'] - 1 / 1024) < 1e-12
    print('ANNEX SELFTEST OK')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']: selftest()
    elif len(a) == 2 and a[0] == '--feasibility': run_feasibility(a[1])
    elif len(a) == 1: run_full(a[0])
    else: sys.exit(__doc__)
