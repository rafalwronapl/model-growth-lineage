"""Analizator E3 (PREREG_E3_Yi.md §6-§8). Reguły werdyktu, bootstrap, brak mianownika, kalibracja progu i McNemar = import z
analyze.py E0 (freeze/lineage_E0_code/20261121; verdict, boot, r_def, validation, mcnemar, corr_null) — bez kopii reguł.
Różnica wobec E0: dwie kopie na komórkę (L16-23) -> trójka = (neuron celu, komórka, kopia); D komórki = średnia po kwalifikujących
się kopiach, D_n = średnia po komórkach neuronu; mediana po neuronach; oba kontrasty na IDENTYCZNYCH trójkach.
  python analyze_e3.py --selftest     python analyze_e3.py <katalog E3>  -> WYNIK_E3.json (etykieta TEST tylko z Z1-Z3)"""
import sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
_sp = importlib.util.spec_from_file_location('e0_analyze', HERE / 'analyze.py'); A0 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(A0)
Incomplete = A0.Incomplete; r_def = A0.r_def; verdict = A0.verdict; boot = A0.boot
V1, V2, TECH, MIN_N, MIN_T, B = A0.V1, A0.V2, A0.TECH, A0.MIN_N, A0.MIN_T, A0.B
CD_MIN_COS = 0.3


def J(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def lookup(R, st):
    def f(t, l, n, c):
        try: return R[st][t][f'L{l}N{n}']['by_class'][c]
        except KeyError: return None
    return f


def triples(cells, fPP, fCT, fCP, cd_only=False):
    """cells: selection_child['cells'] (komórki rodzica z listą copies). fPP: rodzic PRED (l rodzica); fCT: dziecko TEST, fCP: dziecko
    PRED (l = warstwa dziecka). Zwraca (trójki, usunięte, przepływ)."""
    out, removed = [], []; flow = dict(cells=0, CM=0, CD=0, cells_with_copy=0, copies_qualify=0, copies_with_partners=0, complete=0)
    seen = set()
    for z in cells:
        key = (z['task'], z['cls'], z['l'], z['n'])
        if key in seen: raise Incomplete(f'duplikat komórki {key}')
        seen.add(key); flow['cells'] += 1
        if z.get('partner') is None: continue
        flow['CM'] += 1
        if z.get('cd'): flow['CD'] += 1
        if cd_only and not z.get('cd'): continue
        qc = [c for c in z['copies'] if c['copy_qualifies']]
        if qc: flow['cells_with_copy'] += 1
        flow['copies_qualify'] += len(qc)
        t, cl, l, n = key
        for c in qc:
            if not c.get('child_partners'): continue
            flow['copies_with_partners'] += 1; lc = c['lc']
            rp = r_def(fPP(t, l, n, cl)); rq = r_def(fPP(t, l, z['partner'], cl)); rc = r_def(fCT(t, lc, n, cl))
            rch = [r_def(fCP(t, lc, j, cl)) for j in c['child_partners']]; ok = [x for x in rch if x is not None]
            if rp is None or rq is None or rc is None or len(ok) < 2:
                removed.append(dict(cell=list(key), lc=lc, reason='brak mianownika', parent=rp is None, partner=rq is None, copy=rc is None, child_partners_ok=len(ok))); continue
            flow['complete'] += 1; med = float(np.median(ok))
            out.append(dict(task=t, cls=cl, l=l, n=n, lc=lc, block='dup' if l < 24 else 'shift', r_parent=rp, r_partner=rq, r_copy=rc, r_child=med, r_child_top1=rch[0],
                            e_own=abs(rp - rc), e_R=abs(rq - rc), e_C=abs(med - rc), cos=z.get('cos'), shared=z.get('shared', False),
                            child_cos=c.get('child_partner_cos')))
    return out, removed, flow


def per_neuron(tr, key_C='e_C'):
    """średnia po kopiach w komórce, potem po komórkach neuronu."""
    cell = {}
    for x in tr: cell.setdefault((x['l'], x['n'], x['task'], x['cls']), []).append(x)
    neu = {}
    for (l, n, t, c), xs in cell.items():
        neu.setdefault((l, n), []).append((float(np.mean([x['e_R'] - x['e_own'] for x in xs])), float(np.mean([x[key_C] - x['e_own'] for x in xs]))))
    ns = sorted(neu)
    return ns, [float(np.mean([a for a, _ in neu[k]])) for k in ns], [float(np.mean([b for _, b in neu[k]])) for k in ns]


def contrast(tr, label, key_C='e_C', b=B):
    ns, DR, DC = per_neuron(tr, key_C); tasks = sorted({x['task'] for x in tr})
    res = dict(label=label, n_neurons=len(ns), n_tasks=len(tasks), tasks=tasks, n_triples=len(tr), n_cells=len({(x['l'], x['n'], x['task'], x['cls']) for x in tr}))
    if not ns: res.update(verdict=V1, status='niewykonane (zbiór pusty)'); return res
    if not (np.all(np.isfinite(DR)) and np.all(np.isfinite(DC))): raise Incomplete('niefinitywne D_n')
    bs = boot(DR, DC, b)
    res.update(median_DR=float(np.median(DR)), median_DC=float(np.median(DC)), **bs, D_n=[dict(neuron=f'L{l}N{n}', DR=r, DC=c) for (l, n), r, c in zip(ns, DR, DC)],
               abs_err=dict(e_own=float(np.median([x['e_own'] for x in tr])), e_R=float(np.median([x['e_R'] for x in tr])), e_C=float(np.median([x[key_C] for x in tr]))))
    res['verdict'] = verdict(len(ns), len(tasks), bs['R95'], bs['C95'], bs['Rs'], bs['Cs'])
    if res['verdict'] == V2: res['lost_to'] = [k for k, ci in (('R', bs['Rs']), ('C', bs['Cs'])) if ci[1] < 0]
    return res


def e4(cells, fCT, fPP):
    """E4: jedna obserwacja na neuron (pierwsza kwalifikująca się kopia w kolejności selekcji): prognoza rodowodu = znak d rodzica (PRED),
    prognoza DLA dziecka = znak a kopii (SEL), wynik = znak d kopii (TEST). McNemar dokładny jednostronny w obie strony przy 0,025."""
    one = {}
    for z in cells:
        if z.get('partner') is None: continue      # populacja E4 = kohorta C-M (te same kopie co pomiar TEST)
        for c in z['copies']:
            if not c['copy_qualifies'] or (z['l'], z['n']) in one: continue
            g = fCT(z['task'], c['lc'], z['n'], z['cls']); gp = fPP(z['task'], z['l'], z['n'], z['cls'])
            if g is None or gp is None: raise Incomplete('E4: brak rekordu')
            one[(z['l'], z['n'])] = (np.sign(gp['d']), np.sign(c['a_child_sel']), np.sign(g['d']))
    b = sum(1 for L, D, T in one.values() if L == T and D != T); c = sum(1 for L, D, T in one.values() if D == T and L != T)
    m = A0.mcnemar(b, c)
    if m['n_disc'] < 10: v = 'ZA MAŁO ROZBIEŻNOŚCI'
    elif m['p_lineage'] < 0.025 and b > c: v = 'PRZEWAGA RODOWODU'
    elif m['p_dla'] < 0.025 and c > b: v = 'PRZEWAGA DLA DZIECKA'
    else: v = 'NIEROZSTRZYGNIĘTE'
    return dict(neurons=len(one), lineage_ne_dla_child=sum(1 for L, D, T in one.values() if L != D), mcnemar=m, verdict=v)


def need_valid2(OUT):
    OUT = Path(OUT); P = J(OUT / 'selection_parent.json'); CS = J(OUT / 'selection_child.json')
    Rp = J(OUT / 'parent_records.json'); Rc = J(OUT / 'child_records.json')
    if 'skipped' in Rp or 'skipped' in Rc or not P.get('valid1') or not CS.get('valid1'): return False
    if 'valid2' in P and (OUT / 'selection_child_valid2.json').exists(): return False
    a = A0.validation(P, Rp, 'valid1', A0.M1); b = A0.validation(CS, Rc, 'valid1', A0.M1)
    return not (a['state'] == 'PASS' and b['state'] == 'PASS')


def calibration(OUT, P, CS, Rp, Rc):
    out = dict(attempt1=dict(parent=A0.validation(P, Rp, 'valid1', A0.M1), child=A0.validation(CS, Rc, 'valid1', A0.M1)))
    if all(v['state'] == 'PASS' for v in out['attempt1'].values()): out.update(m=A0.M1, state='m = 5 przyjęte'); return out
    v2 = OUT / 'selection_child_valid2.json'
    if 'valid2' not in P or not v2.exists(): out.update(m=None, state='czeka na podejście 2'); return out
    CSv = dict(CS, valid2=J(v2)['valid2'])
    out['attempt2'] = dict(parent=A0.validation(P, Rp, 'valid2', A0.M2), child=A0.validation(CSv, Rc, 'valid2', A0.M2))
    ok = all(v['state'] == 'PASS' for v in out['attempt2'].values()); out.update(m=A0.M2 if ok else None, state='m = 10 przyjęte' if ok else 'próg nieskalibrowany')
    return out


def analyze(OUT):
    OUT = Path(OUT); res = dict(label='TEST' if (HERE / 'FROZEN_E3.json').exists() and (OUT / 'FROZEN_Z3_E3.json').exists() else 'DRY/NIEZAMROŻONE',
                                prereg='PREREG_E3_Yi.md (Z1: FROZEN_E3.json, Z2: FROZEN_Z2_E3.json, Z3: FROZEN_Z3_E3.json)')
    try:
        P = J(OUT / 'selection_parent.json'); Rp = J(OUT / 'parent_records.json'); pred = J(OUT / 'pred_E3.json'); fz = J(OUT / 'FROZEN_Z2_E3.json')
        if hashlib.sha256(json.dumps(pred['cells'], sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest() != fz['sha256']: raise Incomplete('sha prognoz != Z2')
        CS = J(OUT / 'selection_child.json'); f3 = J(OUT / 'FROZEN_Z3_E3.json')
        if hashlib.sha256((OUT / 'selection_child.json').read_bytes()).hexdigest() != f3['sha256']: raise Incomplete('selection_child != Z3')
        if pred['selection_sha'] != hashlib.sha256((OUT / 'selection_parent.json').read_bytes()).hexdigest() or CS['frozen_sha'] != fz['sha256']: raise Incomplete('selekcja != Z2')
        fP0 = lookup(Rp, 'PRED')
        for z in pred['cells']:
            if z.get('partner') is not None and (A0.rr(fP0(z['task'], z['l'], z['n'], z['cls'])) != z['r_parent'] or A0.rr(fP0(z['task'], z['l'], z['partner'], z['cls'])) != z['r_partner']): raise Incomplete('parent_records != r z Z2')
        Rc = J(OUT / 'child_records.json'); res['gate'] = J(OUT / 'gate_E3.json')
        res['flow_parent'] = P['counts']; res['flow_child'] = CS['counts']
        if 'skipped' in Rp or 'skipped' in Rc or CS.get('skipped'):
            res['main_CM'] = dict(verdict=V1, status=Rp.get('skipped') or CS.get('skipped') or Rc.get('skipped')); res['verdict'] = V1
            raise StopIteration
        share = {}
        for z in P['cells']:
            if z['partner'] is not None: share.setdefault((z['l'], z['partner']), set()).add(z['n'])
        for z in CS['cells']: z['shared'] = z.get('partner') is not None and len(share.get((z['l'], z['partner']), ())) > 1
        fPP, fCT, fCP = lookup(Rp, 'PRED'), lookup(Rc, 'TEST'), lookup(Rc, 'PRED')
        tr, removed, flow = triples(CS['cells'], fPP, fCT, fCP)
        res['flow'] = dict(candidates_tasks=len(J(OUT / 'tasks_E3_Yi.json')['candidates']), gate_tasks=len(P['tasks']), parent_targets=len(P['targets']), **flow,
                           removed_no_denominator=len(removed), cohort_neurons=len({(x['l'], x['n']) for x in tr}), cohort_tasks=len({x['task'] for x in tr}),
                           unique_parent_partners=len(share))
        res['flow']['gate_after_C2'] = res['flow']['cohort_neurons'] >= MIN_N and res['flow']['cohort_tasks'] >= MIN_T
        res['removed'] = removed
        res['main_CM'] = contrast(tr, 'C-M (wynik główny)')
        tr_cd = [x for x in tr if x['cos'] is not None and x['cos'] >= CD_MIN_COS]
        cd = contrast(tr_cd, 'C-D (pomocnicze)')
        if cd['n_neurons'] < MIN_N or cd['n_tasks'] < MIN_T: cd = dict(label='C-D', verdict=f"nietestowalne (n = {cd['n_neurons']})", n_neurons=cd['n_neurons'], n_tasks=cd['n_tasks'])
        res['CD'] = cd
        res['cos'] = dict(parent_partner=[x['cos'] for x in tr], child_partners=[c for x in tr for c in (x['child_cos'] or [])])
        aux = {}
        tr1 = [dict(x, e_C1=abs(x['r_child_top1'] - x['r_copy'])) for x in tr if x['r_child_top1'] is not None]
        aux['top1_child_partner'] = contrast(tr1, 'jeden partner dziecka', key_C='e_C1')
        aux['without_shared_partners'] = contrast([x for x in tr if not x['shared']], 'bez partnerów współdzielonych')
        aux['by_block'] = {bk: contrast([x for x in tr if x['block'] == bk], f'blok {bk}', b=2000) for bk in ('dup', 'shift')}
        aux['coverage_by_block'] = {bk: len({(x['l'], x['n']) for x in tr if x['block'] == bk}) for bk in ('dup', 'shift')}
        aux['leave_one_task_out'] = {t: contrast([x for x in tr if x['task'] != t], f'bez {t}', b=2000).get('verdict') for t in sorted({x['task'] for x in tr})}
        aux['corr_r'] = A0.corr_null(tr)
        aux['E4'] = e4(CS['cells'], fCT, fPP)
        res['aux'] = aux
        try: res['calibration'] = calibration(OUT, P, CS, Rp, Rc)
        except Exception as e: res['calibration'] = dict(state=f'błąd: {e!r}')
        res['checks'] = J(OUT / 'checks.json') if (OUT / 'checks.json').exists() else None
        res['verdict'] = res['main_CM']['verdict']
    except StopIteration: pass
    except Incomplete as e: res['verdict'] = TECH; res['technical'] = str(e)
    (OUT / 'WYNIK_E3.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(json.dumps(dict(verdict=res['verdict'], flow=res.get('flow')), ensure_ascii=False)); return res


def selftest():
    A0.selftest(quiet=True)          # reguły werdyktu / brak mianownika / Holm (E0)
    rng = np.random.default_rng(5)
    def mk(nn, nt, gain, two=True, den_bad=0):
        cells, PP, CT, CP = [], {}, {}, {}
        for i in range(nn):
            t = f't{i % nt}'; l = 16 + (i % 16); n = i; r0 = rng.uniform(-0.4, 0.4)
            lcs = [l, l + 16] if (two and l < 24) else [l + 16]
            z = dict(task=t, cls='x', l=l, n=n, a=1.0, partner=1000 + i, cos=0.5 if i % 2 else 0.1, cd=bool(i % 2),
                     copies=[dict(lc=lc, a_child_sel=1.0, copy_qualifies=True, child_partners=[2000 + 3 * i, 2001 + 3 * i, 2002 + 3 * i], child_partner_cos=[0.4, 0.3, 0.2]) for lc in lcs])
            cells.append(z)
            PP[(t, l, n)] = dict(a=0.01 if i < den_bad else 1.0, d=1 - r0); PP[(t, l, 1000 + i)] = dict(a=1.0, d=1 - (r0 + gain + (0.005 * i if gain else 0)))
            for lc in lcs:
                CT[(t, lc, n)] = dict(a=1.0, d=1 - r0)
                for j in z['copies'][0]['child_partners']: CP[(t, lc, j)] = dict(a=1.0, d=1 - (r0 - gain - (0.005 * i if gain else 0)))
        g = lambda D: (lambda t, l, n, c: D.get((t, l, n)))
        return cells, g(PP), g(CT), g(CP)
    c, a, b, d = mk(20, 4, 0.3); tr, rem, fl = triples(c, a, b, d)
    assert fl['complete'] == len(tr) == sum(len(z['copies']) for z in c) and fl['complete'] > 20       # dwie kopie liczone jako trójki
    r = contrast(tr, 's', b=2000); assert r['verdict'] == A0.V3 and r['n_neurons'] == 20 and r['n_cells'] == 20, r
    # agregacja: neuron z dwiema kopiami o różnych D -> średnia po kopiach
    x = [dict(l=16, n=1, task='t', cls='x', e_R=0.5, e_own=0.0, e_C=0.2), dict(l=16, n=1, task='t', cls='x', e_R=0.1, e_own=0.0, e_C=0.4),
         dict(l=16, n=1, task='u', cls='x', e_R=0.9, e_own=0.0, e_C=0.0)]
    ns, DR, DC = per_neuron(x); assert ns == [(16, 1)] and abs(DR[0] - (0.3 + 0.9) / 2) < 1e-12 and abs(DC[0] - (0.3 + 0.0) / 2) < 1e-12
    c, a, b, d = mk(20, 4, 0.3, den_bad=9); tr, rem, _ = triples(c, a, b, d); assert contrast(tr, 's', b=500)['n_neurons'] == 11 and contrast(tr, 's', b=500)['verdict'] == V1
    c, a, b, d = mk(20, 2, 0.3); tr, _, _ = triples(c, a, b, d); assert contrast(tr, 's', b=500)['verdict'] == V1
    c, a, b, d = mk(20, 4, 0.0); tr, _, _ = triples(c, a, b, d); assert contrast(tr, 's', b=2000)['verdict'] == A0.V5
    c, a, b, d = mk(14, 4, 0.3)
    try: triples(c + [c[0]], a, b, d); raise AssertionError('duplikat')
    except Incomplete: pass
    try: triples(c, lambda *q: None, b, d); raise AssertionError('brak rekordu')
    except Incomplete: pass
    c, a, b, d = mk(14, 4, 0.3); c[0]['copies'][0]['copy_qualifies'] = False; tr, _, fl = triples(c, a, b, d); assert fl['complete'] == sum(len(z['copies']) for z in c) - 1
    c, a, b, d = mk(14, 4, 0.3); ev = e4(c, b, a); assert ev['verdict'] == 'ZA MAŁO ROZBIEŻNOŚCI' and ev['neurons'] == 14
    print('ANALYZE_E3 SELFTEST OK'); return True


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']: selftest()
    elif len(a) == 1: analyze(a[0])
    else: sys.exit(__doc__)
