"""Analizator E3b (PREREG_E3b_Yi.md §5). = analyze_e3.py (bez zmian reguł werdyktu, bootstrapu, braku mianownika, E4, kalibracji)
z dwiema różnicami: (1) brak minimów 12 neuronów / 3 zadań — jedyne minimum techniczne n >= 2 neurony (bootstrap mediany),
liczebność zawsze raportowana; (2) dodatkowe raporty reguły N: udział neuronów z D_n > 0 z przedziałem Wilsona 95%,
iloraz |a_partner|/|a_celu| i jego związek z D_n^R (Spearman, podgrupa iloraz >= mediana).
  python analyze_e3b.py --selftest     python analyze_e3b.py <katalog E3b>  -> WYNIK_E3b.json"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location('analyze_e3', HERE / 'analyze_e3.py'); AE = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(AE)
A0 = AE.A0
MIN_N_TECH, MIN_T_TECH = 2, 1
A0.MIN_N, A0.MIN_T = MIN_N_TECH, MIN_T_TECH; AE.MIN_N, AE.MIN_T = MIN_N_TECH, MIN_T_TECH     # verdict() i C-D czytają te globalne
V1B = 'NIEWYKONALNE (n < 2 neuronów)'
MIN_CHILD_OK = 1   # E3b: jeden partner dziecka (k = 1) -> e_C = |r partnera dziecka - r kopii|; reszta triples() bez zmian
import inspect
_src = inspect.getsource(AE.triples); assert _src.count('len(ok) < 2') == 1
exec(compile(_src.replace('len(ok) < 2', 'len(ok) < MIN_CHILD_OK'), str(HERE / 'analyze_e3.py'), 'exec'), AE.__dict__); AE.MIN_CHILD_OK = MIN_CHILD_OK
need_valid2 = AE.need_valid2
_CONTRAST0 = AE.contrast


def wilson(k, n, z=1.959963984540054):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3: return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def extras(main, ratio_by_neuron):
    if 'D_n' not in main: return {}
    DR = [d['DR'] for d in main['D_n']]; DC = [d['DC'] for d in main['D_n']]; n = len(DR)
    out = dict(share_DR_pos=dict(k=int(sum(v > 0 for v in DR)), n=n, ci95=wilson(sum(v > 0 for v in DR), n)),
               share_DC_pos=dict(k=int(sum(v > 0 for v in DC)), n=n, ci95=wilson(sum(v > 0 for v in DC), n)))
    rat = [ratio_by_neuron.get(d['neuron']) for d in main['D_n']]
    ok = [(r, d) for r, d in zip(rat, DR) if r is not None]
    if ok:
        rs = np.array([r for r, _ in ok]); med = float(np.median(rs))
        out['ratio'] = dict(q10_50_90=[float(np.quantile(rs, q)) for q in (.1, .5, .9)], frac_in_0p7_1p3=float(np.mean((rs >= .7) & (rs <= 1.3))),
                            spearman_ratio_DR=spearman(rs, [d for _, d in ok]),
                            DR_median_ratio_ge_med=float(np.median([d for r, d in ok if r >= med])), DR_median_ratio_lt_med=(float(np.median([d for r, d in ok if r < med])) if any(r < med for r, _ in ok) else None))
        out['noise_caveat_required'] = bool(out['ratio']['DR_median_ratio_ge_med'] <= 0)   # PREREG E3b §4(b)
    return out


def exact_ci(x, conf):
    """Przedział mediany ze statystyk pozycyjnych (dwumian 1/2), pokrycie >= conf; None, gdy n za małe (recenzja Fable B1)."""
    from math import comb
    x = np.sort(np.asarray(x, float)); n = len(x); a = 1 - conf; best = None
    for k in range(1, n // 2 + 1):
        if 2 * sum(comb(n, i) for i in range(k)) / 2 ** n <= a: best = k
    return None if best is None else [float(x[best - 1]), float(x[n - best])]


def _exact(tr, label, key_C, b): return contrast_exact(tr, label, key_C, b)


def contrast_exact(tr, label, key_C='e_C', b=AE.B):
    """= AE.contrast, ale werdykt z dokładnych przedziałów mediany (95% i 97,5%); brak przedziału -> (-inf, inf). Bootstrap zostaje w raporcie."""
    res = _CONTRAST0(tr, label, key_C=key_C, b=b)
    if 'D_n' not in res: return res
    DR = [d['DR'] for d in res['D_n']]; DC = [d['DC'] for d in res['D_n']]; inf = [-np.inf, np.inf]
    ci = {k: exact_ci(v, c) for k, v, c in (('R95', DR, .95), ('C95', DC, .95), ('Rs', DR, .975), ('Cs', DC, .975))}
    res['bootstrap_ci'] = {k: res[k] for k in ('R95', 'C95', 'Rs', 'Cs')}; res['exact_ci'] = ci
    res['verdict'] = A0.verdict(res['n_neurons'], res['n_tasks'], *[ci[k] or inf for k in ('R95', 'C95', 'Rs', 'Cs')])
    if res['verdict'] == A0.V2: res['lost_to'] = [k for k, c in (('R', ci['Rs']), ('C', ci['Cs'])) if c and c[1] < 0]
    if res['verdict'] in (A0.V3, A0.V4): res['verdict'] += (' — nad kontrolą K (inny cel komórki)' if key_C == 'e_K' else ' — nad najbliższym co do wielkości (słabszym) neuronem warstwy') + '; WSPARTE (małe n = %d)' % res['n_neurons']
    return res


def cross_target(OUT, tr):
    """Kontrola krzyżowa K (pomocnicza, PREREG E3b §3): r innego celu tej samej komórki, ten sam znak, najbliższy |a| (dowolna warstwa),
    zmierzony na PRED u rodzica (bez nowych forwardów). e_K = |r_K - r_kopii|; raport jako kontrast z key 'e_K' (pole DC = D^K)."""
    P = json.loads((OUT / 'selection_parent.json').read_text(encoding='utf-8')); Rp = json.loads((OUT / 'parent_records.json').read_text(encoding='utf-8'))
    f = AE.lookup(Rp, 'PRED'); out = []
    for x in tr:
        a0 = next(z['a'] for z in P['cells'] if (z['task'], z['cls'], z['l'], z['n']) == (x['task'], x['cls'], x['l'], x['n']))
        c = [z for z in P['cells'] if z['task'] == x['task'] and z['cls'] == x['cls'] and (z['l'], z['n']) != (x['l'], x['n']) and z['a'] * a0 > 0]
        if not c: continue
        z = min(c, key=lambda z: (abs(np.log(abs(z['a'] / a0))), z['l'], z['n'])); rk = AE.r_def(f(x['task'], z['l'], z['n'], x['cls']))
        if rk is None: continue
        out.append(dict(x, e_K=abs(rk - x['r_copy']), K=f"L{z['l']}N{z['n']}", K_ratio=abs(z['a'] / a0)))
    r = contrast_exact(out, 'kontrola krzyżowa K (DC = D^K)', key_C='e_K', b=2000)
    r['K_ratio_median'] = float(np.median([x['K_ratio'] for x in out])) if out else None; return r


def analyze(OUT):
    OUT = Path(OUT); AE.contrast_orig = getattr(AE, 'contrast_orig', AE.contrast)
    _c = AE.contrast; AE.contrast = lambda tr, label, key_C='e_C', b=AE.B: _exact(tr, label, key_C, b)
    try: res = AE.analyze(OUT)
    finally: AE.contrast = _c
    (OUT / 'WYNIK_E3.json').unlink(missing_ok=True)   # recenzja W3: nie zostawiać pliku z etykietą PREREG E3
    res['prereg'] = 'PREREG_E3b_Yi.md (Z1: FROZEN_E3.json + FROZEN_E3b.json; Z2/Z3 w E3b/)'
    res['label'] = 'TEST' if (HERE / 'FROZEN_E3b.json').exists() and res.get('label') == 'TEST' else 'DRY/NIEZAMROŻONE'
    for k in ('main_CM', 'CD'):
        if isinstance(res.get(k), dict) and res[k].get('verdict') == A0.V1: res[k]['verdict'] = V1B
    if res.get('verdict') == A0.V1: res['verdict'] = V1B
    try:
        P = json.loads((OUT / 'selection_parent.json').read_text(encoding='utf-8'))
        rb = {}
        for z in P['cells']:
            if z.get('ratio') is not None: rb.setdefault(f"L{z['l']}N{z['n']}", []).append(z['ratio'])
        res['rule_N'] = extras(res.get('main_CM', {}), {k: float(np.mean(v)) for k, v in rb.items()})
        res['rule_N']['parent_counts'] = P['counts']
        if 'D_n' in res.get('main_CM', {}):
            CS = json.loads((OUT / 'selection_child.json').read_text(encoding='utf-8')); Rc = json.loads((OUT / 'child_records.json').read_text(encoding='utf-8'))
            tr, _, _ = AE.triples(CS['cells'], AE.lookup(json.loads((OUT / 'parent_records.json').read_text(encoding='utf-8')), 'PRED'), AE.lookup(Rc, 'TEST'), AE.lookup(Rc, 'PRED'))
            try: res['aux_cross_target_K'] = cross_target(OUT, tr)
            except Exception as e: res['aux_cross_target_K'] = dict(error=repr(e))
            cr = []
            for z in CS['cells']:
                D = np.load(OUT / f"dla_Yi-9B_{z['task']}.npz")
                for c in z['copies']:
                    if c.get('child_partners'): cr.append(abs(float(D['a_' + z['cls']][c['lc'], c['child_partners'][0]]) / c['a_child_sel']))
            res['rule_N']['child_partner_ratio_q10_50_90'] = [float(np.quantile(cr, q)) for q in (.1, .5, .9)] if cr else None
    except Exception as e: res['rule_N'] = dict(error=repr(e))
    (OUT / 'WYNIK_E3b.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(json.dumps(dict(verdict=res['verdict'], n=res.get('main_CM', {}).get('n_neurons')), ensure_ascii=False)); return res


def selftest():
    A0.MIN_N, A0.MIN_T, AE.MIN_N, AE.MIN_T = 12, 3, 12, 3; AE.V1 = A0.V1
    AE.MIN_CHILD_OK = 2
    try: AE.selftest()   # selftest E3 zakłada progi 12/3 i >= 2 partnerów dziecka
    finally: A0.MIN_N, A0.MIN_T = MIN_N_TECH, MIN_T_TECH; AE.MIN_N, AE.MIN_T = MIN_N_TECH, MIN_T_TECH; AE.MIN_CHILD_OK = MIN_CHILD_OK
    # k = 1: trójka z jednym partnerem dziecka przechodzi; brak mianownika partnera -> usunięta
    cell = dict(task='t', cls='x', l=16, n=1, a=1.0, partner=5, cos=0.1, cd=False, copies=[dict(lc=16, a_child_sel=1.0, copy_qualifies=True, child_partners=[7], child_partner_cos=[0.2])])
    PP = {('t', 16, 1): dict(a=1.0, d=0.5), ('t', 16, 5): dict(a=1.0, d=0.1)}; CT = {('t', 16, 1): dict(a=1.0, d=0.5)}
    g = lambda D: (lambda t, l, n, c: D.get((t, l, n)))
    tr, rem, _ = AE.triples([cell], g(PP), g(CT), g({('t', 16, 7): dict(a=1.0, d=0.9)})); assert len(tr) == 1 and abs(tr[0]['e_C'] - 0.4) < 1e-12 and not rem
    tr, rem, _ = AE.triples([cell], g(PP), g(CT), g({('t', 16, 7): dict(a=0.01, d=0.9)})); assert not tr and len(rem) == 1
    rng = np.random.default_rng(1)
    assert wilson(0, 0) == [None, None]; lo, hi = wilson(8, 10); assert 0.44 < lo < 0.5 and 0.94 < hi < 0.98, (lo, hi)
    assert spearman([1, 2, 3, 4], [2, 4, 6, 9]) == 1.0 and spearman([1, 2], [1, 2]) is None
    # małe n: 5 neuronów, 1 zadanie -> werdykt liczony (bez 12/3); n = 1 -> NIEWYKONALNE
    def tr(nn, gain):
        return [dict(task='t', cls='x', l=16, n=i, lc=16, block='dup', e_own=0.0, e_R=gain + 0.01 * i, e_C=gain + 0.02 * i) for i in range(nn)]
    r = AE.contrast(tr(5, 0.3), 's', b=500); assert r['verdict'] == A0.V3 and r['n_neurons'] == 5, r
    r = AE.contrast(tr(1, 0.3), 's', b=50); assert r['verdict'] == A0.V1
    ex = extras(AE.contrast(tr(5, 0.3), 's', b=200), {f'L16N{i}': 0.2 + 0.1 * i for i in range(5)})
    assert ex['share_DR_pos']['k'] == 5 and abs(ex['ratio']['spearman_ratio_DR'] - 1) < 1e-9 and ex['ratio']['frac_in_0p7_1p3'] == 0.0
    assert exact_ci([1, 2, 3, 4, 5], .95) is None and exact_ci(list(range(6)), .95) == [0.0, 5.0] and exact_ci(list(range(6)), .975) is None
    r = contrast_exact(tr(5, 0.3), 's', b=200); assert r['verdict'] == A0.V6 and r['bootstrap_ci']['R95'][0] > 0.05   # n=5: brak dokładnego CI -> NIEROZSTRZYGNIĘTE
    r = contrast_exact(tr(8, 0.3), 's', b=200); assert r['verdict'].startswith(A0.V3) and 'WSPARTE (małe n = 8)' in r['verdict'], r['verdict']
    print('ANALYZE_E3b SELFTEST OK'); return True


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']: selftest()
    elif len(a) == 1: analyze(a[0])
    else: sys.exit(__doc__)
