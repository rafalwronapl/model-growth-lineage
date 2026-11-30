"""Analizator E0 (i wspólny dla E3) wg ZAMROŻONEGO PREREG_E0 (tag freeze/lineage_E0/20261121) §5-§9 i PREREG_E3_Yi.md §6-§7
w wersji przywołanej w FROZEN.json. Bez modeli, tylko pliki biegu.
  python analyze.py --selftest        kontrola 7 (dane syntetyczne; każdy werdykt i status techniczny)
  python analyze.py <katalog E0>      -> <katalog>/WYNIK_E0.json (etykieta PILOT)
Reguły (w tej kolejności, nierówności ostre):
  status techniczny NIEKOMPLETNE: niefinitywne wartości poza regułą mianownika, brakujący rekord, duplikat, niezgodność sha;
  brak mianownika: |a| < 0,05 w zbiorze pomiaru -> trójka usunięta z OBU kontrastów (partner dziecka: mediana z >= 2 pozostałych);
  1 NIEDOSTATECZNA LICZEBNOŚĆ (< 12 neuronów lub < 3 zadania) ; 2 PRZEGRANA Z CO NAJMNIEJ JEDNĄ KONTROLĄ (górna granica 97,5%
  jednoczesnego < 0 dla D^R lub D^C) ; 3 PRZEWAGA PRAKTYCZNA (dolna 95% > δ obu) ; 4 PRZEWAGA DODATNIA, próg praktyczny niewykazany
  (dolna 95% > 0 obu) ; 5 CO NAJMNIEJ JEDEN KONTRAST W PAŚMIE RÓWNOWAŻNOŚCI (cały 97,5% jednoczesny w (−δ; δ)) ; 6 NIEROZSTRZYGNIĘTE.
  Przedział jednoczesny = Bonferroni dla 2 kontrastów: percentyle 1,25 / 98,75; zwykły 95%: 2,5 / 97,5; bootstrap po neuronach
  10 000, ziarno 0, percentyle z interpolacją liniową; statystyka = mediana D_n."""
import sys, json, math, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
DELTA = 0.05; A_DEN = 0.05; MIN_N = 12; MIN_T = 3; B = 10000; SEED = 0
M1, M2 = 5.0, 10.0; VAL_ALPHA = 0.01; VAL_MAX_HITS = 1; VAL_B = 10000
V1 = 'NIEDOSTATECZNA LICZEBNOŚĆ'; V2 = 'PRZEGRANA Z CO NAJMNIEJ JEDNĄ KONTROLĄ'; V3 = 'PRZEWAGA PRAKTYCZNA'
V4 = 'PRZEWAGA DODATNIA, próg praktyczny niewykazany'; V5 = 'CO NAJMNIEJ JEDEN KONTRAST W PAŚMIE RÓWNOWAŻNOŚCI'; V6 = 'NIEROZSTRZYGNIĘTE'
TECH = 'NIEKOMPLETNE'


class Incomplete(Exception): pass


def rr(g):
    from atlas.heavy_F_comp import rr as _rr   # definicja r (A3/F): import, nie kopia
    return _rr(g)


def r_def(g):
    """r albo None przy braku mianownika (|a| < 0,05); niefinitywne -> Incomplete."""
    if g is None: raise Incomplete('brakujący rekord')
    a, d = g['a'], g['d']
    if not (np.isfinite(a) and np.isfinite(d)): raise Incomplete('wartość niefinitywna')
    if abs(a) < A_DEN: return None
    return rr(g)


# ------------------------------------------------------------------ werdykt
def verdict(n_neurons, n_tasks, ciR95, ciC95, ciRs, ciCs, delta=DELTA):
    if n_neurons < MIN_N or n_tasks < MIN_T: return V1
    if ciRs[1] < 0 or ciCs[1] < 0: return V2
    if ciR95[0] > delta and ciC95[0] > delta: return V3
    if ciR95[0] > 0 and ciC95[0] > 0: return V4
    if (-delta < ciRs[0] and ciRs[1] < delta) or (-delta < ciCs[0] and ciCs[1] < delta): return V5
    return V6


def boot(DR, DC, b=B, seed=SEED):
    DR = np.asarray(DR, float); DC = np.asarray(DC, float); n = len(DR); rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(b, n)); mR = np.median(DR[idx], 1); mC = np.median(DC[idx], 1)
    q = lambda m, lo, hi: [float(np.percentile(m, lo)), float(np.percentile(m, hi))]
    return dict(R95=q(mR, 2.5, 97.5), C95=q(mC, 2.5, 97.5), Rs=q(mR, 1.25, 98.75), Cs=q(mC, 1.25, 98.75))


def triples(cells, rec_parent_pred, rec_copy_test, rec_child_pred, cd_only=False):
    """cells: komórki dziecka (z polami rodzica). Zwraca (lista trójek, usunięte, przepływ). rec_*(task, l, n, cls) -> {a,d} | None."""
    out = []; removed = []; flow = dict(cells=0, CM=0, CD=0, copy=0, child_partners=0, complete=0)
    seen = set()
    for z in cells:
        key = (z['task'], z['cls'], z['l'], z['n'])
        if key in seen: raise Incomplete(f'duplikat komórki {key}')
        seen.add(key); flow['cells'] += 1
        if z.get('partner') is None: continue
        flow['CM'] += 1
        if z.get('cd'): flow['CD'] += 1
        if cd_only and not z.get('cd'): continue
        if not z.get('copy_qualifies'): continue
        flow['copy'] += 1
        if not z.get('child_partners'): continue
        flow['child_partners'] += 1
        t, c, l, n = key[0], key[1], key[2], key[3]
        rp = r_def(rec_parent_pred(t, l, n, c)); rq = r_def(rec_parent_pred(t, l, z['partner'], c)); rc = r_def(rec_copy_test(t, l, n, c))
        rch = [r_def(rec_child_pred(t, l, j, c)) for j in z['child_partners']]
        rch_ok = [x for x in rch if x is not None]
        if rp is None or rq is None or rc is None or len(rch_ok) < 2:
            removed.append(dict(cell=list(key), reason='brak mianownika', parent=rp is None, partner=rq is None, copy=rc is None, child_partners_ok=len(rch_ok))); continue
        flow['complete'] += 1
        out.append(dict(task=t, cls=c, l=l, n=n, r_parent=rp, r_partner=rq, r_copy=rc, r_child=float(np.median(rch_ok)), r_child_top1=rch[0],
                        e_own=abs(rp - rc), e_R=abs(rq - rc), e_C=abs(float(np.median(rch_ok)) - rc), cos=z.get('cos'), shared=z.get('shared', False)))
    return out, removed, flow


def per_neuron(tr, key_C='e_C'):
    by = {}
    for x in tr: by.setdefault((x['l'], x['n']), []).append(x)
    ns = sorted(by)
    DR = [float(np.mean([x['e_R'] - x['e_own'] for x in by[k]])) for k in ns]
    DC = [float(np.mean([(x[key_C] if x[key_C] is not None else np.nan) - x['e_own'] for x in by[k]])) for k in ns]
    return ns, DR, DC, by


def contrast(tr, label, key_C='e_C', b=B):
    ns, DR, DC, by = per_neuron(tr, key_C)
    tasks = sorted({x['task'] for x in tr})
    res = dict(label=label, n_neurons=len(ns), n_tasks=len(tasks), tasks=tasks, n_triples=len(tr))
    if not ns: res.update(verdict=V1, status='niewykonane (zbiór pusty)'); return res
    if not (np.all(np.isfinite(DR)) and np.all(np.isfinite(DC))): raise Incomplete('niefinitywne D_n')
    bs = boot(DR, DC, b); res.update(median_DR=float(np.median(DR)), median_DC=float(np.median(DC)), **bs,
                                    D_n=[dict(neuron=f'L{l}N{n}', DR=r, DC=c) for (l, n), r, c in zip(ns, DR, DC)],
                                    sd_DR=float(np.std(DR, ddof=1)) if len(DR) > 1 else None, sd_DC=float(np.std(DC, ddof=1)) if len(DC) > 1 else None,
                                    abs_err=dict(e_own=float(np.median([x['e_own'] for x in tr])), e_R=float(np.median([x['e_R'] for x in tr])), e_C=float(np.median([x['e_C'] for x in tr]))))
    res['verdict'] = verdict(len(ns), len(tasks), bs['R95'], bs['C95'], bs['Rs'], bs['Cs'])
    if res['verdict'] == V2: res['lost_to'] = [k for k, ci in (('R', bs['Rs']), ('C', bs['Cs'])) if ci[1] < 0]
    return res


# ------------------------------------------------------------------ próg wykrywalnego efektu (§6)
def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order): run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj


def boot_p(x, blocks, sign, b=VAL_B, seed=SEED):
    """Jednostronne p bootstrapu grup (blokow) dla średniej w kierunku sign: (#{boot*sign <= 0} + 1)/(b + 1)."""
    x = np.asarray(x, float); bl = np.asarray(blocks); ub = np.unique(bl); ix = [np.where(bl == u)[0] for u in ub]
    rng = np.random.default_rng(seed); pick = rng.integers(0, len(ub), size=(b, len(ub)))
    sums = np.array([x[i].sum() for i in ix]); cnt = np.array([len(i) for i in ix])
    m = sums[pick].sum(1) / cnt[pick].sum(1)
    return float((np.sum(m * sign <= 0) + 1) / (b + 1))


def noise_table(P, R):
    """szum (zadanie, warstwa) = 95. percentyl |efektu w klasie| kontroli kalibracyjnych na SEL."""
    out = {}
    for t in P['tasks']:
        for l in P['layers']:
            v = [abs(g['d']) for (ll, n) in P['calib'] if ll == l for g in R['SEL'][t][f'L{ll}N{n}']['by_class'].values()]
            out[(t, l)] = float(np.percentile(v, 95))
    return out


def validation(P, R, key, m):
    nz = noise_table(P, R); hits = []; rows = []
    for l, n in [tuple(x) for x in P[key]]:
        nm = f'L{l}N{n}'; ps = []; ok = []
        for t in P['tasks']:
            sel = R['SEL'][t][nm]['by_class']; c = max(sorted(sel), key=lambda k: abs(sel[k]['d'])); s = np.sign(sel[c]['d']) or 1.0
            meta = R['meta']['TEST'][t]; dr = np.array(R['TEST'][t][nm]['d_rows']); mk = np.array(meta['cls']) == c
            eff = float(dr[mk].mean()); ps.append(boot_p(dr[mk], np.array(meta['block'])[mk], s)); ok.append(abs(eff) >= m * nz[(t, l)] and np.sign(eff) == s)
            rows.append(dict(neuron=nm, task=t, cls=c, eff_test=eff, noise=nz[(t, l)], p=ps[-1]))
        adj = holm(np.array(ps)); hit = any(o and a < VAL_ALPHA for o, a in zip(ok, adj))
        if hit: hits.append(nm)
    n = len(P[key]); return dict(key=key, m=m, n=n, hits=len(hits), hit_neurons=hits, state='PASS' if len(hits) <= VAL_MAX_HITS else 'FAIL', rows=rows)


def calibration(P, Rp, Rc):
    out = dict(attempt1=dict(parent=validation(P, Rp, 'valid1', M1), child=validation(P, Rc, 'valid1', M1) if Rc else None))
    a1 = out['attempt1']
    if a1['parent']['state'] == 'PASS' and a1['child'] and a1['child']['state'] == 'PASS': out['m'] = M1; out['state'] = 'm = 5 przyjęte'; return out
    if 'valid2' not in P or not Rc: out['m'] = None; out['state'] = 'czeka na podejście 2' if Rc else 'czeka na dziecko'; return out
    out['attempt2'] = dict(parent=validation(P, Rp, 'valid2', M2), child=validation(P, Rc, 'valid2', M2))
    ok = all(v['state'] == 'PASS' for v in out['attempt2'].values()); out['m'] = M2 if ok else None
    out['state'] = 'm = 10 przyjęte' if ok else 'próg nieskalibrowany'; return out


def need_valid2(OUT):
    OUT = Path(OUT); P = json.loads((OUT / 'selection_parent.json').read_text(encoding='utf-8'))
    if 'valid2' in P and all(any(f'L{l}N{n}' in json.loads((OUT / fn).read_text(encoding='utf-8'))['TEST'][P['tasks'][0]] for l, n in P['valid2'][:1]) for fn in ('parent_records.json', 'child_records.json')): return False
    c = calibration(P, json.loads((OUT / 'parent_records.json').read_text(encoding='utf-8')), json.loads((OUT / 'child_records.json').read_text(encoding='utf-8')))
    return c['state'] == 'czeka na podejście 2'


# ------------------------------------------------------------------ pomocnicze
def mcnemar(b, c):
    from math import comb
    n = b + c
    if n == 0: return dict(b=b, c=c, n_disc=0)
    up = lambda k: sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return dict(b=b, c=c, n_disc=n, p_lineage=up(b), p_dla=up(c))


def e4(cells, rec_copy_test, rec_parent_pred):
    one = {}; nsign = 0; nmis = 0
    for z in sorted(cells, key=lambda z: -abs(z['a'])):
        if not z.get('copy_qualifies'): continue
        g = rec_copy_test(z['task'], z['l'], z['n'], z['cls']); gp = rec_parent_pred(z['task'], z['l'], z['n'], z['cls'])
        if g is None or gp is None: continue
        nsign += 1; nmis += int(np.sign(g['d']) != np.sign(z['a_child_sel']))
        one.setdefault((z['l'], z['n']), (np.sign(gp['d']), np.sign(z['a_child_sel']), np.sign(g['d'])))
    b = sum(1 for L, D, T in one.values() if L == T and D != T); c = sum(1 for L, D, T in one.values() if D == T and L != T)
    m = mcnemar(b, c)
    if m['n_disc'] < 10: v = 'ZA MAŁO ROZBIEŻNOŚCI'
    elif m['p_lineage'] < 0.025 and b > c: v = 'PRZEWAGA RODOWODU'
    elif m['p_dla'] < 0.025 and c > b: v = 'PRZEWAGA DLA DZIECKA'
    else: v = 'NIEROZSTRZYGNIĘTE'
    return dict(denominator1_cells=nsign, ablation_sign_ne_dla_sign=nmis, share=nmis / nsign if nsign else None,
                denominator2_neurons=len(one), lineage_ne_dla_child=sum(1 for L, D, T in one.values() if L != D), mcnemar=m, verdict=v)


def corr_null(tr, NP=10000, seed=20261121):
    if len(tr) < 3: return None
    rp = np.array([x['r_parent'] for x in tr]); rc = np.array([x['r_copy'] for x in tr]); tk = np.array([x['task'] for x in tr])
    if np.std(rp) == 0 or np.std(rc) == 0: return None
    obs = float(np.corrcoef(rp, rc)[0, 1]); rng = np.random.default_rng(seed); null = []
    for _ in range(NP):
        q = rp.copy()
        for t in np.unique(tk): mk = tk == t; q[mk] = rng.permutation(q[mk])
        null.append(np.corrcoef(q, rc)[0, 1] if np.std(q) > 0 else 0.0)
    null = np.nan_to_num(np.array(null)); return dict(pearson=obs, null_p95=float(np.percentile(null, 95)), p=float((np.sum(null >= obs) + 1) / (NP + 1)))


# ------------------------------------------------------------------ pełna analiza
def J(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def lookup(R, st):
    def f(t, l, n, c):
        try: return R[st][t][f'L{l}N{n}']['by_class'][c]
        except KeyError: return None
    return f


def analyze(OUT):
    OUT = Path(OUT); res = dict(label='PILOT', prereg='PREREG_E0_sufit_Qwen25_05B.md (freeze/lineage_E0/20261121)')
    try:
        P = J(OUT / 'selection_parent.json'); Rp = J(OUT / 'parent_records.json'); pred = J(OUT / 'pred_E0.json'); fz = J(OUT / 'FROZEN_pred_E0.json')
        if hashlib.sha256(json.dumps(pred['cells'], sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest() != fz['sha256']: raise Incomplete('sha prognoz != FROZEN_pred_E0')
        CS = J(OUT / 'selection_child.json'); Rc = J(OUT / 'child_records.json'); RI = J(OUT / 'identity_records.json'); CK = J(OUT / 'checks.json')
        res['gate'] = J(OUT / 'gate_E0.json'); res['revisions'] = Rp.get('revisions')
        pc = {(z['l'], z['partner']) for z in P['cells'] if z['partner'] is not None}
        share = {}
        for z in P['cells']:
            if z['partner'] is not None: share.setdefault((z['l'], z['partner']), set()).add(z['n'])
        for z in CS['cells']: z['shared'] = z.get('partner') is not None and len(share.get((z['l'], z['partner']), ())) > 1
        fP, fC, fCP = lookup(Rp, 'PRED'), lookup(Rc, 'TEST'), lookup(Rc, 'PRED')
        tr, removed, flow = triples(CS['cells'], fP, fC, fCP)
        res['flow'] = dict(candidates_tasks=len(J(OUT / 'tasks_E0.json')['candidates']), gate_tasks=len(P['tasks']), parent_targets=len(P['targets']),
                           **flow, removed_no_denominator=len(removed), cohort_neurons=len({(x['l'], x['n']) for x in tr}), cohort_tasks=len({x['task'] for x in tr}))
        res['removed'] = removed
        res['main_CM'] = contrast(tr, 'C-M (wynik główny)')
        trd, _, _ = triples(CS['cells'], fP, fC, fCP, cd_only=True)
        cd = contrast(trd, 'C-D (pomocnicze)')
        if cd['n_neurons'] < MIN_N: cd = dict(label='C-D', verdict=f"nietestowalne (n = {cd['n_neurons']})", n_neurons=cd['n_neurons'])
        res['CD'] = cd; res['CD_cos'] = dict(partner_cos=[z['cos'] for z in P['cells'] if z.get('cos') is not None])
        # pomocnicze
        aux = {}
        tr1 = [dict(x, e_C=abs(x['r_child_top1'] - x['r_copy']) if x['r_child_top1'] is not None else None) for x in tr]
        aux['top1_child_partner'] = contrast([x for x in tr1 if x['e_C'] is not None], 'jeden partner dziecka')
        aux['without_shared_partners'] = contrast([x for x in tr if not x['shared']], 'bez partnerów współdzielonych')
        aux['unique_parent_partners'] = len(pc)
        aux['leave_one_task_out'] = {t: contrast([x for x in tr if x['task'] != t], f'bez {t}', b=2000).get('verdict') for t in sorted({x['task'] for x in tr})}
        aux['corr_r'] = corr_null(tr)
        dd = [(fC(z['task'], z['l'], z['n'], z['cls']), fP(z['task'], z['l'], z['n'], z['cls'])) for z in CS['cells'] if z.get('copy_qualifies')]
        dd = [(c['d'], p['d']) for c, p in dd if c and p]
        aux['effect_size'] = dict(median_diff=float(np.median([c - p for c, p in dd])) if dd else None, median_ratio=float(np.median([c / p for c, p in dd if p])) if dd else None, n=len(dd))
        aux['E4'] = e4(CS['cells'], fC, fP)
        res['aux'] = aux
        # kontrole
        K = {}
        fI = lookup(RI, 'PRED'); fIT = lookup(RI, 'TEST'); d1a = []; d1b = []
        for z in pred['cells']:
            gi = fI(z['task'], z['l'], z['n'], z['cls']); gp = fP(z['task'], z['l'], z['n'], z['cls']); gt = fIT(z['task'], z['l'], z['n'], z['cls'])
            if gi is None or gt is None: raise Incomplete('brak rekordu tożsamości')
            ri, rp_ = r_def(gi), r_def(gp); rt = r_def(gt)
            if ri is not None and rp_ is not None: d1a.append(abs(ri - rp_))
            if rt is not None and rp_ is not None: d1b.append(abs(rp_ - rt))
        K['1a_parity'] = dict(n=len(d1a), max=max(d1a) if d1a else None, PASS=bool(d1a) and max(d1a) <= 1e-5)
        K['1b_PRED_TEST'] = dict(n=len(d1b), median=float(np.median(d1b)) if d1b else None, quantiles=[float(np.percentile(d1b, q)) for q in (10, 25, 50, 75, 90)] if d1b else None,
                                 annotation='ograniczona precyzja' if d1b and np.median(d1b) >= DELTA else None)
        K['2_dummy'] = dict(max_abs_d=CK['dummy_max_abs_d'], max_abs_a=CK['dummy_max_abs_a'], mini_model=_mini_status(), PASS=bool(CK['dummy_pass']) and _mini_status() == 'PASS')
        K['3_hf_ref'] = dict(neurons=CK['neurons'], max=CK.get('hf_ref_max'), PASS=bool(CK.get('hf_ref_pass')), stream_atlas_parity=CK.get('stream_atlas_parity'))
        K['4_disjoint'] = disjoint(P, CS, Rp)
        K['5_flow'] = dict(PASS=res['flow']['cells'] > 0, note=None if res['flow']['cells'] else 'niewykonane')
        rc = HERE / 'resume_check.json'; K['6_resume'] = J(rc) if rc.exists() else dict(PASS=False, note='brak resume_check.json')
        K['6_resume']['PASS'] = bool(K['6_resume'].get('PASS'))
        try: selftest(quiet=True); K['7_selftest'] = dict(PASS=True)
        except AssertionError as e: K['7_selftest'] = dict(PASS=False, error=str(e))
        res['checks'] = K; res['checks_PASS'] = all(v.get('PASS') for k, v in K.items() if k != '1b_PRED_TEST')
        res['calibration'] = calibration(P, Rp, Rc)
        res['verdict'] = res['main_CM']['verdict']
        if res['flow']['cohort_neurons'] < MIN_N and P['counts']['neurons_CM'] < MIN_N: res['note_feasibility'] = 'mniej niż 12 celów z partnerem C-M: E0 = test maszynerii; ostrzeżenie dla Yi (widełki ±30% mogą być za ostre)'
    except Incomplete as e:
        res['verdict'] = TECH; res['technical'] = str(e)
    (OUT / 'WYNIK_E0.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(json.dumps(dict(verdict=res['verdict'], checks_PASS=res.get('checks_PASS'), flow=res.get('flow'), calibration=(res.get('calibration') or {}).get('state')), ensure_ascii=False))
    return res


def _mini_status():
    f = HERE / 'mini_model_check.json'
    try: return 'PASS' if J(f).get('PASS') else 'FAIL'
    except Exception: return 'BRAK'


def disjoint(P, CS, Rp):
    tg = {(x['l'], x['n']) for x in P['targets']}; errs = []
    for z in P['cells']:
        if z['partner'] is not None and (z['l'], z['partner']) in tg: errs.append(('partner rodzica jest celem', z['l'], z['partner']))
    for name, cells, key in (('rodzica', P['cells'], 'partner'), ('dziecka', CS['cells'], 'child_partners')):
        u = {}
        for z in cells:
            ps = z.get(key); ps = [ps] if isinstance(ps, int) else (ps or [])
            for j in ps: u.setdefault((z['l'], j), set()).add(z['n'])
            for j in ps:
                if (z['l'], j) in tg: errs.append((f'partner {name} jest celem/kopią', z['l'], j))
        errs += [(f'partner {name} > 2 celów', k) for k, s in u.items() if len(s) > 2]
    grp = {}
    for st in ('SEL', 'PRED', 'TEST'):
        for t, m in Rp['meta'].get(st, {}).items():
            for b in m['block']:
                s = grp.setdefault((t, b), st)
                if s != st: errs.append(('grupa w dwóch zbiorach', t, b))
    return dict(PASS=not errs, errors=errs[:20], n_groups=len(grp))


# ------------------------------------------------------------------ selftest (kontrola 7)
def selftest(quiet=False):
    V = lambda n, t, R, C, Rs=None, Cs=None: verdict(n, t, R, C, Rs or [R[0] - 0.01, R[1] + 0.01], Cs or [C[0] - 0.01, C[1] + 0.01])
    assert V(11, 6, [0.2, 0.3], [0.2, 0.3]) == V1 and V(12, 2, [0.2, 0.3], [0.2, 0.3]) == V1
    assert V(12, 3, [0.2, 0.3], [0.2, 0.3]) == V3
    assert verdict(12, 3, [0.01, 0.04], [0.01, 0.04], [0.0, 0.045], [0.0, 0.045]) == V4  # [0,01;0,04] -> 4 (nie 5: wynik 4 przed 5)
    assert V(12, 3, [0.01, 0.50], [0.01, 0.50]) == V4                                       # szeroki dodatni
    assert V(12, 3, [0.05, 0.12], [0.06, 0.2]) == V4                                        # granica δ: 0,05 nie > δ
    assert V(12, 3, [0.051, 0.12], [0.06, 0.2]) == V3
    assert verdict(12, 3, [0.0, 0.1], [0.1, 0.2], [-0.01, 0.1], [0.09, 0.2]) == V6        # granica 0: 0 nie > 0
    assert verdict(12, 3, [-0.2, -0.1], [0.1, 0.2], [-0.21, -0.09], [0.09, 0.2]) == V2    # przeciwne znaki
    assert verdict(12, 3, [-0.03, 0.03], [-0.2, 0.3], [-0.04, 0.04], [-0.3, 0.4]) == V5
    assert verdict(12, 3, [-0.03, 0.03], [-0.2, 0.3], [-0.05, 0.04], [-0.3, 0.4]) == V6   # -δ nie > -δ
    assert verdict(12, 3, [-0.1, 0.0], [0.1, 0.2], [-0.12, 0.0], [0.09, 0.2]) == V6        # górna = 0 nie < 0
    # potok na sztucznych komórkach: brak mianownika, pusta kohorta, niefinitywne, duplikat
    rng = np.random.default_rng(3)
    def mk(nn, nt, gain, den_bad=0, lose=False):
        cells, Pp, Ct, Cp = [], {}, {}, {}
        for i in range(nn):
            t = f't{i % nt}'; r0 = rng.uniform(-0.5, 0.5); l, n = i, 0
            z = dict(task=t, cls='x', l=l, n=n, partner=1, cd=True, copy_qualifies=True, child_partners=[2, 3, 4], a=1.0, a_child_sel=1.0)
            cells.append(z)
            Pp[(t, l, n)] = dict(a=0.01 if i < den_bad else 1.0, d=1 - r0); Ct[(t, l, n)] = dict(a=1.0, d=1 - r0 - (0.3 if lose else 0))
            if lose: gain = -0.3 + 0.001 * i
            Pp[(t, l, 1)] = dict(a=1.0, d=1 - (r0 + gain + (0.01 * i if gain else 0))); [Cp.__setitem__((t, l, j), dict(a=1.0, d=1 - (r0 - gain - (0.01 * i if gain else 0)))) for j in (2, 3, 4)]
        g = lambda D: (lambda t, l, n, c: D.get((t, l, n)))
        return cells, g(Pp), g(Ct), g(Cp)
    c, a, b, d = mk(20, 4, 0.3); tr, rem, fl = triples(c, a, b, d); r = contrast(tr, 's', b=2000); assert r['verdict'] == V3 and fl['complete'] == 20, r['verdict']
    c, a, b, d = mk(20, 4, 0.3, den_bad=9); tr, rem, fl = triples(c, a, b, d); assert len(rem) == 9 and contrast(tr, 's', b=500)['verdict'] == V1   # 11 po brakach
    c, a, b, d = mk(20, 4, 0.3, den_bad=8); tr, rem, fl = triples(c, a, b, d); assert contrast(tr, 's', b=500)['n_neurons'] == 12
    c, a, b, d = mk(20, 2, 0.3); tr, _, _ = triples(c, a, b, d); assert contrast(tr, 's', b=500)['verdict'] == V1   # 2 zadania
    c, a, b, d = mk(20, 4, 0.0); tr, _, _ = triples(c, a, b, d); assert contrast(tr, 's', b=2000)['verdict'] == V5
    c, a, b, d = mk(20, 4, 0.0, lose=True); tr, _, _ = triples(c, a, b, d); assert contrast(tr, 's', b=2000)['verdict'] == V2
    r = contrast([], 'pusta'); assert r['verdict'] == V1 and 'niewykonane' in r['status']
    c, a, b, d = mk(20, 4, 0.3); c[0]['partner'] = None; tr, _, fl = triples(c, a, b, d); assert fl['complete'] == 19
    c, a, b, d = mk(14, 4, 0.3)
    def bad(t, l, n, cc): return dict(a=float('nan'), d=1.0) if (l, n) == (0, 0) else a(t, l, n, cc)
    try: triples(c, bad, b, d); raise AssertionError('niefinitywne nie dało NIEKOMPLETNE')
    except Incomplete: pass
    try: triples(c + [c[0]], a, b, d); raise AssertionError('duplikat nie dał NIEKOMPLETNE')
    except Incomplete: pass
    try: triples(c, lambda *x: None, b, d); raise AssertionError('brak rekordu nie dał NIEKOMPLETNE')
    except Incomplete: pass
    # partner dziecka z brakiem mianownika: mediana z 2 pozostałych
    c, a, b, d = mk(14, 4, 0.3)
    d2 = lambda t, l, n, cc: dict(a=0.0, d=1.0) if n == 4 else d(t, l, n, cc)
    tr, rem, _ = triples(c, a, b, d2); assert len(tr) == 14 and not rem
    d3 = lambda t, l, n, cc: dict(a=0.0, d=1.0) if n in (3, 4) else d(t, l, n, cc)
    tr, rem, _ = triples(c, a, b, d3); assert len(tr) == 0 and len(rem) == 14
    # rozłączność wyników: każde wejście -> dokładnie jedna etykieta
    for _ in range(2000):
        x = sorted(rng.uniform(-0.2, 0.2, 2)); y = sorted(rng.uniform(-0.2, 0.2, 2))
        v = verdict(int(rng.integers(10, 15)), int(rng.integers(2, 5)), x, y, [x[0] - 0.01, x[1] + 0.01], [y[0] - 0.01, y[1] + 0.01])
        assert v in (V1, V2, V3, V4, V5, V6)
    # Holm, bootstrap p
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    assert boot_p(np.ones(30) + rng.normal(0, 0.01, 30), np.repeat(np.arange(10), 3), 1.0, b=2000) < 0.001
    assert boot_p(rng.normal(0, 1, 30), np.repeat(np.arange(10), 3), 1.0, b=2000) > 0.01
    if not quiet: print('ANALYZE SELFTEST OK')
    return True


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['--selftest']: selftest()
    elif len(a) == 1: analyze(a[0])
    else: sys.exit(__doc__)
