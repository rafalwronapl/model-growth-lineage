"""EKSPLORACYJNE, post hoc, 0 forwardow (25.11.2026, Claude).
(1) Lista rodzica vs przesiew dziecka przy tym samym budzecie ablacji (Astra 25.11), Qwen2.5-14B->32B, ramie N.
(2) Pulap powtarzalnosci recallu: przesiew-vs-przesiew na polowkach wierszy TEST (podzial po blokach).
Zrodla: ../atlas_transfer_prospective_old_20261119/{pred_Qwen2.5_N.json,child_Qwen2.5_N.json,run_Qwen2.5/raw_childN_*.npz,
run_Qwen2.5/child_atlas_candidates.json}. Regula potwierdzenia = analyze.confirmed (TH 0,25, MULT 10, znak 0,8).
Uruchom: python budget_ceiling.py  -> result.json (zapis po kazdej czesci)."""
import json, math, sys, random
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'atlas_transfer_prospective_old_20261119'
sys.path.insert(0, str(SRC))
import analyze as AN  # tylko confirmed()/cp(); plik zamrozony, nie zmieniany
OUT = HERE / 'result.json'
res = {}
def dump(): OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
def key(l, n): return f'L{l}N{n}'
pred = json.load(open(SRC / 'pred_Qwen2.5_N.json', encoding='utf-8'))
child = json.load(open(SRC / 'child_Qwen2.5_N.json', encoding='utf-8'))
cand = json.load(open(SRC / 'run_Qwen2.5/child_atlas_candidates.json', encoding='utf-8'))['cand']
M = child['measured']; C = set(child['atlas_C'])
raw = {t: dict(np.load(SRC / f'run_Qwen2.5/raw_childN_{t}.npz', allow_pickle=True)) for t in cand}
def record(r, name, ctrl, idx=None):
    b = r['base']; d = r[name] - b; cls = r['_cls']
    if idx is not None: d = d[idx]; cls = cls[idx]
    by = {}
    for c, v in zip(cls, d): by.setdefault(str(c), []).append(float(v))
    e = float(d.mean())
    return dict(effect=e, by_class={c: float(np.mean(v)) for c, v in by.items()}, sign_agree=float(np.mean(np.sign(d) == np.sign(e))), ctrl_max=ctrl)
def ctrl(r, pref, idx=None):
    return max([abs(record(r, n, 0.0, idx)['effect']) for n in r if n.startswith(pref)], default=0.0)
# ---------------- lista rodzica P (jak H-N1(a): stratum A, parent_confirmed, slot old)
P = {}
for u in pred['units']:
    if u['stratum'] == 'A' and u['parent_confirmed']:
        for s in u['child_slots']:
            if s['slot'] == 'old': P[f"{u['task']}|{s['neuron']}"] = abs(u['eff_main'])
hitP = {k: AN.confirmed(M[k]) for k in P}
# lista dziecka: 56 kandydatow; porzadek wewnatrz zadania nieustalony w PREREG -> wartosc oczekiwana przy losowym porzadku
Ck = {t: [f'{t}|{key(l, n)}' for _, l, n in v] for t, v in cand.items()}
tasks = sorted(Ck)
# (1a) budzet dopasowany per zadanie: k_t = |P_t|
rows = []; expC = 0.0; hP = 0; kk = 0; hits_union = set()
union = {k for k in M if '|joint|' not in k and AN.confirmed(M[k])} | C   # wszystko potwierdzone u dziecka wsrod zmierzonych
for t in tasks:
    pt = [k for k in P if k.startswith(t + '|')]; kt = len(pt); nt = len(Ck[t]); ct = sum(k in C for k in Ck[t])
    e = kt * ct / nt if nt else 0.0; h = sum(hitP[k] for k in pt)
    rows.append(dict(task=t, k=kt, parent_hits=h, child_list_n=nt, child_list_hits=ct, child_expected_hits_at_k=round(e, 3), union_confirmed=sum(x.startswith(t + '|') for x in union)))
    expC += e; hP += h; kk += kt
# rozklad dokladny trafien listy dziecka przy losowym porzadku (splot hipergeometryczny)
dist = {0: 1.0}
for t in tasks:
    pt = sum(k.startswith(t + '|') for k in P); nt = len(Ck[t]); ct = sum(k in C for k in Ck[t]); kt = min(pt, nt)
    hg = {x: math.comb(ct, x) * math.comb(nt - ct, kt - x) / math.comb(nt, kt) for x in range(0, min(ct, kt) + 1)}
    nd = {}
    for a, pa in dist.items():
        for b, pb in hg.items(): nd[a + b] = nd.get(a + b, 0) + pa * pb
    dist = nd
p_child_ge = sum(p for x, p in dist.items() if x >= hP)
res['matched_budget_per_task'] = dict(budget=kk, parent_hits=hP, parent_ci=AN.cp(hP, kk), child_expected_hits=round(expC, 2),
    P_child_hits_ge_parent=round(p_child_ge, 4), per_task=rows, union_confirmed_total=len(union),
    note='lista dziecka w losowym porzadku wewnatrz zadania (PREREG nie ustalil rankingu kandydatow); zadania bez prognoz rodzica dostaja budzet 0')
res['full_lists'] = dict(parent=dict(n=len(P), hits=sum(hitP.values()), ci=AN.cp(sum(hitP.values()), len(P))),
    child=dict(n=sum(map(len, Ck.values())), hits=len(C), ci=AN.cp(len(C), sum(map(len, Ck.values())))),
    union_denominator=len(union), parent_recall_union=AN.cp(sum(hitP.values()), len(union)), child_recall_union=AN.cp(len(C), len(union)),
    both_lists_union=len(({k for k in P if hitP[k]}) | C))
dump()
# (1b) krzywa globalna: rodzic wg |e_p| malejaco, dziecko wg rangi (DLA/CON naprzemiennie) - porzadek post hoc, opisowo
sc = np.load(SRC / 'run_Qwen2.5/scores_childN.npz')
def crank(t, l, n, s):
    a = sc[f'{s}_{t}']; v = np.abs(a[l, n]) if s == 'dla' else a[l, n]
    arr = np.abs(a).ravel() if s == 'dla' else a.ravel()
    return int((arr > v).sum())
corder = sorted([(crank(t, l, n, s), f'{t}|{key(l, n)}') for t, v in cand.items() for s, l, n in v])
porder = sorted(P, key=lambda k: -P[k])
curve = []
for k in range(1, len(P) + 1):
    curve.append(dict(k=k, parent=sum(hitP[x] for x in porder[:k]), child=sum(x in C for _, x in corder[:k])))
res['curve_global_posthoc'] = curve; dump()
# (2) pulap: polowki po blokach; C_A na polowce A (kontrole actrl z A), C_B na B; recall C_A wzgl. C_B oraz P (slot, kontrole rand z B) wzgl. C_B
rng = random.Random(20261125); R = 200; recs = []
for it in range(R):
    CA, CB, PB = set(), set(), set()
    for t in tasks:
        r = raw[t]; bl = sorted(set(r['_blocks'])); rng.shuffle(bl); A = set(bl[:len(bl) // 2])
        ia = np.array([b in A for b in r['_blocks']]); ib = ~ia
        for half, S in ((ia, CA), (ib, CB)):
            acm = ctrl(r, 'actrl', half)
            for k in Ck[t]:
                if AN.confirmed(record(r, 'cand|' + k.split('|')[1], acm, half)): S.add(k)
        rcm = ctrl(r, 'rand|', ib)
        for k in P:
            if k.startswith(t + '|') and AN.confirmed(record(r, 'slot|' + k.split('|')[1], rcm, ib)): PB.add(k)
    recs.append(dict(nA=len(CA), nB=len(CB), screen_recall=(len(CA & CB) / len(CB)) if CB else None,
                     parent_recall=(len(set(P) & CB) / len(CB)) if CB else None, parent_prec_B=len(PB) / len(P)))
    if it % 50 == 49: res['split_half'] = dict(R=it + 1, partial=True); dump()
def q(v): v = sorted(x for x in v if x is not None); return dict(median=v[len(v) // 2], q025=v[int(.025 * len(v))], q975=v[int(.975 * len(v)) - 1], n=len(v))
d = [r['screen_recall'] - r['parent_recall'] for r in recs if r['screen_recall'] is not None]
res['split_half'] = dict(R=R, unit='polowa blokow TEST na zadanie, losowo; potwierdzenie i kontrole liczone w polowce',
    nC_half=q([r['nA'] for r in recs]), screen_vs_screen_recall=q([r['screen_recall'] for r in recs]),
    parent_vs_screenB_recall=q([r['parent_recall'] for r in recs]), diff_screen_minus_parent=q(d),
    frac_parent_ge_screen=sum(x <= 0 for x in d) / len(d), parent_precision_on_B=q([r['parent_prec_B'] for r in recs]),
    note='polowa wierszy = wiecej szumu niz pelny przesiew; pulap dla pelnego n jest raczej wyzszy (dolne oszacowanie)')
dump(); print(json.dumps({k: v for k, v in res.items() if k != 'curve_global_posthoc'}, indent=1, ensure_ascii=False)[:4000])
print('curve', [(c['k'], c['parent'], c['child']) for c in curve])
