"""EKSPLORACYJNE: linia bazowa znaku bez rodowodu (definicje: DEFINICJE.md). Bez forwardów."""
import json, math, os, sys
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[2] / 'analysis' / 'atlas'
OUT = Path(__file__).resolve().parent
sg = lambda x: (x > 0) - (x < 0)

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]

def frac(k, n): return dict(k=k, n=n, rate=round(k / n, 3) if n else None, wilson95=wilson(k, n))
res = {}
pairs = {'Qwen2.5': ('heavy_1110/I', 'Qwen2.5-32B_atlasI.json', 'primary'),
         'Qwen3': ('heavy_1110/I_qwen3', 'Qwen3-32B_atlasI.json', 'primary'),
         'Qwen3.5': ('heavy_1116/I35', None, 'robust')}
for name, (d, atlas, key) in pairs.items():
    r = json.load(open(R / d / 'result.json', encoding='utf-8'))
    prim = r['primary'] if key == 'primary' else r['gate']['robust']['primary']
    rec = dict(B0=dict(hits=sum(bool(p['hit']) for p in prim), sign_ok=sum(bool(p['sign_ok']) for p in prim), n=len(prim)))
    if key == 'robust':
        fa = r['gate']['all']['primary']; rec['B0_full'] = dict(hits=sum(bool(p['hit']) for p in fa), sign_ok=sum(bool(p['sign_ok']) for p in fa), n=len(fa))
    # B2: LOO task-majority of observed child effect signs
    P = [(p['task'], sg(p['eff']), p['sign']) for p in prim]
    k2 = kg = 0
    for i, (t, s, _) in enumerate(P):
        oth = [x[1] for j, x in enumerate(P) if j != i and x[0] == t]
        c = sum(oth); glob = sum(x[1] for j, x in enumerate(P) if j != i)
        pred = sg(c) if c else (sg(glob) or 1)
        k2 += pred == s; kg += (sg(glob) or 1) == s
    rec['B2_task_majority_LOO'] = frac(k2, len(P)); rec['B2g_global_majority_LOO'] = frac(kg, len(P))
    rec['observed_sign_counts'] = dict(Counter(x[1] for x in P))
    rec['predicted_sign_counts'] = dict(Counter(x[2] for x in P))
    # B1: child's own DLA screen
    if atlas:
        a = json.load(open(R / d / atlas, encoding='utf-8'))
        al = ok = big = bigok = cf = cfok = 0; rows = []
        for t, cs in a['candidates'].items():
            for typ, nid, v in cs:
                if typ != 'dla': continue
                x = a['results'].get(f'{t}|{nid}|dla')
                if x is None: continue
                good = (-sg(v)) == sg(x['effect'])
                al += 1; ok += good
                if abs(x['effect']) > x['ctrl_max']: big += 1; bigok += good
                if x.get('confirmed'): cf += 1; cfok += good
                rows.append(dict(task=t, n=nid, dla=v, eff=x['effect'], ctrl_max=x['ctrl_max'], confirmed=x.get('confirmed'), agree=bool(good)))
        rec['B1_child_dla_all'] = frac(ok, al); rec['B1_child_dla_eff_gt_ctrl'] = frac(bigok, big); rec['B1_child_dla_confirmed'] = frac(cfok, cf)
        rec['B1_rows'] = rows
    res[name] = rec
    json.dump(res, open(OUT / 'baseline.json', 'w', encoding='utf-8'), indent=1)  # zapis po każdej parze
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'B1_rows'} for k, v in res.items()}, indent=1))
