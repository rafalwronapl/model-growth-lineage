"""Correction to stageA_2pairs.py l.38-40 (Fable FABLE_BLEDY_CALOSCI K1, 2026-11-18).
Old script compared predicted sign with the child's OVERALL atlas effect. Here: sign on the quantity that confirmed the entry
(class effect of the parent's eval_cls in the child atlas by_class, and dominant class), plus which branch of the atlas rule
(overall vs class) confirmed each P and C entry, and margin to the 0.25 threshold. Reads JSON only, no models.
Old output stageA_2pairs.json is kept unchanged."""
import json, pathlib
R = pathlib.Path(__file__).resolve().parents[2]; H = R/'analysis/atlas/heavy_1110'
PAIRS = {'Qwen2.5_14B_to_32B': ('I', 'Qwen2.5-14B', 'Qwen2.5-32B'), 'Qwen3_14B_to_32B': ('I_qwen3', 'Qwen3-14B', 'Qwen3-32B')}
def branch(v):
    e, cm, a = v['effect'], v['ctrl_max'], v['sign_agree']
    ov = abs(e) >= 0.25 and abs(e) >= 10*cm and a >= 0.8
    cl = max(abs(x) for x in v['by_class'].values()) >= max(0.25, 10*cm)
    return 'both' if ov and cl else 'overall' if ov else 'class' if cl else 'none'
def sg(x): return 1 if x > 0 else -1
out = {'meta': {'script': 'analysis/atlas_transfer_full_20261118/stageA_sign_class.py', 'corrects': 'stageA_2pairs.py l.38-40 (sign vs overall effect)'}, 'pairs': {}}
for name, (d, par, ch) in PAIRS.items():
    A14 = json.load(open(H/d/f'{par}_atlasI.json')); A32 = json.load(open(H/d/f'{ch}_atlasI.json')); res = json.load(open(H/d/'result.json'))
    C = {tuple(k.split('|')[:2]): v for k, v in A32['results'].items() if v['confirmed']}
    P = {(p['task'], p['child']): p for p in res['primary']}
    Pbr = {}
    for k, v in A14['results'].items():
        if v['confirmed']: Pbr[k] = branch(v)
    rows = []
    for k in sorted(set(P) & set(C)):
        p, v = P[k], C[k]; bc = v['by_class']; dom = max(bc, key=lambda c: abs(bc[c]))
        ev = bc.get(p['eval_cls'])
        rows.append(dict(task=k[0], child=k[1], pred_sign=p['sign'], eval_cls=p['eval_cls'], branch_child=branch(v),
                         overall=v['effect'], eval_cls_effect=ev, dom_cls=dom, dom_effect=bc[dom],
                         sign_overall=p['sign'] == sg(v['effect']), sign_eval_cls=(None if ev is None else p['sign'] == sg(ev)),
                         sign_dom=p['sign'] == sg(bc[dom]), dom_margin_over_025=abs(bc[dom]) - 0.25))
    cnt = lambda key: [sum(1 for r in rows if r[key]), sum(1 for r in rows if r[key] is not None)]
    brC = [branch(v) for v in C.values()]
    out['pairs'][name] = dict(n_PC=len(rows), sign_overall=cnt('sign_overall'), sign_eval_cls=cnt('sign_eval_cls'), sign_dom=cnt('sign_dom'),
        C_branch={b: brC.count(b) for b in ('overall', 'class', 'both')},
        C_class_only_share=brC.count('class')/len(brC),
        parent_confirmed_branch={b: list(Pbr.values()).count(b) for b in ('overall', 'class', 'both')},
        PC_branch={b: sum(r['branch_child'] == b for r in rows) for b in ('overall', 'class', 'both')},
        PC_dom_margin_lt_0_10=sum(r['dom_margin_over_025'] < 0.10 for r in rows), rows=rows)
json.dump(out, open(pathlib.Path(__file__).with_name('stageA_sign_class.json'), 'w'), indent=1)
for k, v in out['pairs'].items(): print(k, {x: v[x] for x in v if x != 'rows'})
