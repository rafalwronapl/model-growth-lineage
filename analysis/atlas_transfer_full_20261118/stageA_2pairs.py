"""Stage A (brief docs/CODEX_TEST_PRZENIESIENIA_ATLASU_2026-11-18.md) for Qwen2.5 14B->32B and Qwen3 14B->32B.
Reads existing JSON only (no models). Unit = (task, child neuron).
P  = primary predictions of Test I / I3 (parent entries confirmed by stream_atlas rule, mapped to old slot).
P+ = P plus twin slots (secondary slot=='twin') - sensitivity.
C  = child atlasI entries with confirmed==True (stream_atlas.py l.201 rule, frozen).
"""
import json, pathlib
R = pathlib.Path(__file__).resolve().parents[2]
H = R/'analysis/atlas/heavy_1110'
PAIRS = {'Qwen2.5_14B_to_32B': ('I', 'Qwen2.5-14B', 'Qwen2.5-32B'),
         'Qwen3_14B_to_32B': ('I_qwen3', 'Qwen3-14B', 'Qwen3-32B')}
def atlas_rule(e, cm): return bool(abs(e) >= 0.25 and abs(e) >= 10*cm)
out = {'meta': {'script': 'analysis/atlas_transfer_full_20261118/stageA_2pairs.py',
                'unit': '(task, child neuron); confirmation rule from atlas/stream_atlas.py l.201',
                'note': 'atlas = per-task candidate screen (52 candidates, 8 held-out tasks), not all model functions'}, 'pairs': {}}
for name, (d, par, ch) in PAIRS.items():
    A14 = json.load(open(H/d/f'{par}_atlasI.json')); A32 = json.load(open(H/d/f'{ch}_atlasI.json'))
    res = json.load(open(H/d/'result.json')); pred = json.load(open(H/d/'prediction.json'))
    tasks = sorted(A32['candidates'])
    comp = dict(same_tasks=sorted(A14['candidates']) == tasks,
                same_rows_digest_parent_child='rows digest frozen in prediction.json, both atlases per_task=48 split=hash battery=3',
                params_parent=dict(K=A14['K'], n_ctrl=A14['n_ctrl'], per_task=A14['per_task'], split=A14['split_mode'], battery=A14['battery_version']),
                params_child=dict(K=A32['K'], n_ctrl=A32['n_ctrl'], per_task=A32['per_task'], split=A32['split_mode'], battery=A32['battery_version']),
                split_info_equal=A14['split_info'] == A32['split_info'])
    C = {}
    for k, v in A32['results'].items():
        if v['confirmed']:
            t, n, src = k.split('|'); C[(t, n)] = dict(effect=v['effect'], by_class=v['by_class'], ctrl_max=v['ctrl_max'], src=src, sign_agree=v['sign_agree'])
    cand_child = {(t, c[1]) for t, cs in A32['candidates'].items() for c in cs}
    P = {(p['task'], p['child']): p for p in res['primary']}
    Pplus = dict(P); 
    for s in res['secondary']:
        if s['slot'] == 'twin': Pplus.setdefault((s['task'], s['child']), s)
    def stats(P):
        inter = sorted(set(P) & set(C))
        sign = []
        for k in inter:
            ps = P[k]['sign']; ce = C[k]['effect']
            # dominant-class effect if overall small (atlas by_class branch)
            sign.append(ps == (1 if ce > 0 else -1))
        p_in_cand = sum(k in cand_child for k in P)
        p_rule = sum(atlas_rule(P[k]['eff'], P[k]['ctrl_max']) for k in P if 'eff' in P[k])
        miss = sorted(set(C) - set(P), key=lambda k: -abs(C[k]['effect']))
        return dict(n_P=len(P), n_C=len(C), n_PC=len(inter),
                    precision_vs_C=len(inter)/len(P) if P else None, recall_C_by_P=len(inter)/len(C) if C else None,
                    sign_agree_PC=(sum(sign)/len(sign) if sign else None), sign_agree_PC_counts=[sum(sign), len(sign)],
                    P_in_child_candidate_list=p_in_cand,
                    P_passing_atlas_size_rule_in_TestI=p_rule, P_hit_TestI=sum(bool(P[k].get('hit', P[k].get('hit_noholm'))) for k in P),
                    intersection=[f'{t}|{n}' for t, n in inter],
                    C_minus_P=[dict(task=t, neuron=n, effect=C[(t, n)]['effect'], by_class=C[(t, n)]['by_class'], src=C[(t, n)]['src']) for t, n in miss],
                    per_task={t: dict(P=sum(k[0] == t for k in P), C=sum(k[0] == t for k in C), PC=sum(k[0] == t for k in inter)) for t in tasks})
    out['pairs'][name] = dict(parent=par, child=ch, files=dict(parent_atlas=f'analysis/atlas/heavy_1110/{d}/{par}_atlasI.json',
              child_atlas=f'analysis/atlas/heavy_1110/{d}/{ch}_atlasI.json', result=f'analysis/atlas/heavy_1110/{d}/result.json',
              prediction=f'analysis/atlas/heavy_1110/{d}/prediction.json'),
              map_rule=pred['rule'], comparability=comp,
              n_parent_confirmed=sum(v['confirmed'] for v in A14['results'].values()),
              P_primary=stats(P), P_plus_twins=stats(Pplus),
              cost=dict(status='not comparably measured', recorded=res['summary']['cost'],
                        reason='atlas*_seconds = last stream_atlas call time.time()-t0, may cover only last resume; sleep 22790 s errata (docs/audyty_2026-11-15/ERRATA_I3_predykcja.md); forward_calls.jsonl not parsed (Stage C)'))
    json.dump(out, open(pathlib.Path(__file__).with_name('stageA_2pairs.json'), 'w'), indent=1)
print(json.dumps({k: {kk: {x: v[kk][x] for x in ('n_P','n_C','n_PC','precision_vs_C','recall_C_by_P','sign_agree_PC_counts','P_in_child_candidate_list','P_passing_atlas_size_rule_in_TestI','P_hit_TestI','per_task')} for kk in ('P_primary','P_plus_twins')} for k, v in out['pairs'].items()}, indent=1))
for k,v in out['pairs'].items(): print(k, v['comparability']['same_tasks'], v['comparability']['split_info_equal'], v['n_parent_confirmed']); [print('  miss',m['task'],m['neuron'],round(m['effect'],3),m['src']) for m in v['P_primary']['C_minus_P']]
