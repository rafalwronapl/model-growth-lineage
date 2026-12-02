"""POST HOC (requested 2026-11-18 after Stage A): recall of child atlas C under map variants.
(a) confirmed parent entries -> old slot (all mapped child layers)
(b) (a) + width twin (Qwen2.5: n+13824; Qwen3: n+17408 for n<8192)
(c) (b) + old+twin of UNCONFIRMED parent candidates (whole parent candidate list)
Also classifies every C entry missed under (b). Reads JSON only.
Twin slots of confirmed parents were frozen in prediction.json (secondary, slot 'twin') before the test
(frozen_at 2026-11-11 / 2026-11-15) -> variant (b) is partly prospective; the recall framing is post hoc.
"""
import json, pathlib, re
R = pathlib.Path(__file__).resolve().parents[2]; H = R/'analysis/atlas/heavy_1110'
def cl25(l): return [l] if l < 16 else ([l, l+16] if l < 32 else [l+16])
def cl3(l): return [l] if l < 8 else ([l, l+24] if l < 32 else [l+24])
PAIRS = {'Qwen2.5_14B_to_32B': ('I', 'Qwen2.5-14B', 'Qwen2.5-32B', cl25, 13824, 27648),
         'Qwen3_14B_to_32B': ('I_qwen3', 'Qwen3-14B', 'Qwen3-32B', cl3, 17408, 25600)}
pn = lambda s: tuple(map(int, re.match(r'L(\d+)N(\d+)', s).groups()))
out = {'status': 'POST HOC', 'script': 'analysis/atlas_transfer_full_20261118/stageA_twin_variants.py', 'pairs': {}}
for name, (d, par, ch, CL, FP, FC) in PAIRS.items():
    tw = lambda n: n+FP if n < FC-FP else None
    A14 = json.load(open(H/d/f'{par}_atlasI.json')); A32 = json.load(open(H/d/f'{ch}_atlasI.json'))
    C = {(k.split('|')[0], k.split('|')[1]): v['effect'] for k, v in A32['results'].items() if v['confirmed']}
    pconf = {(k.split('|')[0], k.split('|')[1]) for k, v in A14['results'].items() if v['confirmed']}
    pall = {(t, c[1]) for t, cs in A14['candidates'].items() for c in cs}
    def mapped(entries, twin):
        S = set()
        for t, s in entries:
            l, n = pn(s)
            for c in CL(l):
                S.add((t, f'L{c}N{n}'))
                if twin and tw(n) is not None: S.add((t, f'L{c}N{tw(n)}'))
        return S
    V = {'a_old': mapped(pconf, False), 'b_old_twin': mapped(pconf, True), 'c_plus_unconfirmed': mapped(pall, True)}
    res = {k: dict(n_mapped=len(S), hits=len(S & set(C)), n_C=len(C), recall=len(S & set(C))/len(C),
                   recovered=sorted(f'{t}|{n}' for t, n in S & set(C))) for k, S in V.items()}
    cls = []
    for (t, s), e in sorted(C.items(), key=lambda x: -abs(x[1])):
        if (t, s) in V['b_old_twin']: continue
        c, n = pn(s); slot = 'twin' if n >= FP else 'old'; pidx = n-FP if n >= FP else n
        players = [l for l in range(200) if c in CL(l)]
        pk = [(t, f'L{l}N{pidx}') for l in players]
        if any(k in pconf for k in pk): why = 'confirmed parent, mapped elsewhere'
        elif any(k in pall for k in pk): why = 'parent candidate, not confirmed'
        elif any((tt, s2) in pall for tt in A14['candidates'] for _, s2 in pk): why = 'parent candidate on another task only'
        else: why = 'index not among parent candidates'
        cls.append(dict(task=t, neuron=s, effect=e, slot=slot, parent_index=[x[1] for x in pk], cls=why))
    out['pairs'][name] = dict(variants=res, missed_under_b=cls)
json.dump(out, open(pathlib.Path(__file__).with_name('stageA_twin_variants.json'), 'w'), indent=1)
for k, v in out['pairs'].items():
    print(k, {x: (y['hits'], y['n_C'], round(y['recall'], 3), y['n_mapped']) for x, y in v['variants'].items()})
    for m in v['missed_under_b']: print('   ', m['task'], m['neuron'], round(m['effect'], 3), m['slot'], m['parent_index'], m['cls'])
