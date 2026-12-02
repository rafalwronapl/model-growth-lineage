"""EKSPLORACYJNE B1': DLA dziecka (27B, pass1 z partial.pt przerwanego atlasu) dla kopii I35. Tylko odczyt."""
import json, sys
from pathlib import Path
import torch, numpy as np
R = Path(__file__).resolve().parents[2] / 'analysis' / 'atlas' / 'heavy_1116' / 'I35'
OUT = Path(__file__).resolve().parent
st = torch.load(R / 'Qwen3.5-27B_atlasI35.partial.pt', weights_only=False, map_location='cpu')
info = dict(stage=st.get('stage'), l=st.get('l'), sig=st.get('sig'), keys=list(st.keys()))
print(info)
out = dict(info=info)
if 'DLA' in st:
    D = st['DLA']; out['dla_tasks'] = list(D.keys())
    r = json.load(open(R / 'result.json', encoding='utf-8'))
    rows = []
    for gate in ('all', 'robust'):
        k = 0; n = 0
        for p in r['gate'][gate]['primary']:
            t, l, c = p['task'], p['cl'], p['cn']
            if t not in D or (st['stage'] == 'pass1' and l > st['l']): continue
            v = float(D[t][l, c]); pred = -np.sign(v); s = np.sign(p['eff'])
            n += 1; k += int(pred == s)
            if gate == 'all': rows.append(dict(task=t, child=p.get('child', f'L{l}N{c}'), dla_raw=v, eff=p['eff'], parent_sign=p['sign'], dla_pred=int(pred), agree=bool(pred == s)))
        out[f'B1prime_{gate}'] = dict(k=k, n=n)
    out['rows'] = rows
json.dump(out, open(OUT / 'b1prime_i35.json', 'w', encoding='utf-8'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != 'info'}, indent=1, default=str))
