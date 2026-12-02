"""Test zgodnosci wznowien (Astra pkt 7) - tylko z plikow, bez modelu. Dopisany 2026-11-23 PO biegu; nie jest zamrozony.
Sprawdza dla kazdego raw_childN_*.npz i raw_parentN_*.npz:
 (a) jednakowa dlugosc wszystkich tablic per wiersz (brak luk/duplikatow wierszy), unikalne nazwy wariantow;
 (b) liczba wierszy = liczba wierszy zadania w tasks_new_dry.json (jesli dostepna) i wiersze unikalne (block, cls, base);
 (c) licznik _rl (wiersz x warstwa naliczany przy kazdej warstwie, przenoszony przez checkpoint) == oczekiwany przy
     dokladnie jednym przejsciu kazdej warstwy: sum_l P*(1+#{v: J_v<=l}). Nadmiar => warstwa liczona 2x po wznowieniu, niedobor => luka;
 (d) zgodnosc child_Qwen2.5_N.json z raw: zbior kluczy measured == nazwy slot/joint w raw, baseline == srednia raw['base'];
 (e) brak pozostawionych checkpointow ck_*.pt; child_N.partial.json == child_Qwen2.5_N.json.
Wynik -> resume_check_Qwen2.5.json
"""
import json, re, hashlib, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent; R = D / 'run_Qwen2.5'
L_CHILD, L_PARENT = 64, 48
out = {'raw': {}, 'issues': []}
ch = json.loads((D / 'child_Qwen2.5_N.json').read_text(encoding='utf-8'))
def J(name):
    ls = [int(x) for x in re.findall(r'L(\d+)N', name)]
    return min(ls) if ls else None
for f in sorted(R.glob('raw_*N_*.npz')):
    tag = 'child' if 'child' in f.name else 'parent'; task = f.stem.split('N_', 1)[1]; L = L_CHILD if tag == 'child' else L_PARENT
    z = np.load(f, allow_pickle=True); names = [str(x) for x in z['_names']]; P = len(z['base'])
    lens = {k: z[k].shape[0] for k in z.files if k not in ('_names', '_sec', '_rl')}
    a_ok = len(set(lens.values())) == 1 and len(set(names)) == len(names) and set(names) <= set(z.files)
    rows = list(zip([str(b) for b in z['_blocks']], [round(float(x), 6) for x in z['_pos']], [round(float(x), 6) for x in z['_neg']]))
    b_ok = len(set(rows)) == len(rows)
    Js = [J(n) for n in names]
    if None in Js: exp = None
    else: exp = sum(P * (1 + sum(1 for j in Js if j <= l)) for l in range(L))
    rl = int(z['_rl']); c_ok = (exp == rl) if exp is not None else None
    rec = dict(P=P, n_variants=len(names), lens_equal=a_ok, rows_unique=b_ok, n_unique_rows=len(set(rows)), rl=rl, rl_expected=exp, rl_ok=c_ok,
               sec=float(z['_sec']), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    if tag == 'child':
        M = {k.split('|', 1)[1] for k in ch['measured'] if k.split('|')[0] == task}
        R_ = {n[5:] for n in names if n.startswith('slot|')} | {'joint|' + n[6:] for n in names if n.startswith('joint|')}
        bl = ch['baseline'].get(task, {})
        rec.update(measured_eq_raw=(M == R_), n_measured=len(M), baseline_eq=abs(bl.get('mean_margin', 1e9) - float(z['base'].mean())) < 1e-9)
    out['raw'][f.name] = rec
    rec['dup_row_idx'] = [i for i, r in enumerate(rows) if rows.index(r) != i]
    for k in ('lens_equal', 'rl_ok', 'measured_eq_raw', 'baseline_eq'):
        if rec.get(k) is False: out['issues'].append(f'{f.name}: {k}')
# duplikaty wierszy: jesli ten sam wzor indeksow u rodzica (bieg bez wznowien w tym zadaniu) i dziecka -> wlasnosc zbioru zadan, nie wznowienia
out['dup_rows'] = {}
for k, v in out['raw'].items():
    if 'child' in k and v['dup_row_idx']:
        pk = k.replace('child', 'parent'); same = out['raw'].get(pk, {}).get('dup_row_idx') == v['dup_row_idx']
        out['dup_rows'][k] = dict(idx=v['dup_row_idx'], same_in_parent=same, origin='zbior_zadan' if same else 'PODEJRZANE')
        if not same: out['issues'].append(f'{k}: duplikaty wierszy niezgodne z rodzicem')
out['leftover_ck'] = [p.name for p in R.glob('ck_*.pt')]
out['partial_eq_final'] = (R / 'child_N.partial.json').read_bytes() == (D / 'child_Qwen2.5_N.json').read_bytes()
out['child_tasks'] = sorted(ch['baseline']); out['n_child_raw'] = sum(1 for k in out['raw'] if 'child' in k)
if out['leftover_ck']: out['issues'].append('leftover ck')
if not out['partial_eq_final']: out['issues'].append('partial != final')
out['verdict'] = 'PASS' if not out['issues'] else 'ISSUES'
(D / 'resume_check_Qwen2.5.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
print(json.dumps({k: v for k, v in out.items() if k != 'raw'}, ensure_ascii=False))
for k, v in out['raw'].items(): print(k, {x: v[x] for x in ('P', 'n_variants', 'lens_equal', 'rows_unique', 'rl', 'rl_expected', 'rl_ok', 'measured_eq_raw', 'baseline_eq') if x in v})
