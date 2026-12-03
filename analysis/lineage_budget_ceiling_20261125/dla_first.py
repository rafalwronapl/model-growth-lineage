"""EXPLORATORY, post hoc, no forward passes (added 2026-12-03).

Equal-budget comparison, child-DLA-first variant (Table 4, "13.25/21 child-DLA-first").
Same inputs and budget as budget_ceiling.py: each task gets as many child ablations as the
parent forecast list has for that task. The child list is ordered with all DLA-ranked
candidates of a task before its class-contrast candidates; order within each group is random,
so the script reports the expected number of confirmations.

Run: python dla_first.py   (prints the result and writes dla_first_result.json)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'atlas_transfer_prospective_old_20261119'
sys.path.insert(0, str(SRC))
import analyze as AN  # frozen file, only confirmed() is used


def key(l, n):
    return f'L{l}N{n}'


pred = json.load(open(SRC / 'pred_Qwen2.5_N.json', encoding='utf-8'))
child = json.load(open(SRC / 'child_Qwen2.5_N.json', encoding='utf-8'))
cand = json.load(open(SRC / 'run_Qwen2.5/child_atlas_candidates.json', encoding='utf-8'))['cand']
M = child['measured']
C = set(child['atlas_C'])

P = [f"{u['task']}|{s['neuron']}" for u in pred['units'] if u['stratum'] == 'A' and u['parent_confirmed']
     for s in u['child_slots'] if s['slot'] == 'old']

rows, total_uniform, total_dla_first, parent_hits = [], 0.0, 0.0, 0
for t in sorted(cand):
    k = sum(p.startswith(t + '|') for p in P)
    groups = {}
    for s, l, n in cand[t]:
        groups.setdefault(s, []).append(f'{t}|{key(l, n)}')
    dla, con = groups.get('dla', []), [x for g, v in groups.items() if g != 'dla' for x in v]
    hd, hc = sum(x in C for x in dla), sum(x in C for x in con)
    n = len(dla) + len(con)
    uniform = k * (hd + hc) / n if n else 0.0
    if k <= len(dla):
        first = k * hd / len(dla) if dla else 0.0
    else:
        first = hd + (min(k, n) - len(dla)) * hc / len(con) if con else hd
    ph = sum(AN.confirmed(M[p]) for p in P if p.startswith(t + '|'))
    rows.append(dict(task=t, budget=k, dla=len(dla), dla_hits=hd, other=len(con), other_hits=hc,
                     expected_uniform=round(uniform, 4), expected_dla_first=round(first, 4), parent_hits=ph))
    total_uniform += uniform
    total_dla_first += first
    parent_hits += ph

res = dict(budget=len(P), parent_hits=parent_hits, child_expected_uniform=round(total_uniform, 2),
           child_expected_dla_first=round(total_dla_first, 2), per_task=rows)
(HERE / 'dla_first_result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps({k: v for k, v in res.items() if k != 'per_task'}))
