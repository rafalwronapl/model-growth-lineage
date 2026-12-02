"""LINEAGE v5 (21.11.2026): wspólny mały moduł dla E0 (Qwen2.5-0.5B) i E3 (Yi): trzy zbiory bloków SEL/PRED/TEST,
wiersze baterii v3 (zadania dwuklasowe), dobór celów i partnerów C-M/C-D (rodzic) oraz 3 partnerów dziecka.
Reguły = PREREG_E0 §3-§4 / PREREG_E3 §3-§5. Bez modeli (czysta logika + tokenizer)."""
import hashlib, itertools
import numpy as np

SETS = ('SEL', 'PRED', 'TEST')
A_MIN = 0.3; RATIO = (0.7, 1.3); CD_COS = 0.3; PARTNER_MAX_TARGETS = 2


def block_set(block):
    """sha256(tekst bloku) mod 3 -> SEL/PRED/TEST (PREREG §3)."""
    return SETS[int(hashlib.sha256(str(block).encode('utf-8')).hexdigest(), 16) % 3]


def _order(task, block): return hashlib.sha256(f'lv5|{task}|{block}'.encode()).hexdigest()


def build_rows(sh, cap=48, min_class=72, min_set=24, min_groups=6, tasks=None):
    """Zadania dwuklasowe baterii v3 po filtrze jednotokenowym. Zwraca (rows, info). Klasa odpada przy < min_set wierszy
    w którymś zbiorze; zadanie kandydatem tylko z 2 klasami po filtrach i >= min_class wierszy na klasę.
    Na (zadanie, klasa, zbiór) bierze <= cap wierszy round-robin po blokach (kolejność sha256) — parametr wykonawczy."""
    from atlas.tasks import generate_v3
    gen = generate_v3(); by = {}
    for e in gen:
        if tasks and e['task'] not in tasks: continue
        p = sh.token_id(e['pos']); n = sh.token_id(e['neg'])
        if p is None or n is None or p == n: continue
        by.setdefault(e['task'], []).append(dict(e, pos_id=p, neg_id=n, set=block_set(e['block'])))
    rows = []; info = {}
    for t in sorted(by):
        v = by[t]; cls = sorted({r['cls'] for r in v})
        cnt = {c: dict(all=sum(r['cls'] == c for r in v), **{s: sum(r['cls'] == c and r['set'] == s for r in v) for s in SETS},
                       **{'groups_' + s: len({r['block'] for r in v if r['cls'] == c and r['set'] == s}) for s in SETS}) for c in cls}
        keep = [c for c in cls if cnt[c]['all'] >= min_class and all(cnt[c][s] >= min_set and cnt[c]['groups_' + s] >= min_groups for s in SETS)]
        ok = len(cls) == 2 and len(keep) == 2
        info[t] = dict(classes=cls, counts=cnt, candidate=ok, reason=None if ok else ('nie dwuklasowe' if len(cls) != 2 else 'za mało wierszy w klasie/zbiorze'))
        if not ok: continue
        for c, s in itertools.product(cls, SETS):
            bl = {}
            for r in v:
                if r['cls'] == c and r['set'] == s: bl.setdefault(r['block'], []).append(r)
            order = sorted(bl, key=lambda b: _order(t, b)); pick = []
            for i in range(max(len(x) for x in bl.values())):
                pick += [bl[b][i] for b in order if i < len(bl[b])]
            rows += pick[:cap]
    for r in rows: r['ids'] = sh.ids([r['text']])[0]
    check_disjoint(rows)
    return rows, info


def check_disjoint(rows):
    """Kontrola 4a: żaden blok (w zadaniu) w dwóch zbiorach."""
    m = {}
    for r in rows:
        k = (r['task'], r['block']); s = m.setdefault(k, r['set'])
        assert s == r['set'], ('blok w dwóch zbiorach', k)
    return dict(n_blocks=len(m), shared=0)


def unit_cols(Wd):
    """Wd (d, ff) -> kolumny znormalizowane (do cos kierunku zapisu)."""
    Wd = np.asarray(Wd, dtype=np.float64); return Wd / np.maximum(np.linalg.norm(Wd, axis=0, keepdims=True), 1e-12)


def select_targets(A, max_total=30, per_layer=8, thr=A_MIN):
    """A: {(task,cls): (L,ff) średnie a na SEL}. Cel = neuron z |a| >= thr w >= 1 komórce; ranking po max |a|;
    <= per_layer na warstwę, <= max_total. Zwraca [dict(l,n,cells=[(task,cls,a)])] w kolejności malejącego max|a|."""
    best = {}
    for (t, c), M in A.items():
        for l, n in zip(*np.nonzero(np.abs(M) >= thr)):
            best.setdefault((int(l), int(n)), []).append((t, c, float(M[l, n])))
    order = sorted(best, key=lambda k: (-max(abs(x[2]) for x in best[k]), k))
    out = []; per = {}
    for l, n in order:
        if per.get(l, 0) >= per_layer: continue
        out.append(dict(l=l, n=n, cells=sorted(best[(l, n)]))); per[l] = per.get(l, 0) + 1
        if len(out) >= max_total: break
    return out


def candidates(a_row, a0, excluded, lo=RATIO[0], hi=RATIO[1]):
    """Indeksy neuronów warstwy: ten sam znak co a0, |a|/|a0| w [lo,hi], poza excluded."""
    r = a_row / a0
    ok = (r >= lo) & (r <= hi)
    for j in excluded: ok[j] = False
    return np.nonzero(ok)[0]


def parent_partners(targets, A, cols_by_layer):
    """C-M: ta sama warstwa, znak, |a_j|/|a_i| w [0,7;1,3] w komórce, j nie jest celem, max cos kolumn down_proj (remis ->
    mniejszy indeks), partner <= 2 celów (przydział wg malejącego |a| celu). C-D = C-M z cos >= 0,3.
    Zwraca listę komórek dict(l,n,task,cls,a,partner,cos,rank,cd)."""
    tset = {(x['l'], x['n']) for x in targets}
    cells = [dict(l=x['l'], n=x['n'], task=t, cls=c, a=a) for x in targets for t, c, a in x['cells']]
    cells.sort(key=lambda z: (-abs(z['a']), z['l'], z['n'], z['task'], z['cls']))
    used = {}
    for z in cells:
        l, n = z['l'], z['n']; U = cols_by_layer[l]; cos = U[:, n] @ U
        excl = [j for (ll, j) in tset if ll == l]
        cand = candidates(A[(z['task'], z['cls'])][l], z['a'], excl)
        cand = [int(j) for j in cand if n in used.get((l, int(j)), set()) or len(used.get((l, int(j)), set())) < PARTNER_MAX_TARGETS]
        cand.sort(key=lambda j: (-cos[j], j))
        if not cand: z.update(partner=None, cos=None, rank=None, cd=False, n_candidates=0); continue
        j = cand[0]; used.setdefault((l, j), set()).add(n)
        z.update(partner=j, cos=float(cos[j]), rank=1, cd=bool(cos[j] >= CD_COS), n_candidates=len(cand))
    for j, s in used.items(): assert len(s) <= PARTNER_MAX_TARGETS
    assert not any(z['partner'] is not None and (z['l'], z['partner']) in tset for z in cells), 'partner jest celem'
    return cells


def child_partners(a_child_row, a_copy, n_copy, cos_row, excluded, k=3, used=None):
    """3 neurony tej samej warstwy: znak, |a|/|a_kopii| w [0,7;1,3] (SEL dziecka), max cos z kopią; excluded = kopie
    wszystkich celów i partnerów rodzica (+ sama kopia); used {j: set(celów)} -> partner <= 2 neuronów celu. < k -> None."""
    used = {} if used is None else used
    cand = [int(j) for j in candidates(a_child_row, a_copy, set(excluded) | {n_copy})
            if n_copy in used.get(int(j), set()) or len(used.get(int(j), set())) < PARTNER_MAX_TARGETS]
    cand.sort(key=lambda j: (-cos_row[j], j))
    if len(cand) < k: return None
    for j in cand[:k]: used.setdefault(j, set()).add(n_copy)
    return cand[:k]
