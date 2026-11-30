"""E3b (PREREG_E3b_Yi.md): E3 z regułą partnera N (najbliższy |a|, bez okna) i bez bramek-zatrzymań 12/3.
Obudowa zamrożonego run_e3.py (Z1 E3 sprawdzane jego check_code) — zmienione WYŁĄCZNIE:
  * partner rodzica (P3') i partnerzy dziecka (C1'): reguła N, `rule_N`;
  * etapy stage_parent / stage_c2: licznik raportowany, bieg NIE zatrzymuje się na 12/3 (zatrzymuje tylko n = 0);
  * katalog wyjścia E3b/ (ponowne użycie z E3/: tasks, gate_E3.json, dla_*.npz, PILOT.json — wyłącznie SEL / wejścia techniczne);
  * tagi zamrożeń freeze/lineage_E3b_Yi/{Z2,Z3}; analizator analyze_e3b.py.
  python run_e3b.py prepare|all|<etap>     python run_e3b.py --selftest"""
import os, sys, json, shutil, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; E3 = HERE / 'E3'; OUTB = HERE / ('E3b_dry' if os.environ.get('E3_DRY') == '1' else 'E3b')
os.environ.setdefault('E3_OUT', str(OUTB))
import numpy as np
A_FLOOR = 0.05        # r określone tylko przy |a| >= 0,05 (PREREG E3 §6) — jedyne kryterium wielkości partnera
PMAX = 2; K_CHILD = 1   # licznik e3b/: przy k=3 tylko 6 neuronów (4 zadania), k=1 -> 12 (PREREG E3b §3)
REUSE = ['tasks_E3_Yi.json', 'gate_E3.json', 'gate_partial.json', 'pilot_E3.json']   # PILOT.json nie: pilot_gate pisze własny


def rule_N(a_row, a0, excluded, used, n_self, k=1, pmax=PMAX, floor=A_FLOOR):
    """Reguła N: neurony tej samej warstwy, ten sam znak co a0, |a| >= floor, poza excluded i n_self, użyte <= pmax celów
    (ten sam cel może użyć ponownie). Ranking: |log(|a_j|/|a0|)| rosnąco, remis -> mniejszy indeks. Zwraca k indeksów lub None."""
    a_row = np.asarray(a_row, float); r = a_row / a0
    ok = (r > 0) & (np.abs(a_row) >= floor); ok[n_self] = False
    for j in excluded: ok[int(j)] = False
    cand = [int(j) for j in np.nonzero(ok)[0] if n_self in used.get(int(j), set()) or len(used.get(int(j), set())) < pmax]
    cand.sort(key=lambda j: (abs(np.log(r[j])), j))
    if len(cand) < k: return None
    for j in cand[:k]: used.setdefault(j, set()).add(n_self)
    return cand[:k]


def install():
    import run_e3 as R
    from atlas import lineage_v5_common as LC
    R.ZTAG = {1: 'freeze/lineage_E3b_Yi/1', 2: 'freeze/lineage_E3b_Yi/Z2', 3: 'freeze/lineage_E3b_Yi/Z3'}

    def parent_partners_N(targets, A, cols_by_layer):
        tset = {(x['l'], x['n']) for x in targets}; amax = {(x['l'], x['n']): x['a_max'] for x in targets}
        cells = [dict(l=x['l'], n=x['n'], task=t, cls=c, a=a) for x in targets for t, c, a in x['cells']]
        cells.sort(key=lambda z: (-amax[(z['l'], z['n'])], z['l'], z['n'], -abs(z['a']), z['task'], z['cls']))
        used = {}
        for z in cells:
            l, n = z['l'], z['n']; row = A[(z['task'], z['cls'])][l]
            p = rule_N(row, z['a'], [j for (ll, j) in tset if ll == l], used.setdefault(l, {}), n)
            if not p: z.update(partner=None, cos=None, rank=None, cd=False, ratio=None); continue
            U = cols_by_layer[l]; cs = float(U[:, n] @ U[:, p[0]])
            z.update(partner=p[0], cos=cs, rank=1, cd=bool(cs >= LC.CD_COS), ratio=float(row[p[0]] / z['a']))
        assert not any(z['partner'] is not None and (z['l'], z['partner']) in tset for z in cells), 'partner jest celem'
        for u in used.values(): assert all(len(s) <= PMAX for s in u.values())
        return cells
    R.parent_partners_e3 = parent_partners_N
    LC.child_partners = lambda a_child_row, a_copy, n_copy, cos_row, excluded, k=K_CHILD, used=None: rule_N(a_child_row, a_copy, excluded, {} if used is None else used, n_copy, k=k)

    def stage_parent():
        P = R.stage_parent_select(); J = R.parent_jobs(P)
        R.log('E3b licznik po P3\' (raport, bez progu 12/3)', P['counts'])
        if P['counts']['neurons_CM'] == 0:
            R.jdump(R.OUT / 'parent_records.json', dict(skipped='n = 0 po P3\'', counts=P['counts'])); return
        for m, st, t, ns in J: R.PG.plan(*R.plan_weight(m, st, t, ns))
        R.est_child(P)
        Rr = R.run_jobs(J); Rr['revisions_light'] = R.revisions(full=False)
        R.jdump(R.OUT / 'parent_records.json', Rr); R.log('rodzic gotowy')
    R.stage_parent = stage_parent

    def stage_c2():
        CS = R.load_z3()
        if CS['counts']['neurons_triples'] == 0:
            R.jdump(R.OUT / 'child_records.json', dict(skipped='n = 0 po C1\'', counts=CS['counts'])); return
        J = R.child_jobs(CS) + R.ctrl_jobs(R.CHILD, CS['tasks'], CS, ['valid1'])
        if R.PG.N == 0:
            for m, st, t, ns in J: R.PG.plan(*R.plan_weight(m, st, t, ns))
        Rr = R.run_jobs(J); Rr['revisions_light'] = R.revisions(full=False); R.jdump(R.OUT / 'child_records.json', Rr); R.log('dziecko gotowe')
    R.stage_c2 = stage_c2
    R._an = lambda: _load('analyze_e3b')
    return R


def _load(name):
    import importlib.util
    sp = importlib.util.spec_from_file_location(name, HERE / f'{name}.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    """Kopiuje z E3/ tylko artefakty SEL / techniczne; asercja: E3 nie ma żadnych jednostek PRED/TEST ani rekordów ablacji."""
    OUTB.mkdir(exist_ok=True); (OUTB / 'units').mkdir(exist_ok=True); (OUTB / 'cache').mkdir(exist_ok=True)
    bad = [p.name for p in (E3 / 'units').glob('*') if '__PRED__' in p.name or '__TEST__' in p.name]
    assert not bad, ('E3 ma jednostki PRED/TEST — ponowne użycie niedozwolone bez nowego PREREG', bad[:3])
    pr = E3 / 'parent_records.json'
    assert (not pr.exists()) or 'skipped' in json.loads(pr.read_text(encoding='utf-8')), 'E3 zmierzył rodzica na PRED — STOP'
    man = {}
    for f in REUSE + sorted(p.name for p in E3.glob('dla_*.npz')):
        s = E3 / f
        if s.exists():
            if not (OUTB / f).exists(): shutil.copy2(s, OUTB / f)
            assert sha_file(OUTB / f) == sha_file(s); man[f] = sha_file(s)
    assert 'gate_E3.json' in man and 'tasks_E3_Yi.json' in man, 'brak bramki zadań E3 — E3 nie skończył etapu gate'
    (OUTB / 'REUSE_FROM_E3.json').write_text(json.dumps(man, indent=1), encoding='utf-8'); return man


def check_b():
    if os.environ.get('E3_DRY') == '1': return
    F = HERE / 'FROZEN_E3b.json'
    if not F.exists(): raise SystemExit('brak FROZEN_E3b.json — bieg E3b niedozwolony')
    fz = json.loads(F.read_text(encoding='utf-8'))
    for f, h in fz['files'].items(): assert sha_file(HERE / f) == h, ('plik != FROZEN_E3b', f)
    assert sha_file(OUTB / 'REUSE_FROM_E3.json') == fz['reuse_manifest_sha'], 'manifest ponownego użycia != Z1'
    assert sha_file(HERE / 'FROZEN_E3.json') == fz['frozen_e3_sha'], 'FROZEN_E3.json != Z1 E3b'
    man = json.loads((OUTB / 'REUSE_FROM_E3.json').read_text(encoding='utf-8'))
    for f, h in man.items(): assert sha_file(OUTB / f) == h, ('artefakt E3 zmieniony', f)


def main_b(R, stage):
    """= run_e3.main bez etapów tasks/pilot/gate (ponownie użyte z E3) i z analyze_e3b zamiast analyze_e3."""
    assert stage in ('all', 'parent', 'z2', 'checks', 'c1', 'z3', 'c2', 'valid2', 'analyze'), stage
    R.check_code(stage); R.lowprio(); R.log('E3b start', stage, 'pid', os.getpid(), 'nommap', R.NOMMAP, 'OUT', R.OUT)
    assert R.OUT.resolve() == OUTB.resolve() and (R.OUT / 'gate_E3.json').exists(), 'E3b: brak prepare/gate'
    J = lambda f: json.loads((R.OUT / f).read_text(encoding='utf-8'))
    if stage in ('parent', 'all') and not (R.OUT / 'parent_records.json').exists(): R.stage_parent()
    if stage in ('z2', 'all'): R.stage_z2()
    if stage in ('checks', 'all') and not (R.OUT / 'checks.json').exists() and 'skipped' not in J('parent_records.json'): R.stage_checks()
    if stage in ('c1', 'all'): R.stage_c1()
    if stage in ('z3', 'all'): R.stage_z3()
    if stage in ('c2', 'all') and not (R.OUT / 'child_records.json').exists(): R.stage_c2()
    if stage == 'valid2' or (stage == 'all' and R._an().need_valid2(R.OUT)): R.stage_valid2()
    if stage in ('all', 'analyze'): R._an().analyze(R.OUT)
    R.log('E3b koniec', stage, f'peak {R.peak_gib():.2f} GiB')


def selftest():
    u = {}
    row = np.array([0.9, -0.5, 0.2, 0.04, 0.31, 0.6]); assert rule_N(row, 0.9, [5], u, 0) == [4]          # 0.6 wykluczony (cel), 0.04 < floor
    u2 = {4: {0, 1}}; assert rule_N(row, 0.9, [5, 0], u2, 3) == [2]                                            # 4 zajęty przez 2 cele
    assert rule_N(row, 0.9, [5, 4, 2], {}, 0) is None                                                       # brak kandydata
    assert rule_N(-row, -0.9, [], {}, 0, k=3) == [5, 4, 2]                                                   # znak ujemny, k=3, ranking log
    assert rule_N(np.array([0.3, 0.3, 0.6]), 0.45, [], {}, 0) in ([2],)  # |log(0.3/0.45)|=0.405 > |log(0.6/0.45)|=0.288
    A = _load('analyze_e3b'); A.selftest()
    print('selftest run_e3b OK')


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if st == '--selftest': selftest(); sys.exit(0)
    if st == 'prepare': print(json.dumps(prepare(), indent=1)); sys.exit(0)
    check_b(); R = install()
    try: main_b(R, st)
    except R.Stop as e: R.log('zatrzymane:', e); sys.exit(4)
