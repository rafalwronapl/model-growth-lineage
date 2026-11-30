"""E3b-SOLAR (PREREG_E3b_SOLAR.md): E3b (reguła partnera N, kontrola K, bez bramek 12/3) na parze Mistral-7B-v0.1 -> SOLAR-10.7B-v1.0 (DUS).
Obudowa: zamrożony run_e3.py (Z1 E3, sha sprawdzane wobec FROZEN_E3.json) + run_e3b.install() (reguła N, etapy E3b; sha wobec FROZEN_E3b.json).
Zmieniane WYŁĄCZNIE (PREREG_E3b_SOLAR.md §3):
  * modele PARENT/CHILD, MODEL_DIR, mapa analysis/families_20261118/dus_map_SOLAR.json (ta sama struktura co Yi: rodzic 0-23 + 8-31);
  * BOS: Mistral/SOLAR -> BOS doklejany ręcznie do ids (jak heavy_F_run BOS_PAIRS, recenzja H5); asercja „BOS we wszystkich wierszach”;
  * katalog E3b_SOLAR/, tagi freeze/lineage_E3b_SOLAR/{1,Z2,Z3}; check_code -> FROZEN_E3b_SOLAR.json; analizator analyze_e3b z nazwą dziecka;
  * etapy tasks/pilot/gate wykonywane tu (w E3b Yi były ponownie użyte z E3); reguły bramki zadań = E3 bez zmian.
Warunek startu (adnotacja C 25.11): bieg dopiero po wyniku E3b na Yi (E3b/WYNIK_E3b.json); jeśli reguła N zawiodła — aneks przed startem.
  python run_e3b_solar.py all|tasks|pilot|gate|parent|z2|checks|c1|z3|c2|valid2|analyze      python run_e3b_solar.py --selftest
  Selftest na tiny: E3_DRY=1 E3_TEST_CFG=E3_tiny/cfg.json python run_e3b_solar.py all (katalog E3b_SOLAR_dry/)"""
import os, sys, json, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DRY = os.environ.get('E3_DRY') == '1'
OUTS = Path(os.environ.get('E3S_OUT') or (HERE / ('E3b_SOLAR_dry' if DRY else 'E3b_SOLAR')))
os.environ['E3_OUT'] = str(OUTS)
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
PARENT, CHILD = 'Mistral-7B-v0.1', 'SOLAR-10.7B-v1.0'
MAP_SOLAR = ROOT / 'analysis/families_20261118/dus_map_SOLAR.json'
FZ = HERE / 'FROZEN_E3b_SOLAR.json'
ZTAG = {1: 'freeze/lineage_E3b_SOLAR/1', 2: 'freeze/lineage_E3b_SOLAR/Z2', 3: 'freeze/lineage_E3b_SOLAR/Z3'}
REV_FILES = ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer.model', 'tokenizer_config.json')
YI_RESULT = HERE / 'E3b' / 'WYNIK_E3b.json'
OWN_FILES = ('run_e3b_solar.py', 'waiter_e3b_solar.py', 'freeze_e3b_solar.py', 'PREREG_E3b_SOLAR.md')
sha_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def start_condition():
    """Adnotacja C: start dopiero po wyniku E3b Yi. Reguła N 'zawiodła' = wynik NIEWYKONALNE / NIEDOSTATECZNA (n < 2) albo błąd.
    Wtedy potrzebny aneks ANEKS_E3b_SOLAR*.md (zamrożony osobnym tagiem) — bez niego bieg odmawia."""
    if not YI_RESULT.exists(): return False, 'brak E3b/WYNIK_E3b.json (E3b Yi nie skończony)'
    W = json.loads(YI_RESULT.read_text(encoding='utf-8')); v = str(W.get('verdict', ''))
    import analyze_e3b as AB
    ok_v = {AB.A0.V2, AB.A0.V3, AB.A0.V4, AB.A0.V5, AB.A0.V6}           # biała lista (recenzja Opus H2); reszta = reguła N zawiodła
    failed = W.get('label') != 'TEST' or not any(v.startswith(x) for x in ok_v)
    aneks = sorted(HERE.glob('ANEKS_E3b_SOLAR*.md'))
    if failed:
        import subprocess
        tags = subprocess.run(['git', 'tag', '-l', 'freeze/lineage_E3b_SOLAR/aneks*'], cwd=ROOT, capture_output=True, text=True).stdout.split()
        if not (aneks and tags): return False, f'E3b Yi: {v!r} label={W.get("label")!r} — wymagany aneks ANEKS_E3b_SOLAR*.md zamrożony tagiem freeze/lineage_E3b_SOLAR/aneks*'
    return True, dict(yi_verdict=v, aneks=[a.name for a in aneks])


def install():
    import run_e3b as B
    R = B.install()
    R.ZTAG = dict(ZTAG)
    R.PARENT, R.CHILD = PARENT, CHILD
    if R.TCFG: R.MODEL_DIR = {PARENT: Path(R.TCFG['parent_dir']), CHILD: Path(R.TCFG['child_dir'])}
    else: R.MODEL_DIR = {PARENT: ROOT / 'models' / PARENT, CHILD: ROOT / 'models' / CHILD}
    R.MAP_FILE = MAP_SOLAR
    R.COPIES, R.MAPINFO = R.load_map()     # ta sama asercja struktury co Yi (PREREG E3 §2): kopie l<24 -> l, 8<=l<=31 -> l+16
    assert R.OUT.resolve() == OUTS.resolve(), (R.OUT, OUTS)
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer

    def shim(model):
        tok = AutoTokenizer.from_pretrained(R.MODEL_DIR[model]); bos = tok.bos_token_id
        if bos is None:
            assert R.DRY, 'brak bos_token_id (Mistral/SOLAR muszą mieć BOS)'; return Shim(tok)
        class ShimBOS(Shim):
            def ids(s, texts): return [[bos] + x for x in Shim.ids(s, texts)]
        return ShimBOS(tok)
    R.shim = shim

    import inspect
    src = inspect.getsource(R.stage_tasks)
    old = "assert not bos['bos_in_ids'], 'BOS w wejściu (PREREG §2: bez BOS)'"
    assert src.count(old) == 1, 'stage_tasks: nie znaleziono asercji BOS'
    new = ("assert R_DRY or all(r['ids'][0] == sh.tok.bos_token_id for r in rr), 'BOS nie we wszystkich wierszach (PREREG E3b_SOLAR §3)'; "
           "bos['policy'] = 'BOS doklejany ręcznie (Mistral/SOLAR, jak heavy_F BOS_PAIRS)'")
    R.__dict__['R_DRY'] = R.DRY
    exec(compile(src.replace(old, new), str(HERE / 'run_e3.py'), 'exec'), R.__dict__)

    def check_code(stage):
        if R.DRY: return
        if not FZ.exists(): raise SystemExit('brak FROZEN_E3b_SOLAR.json — bieg niedozwolony')
        fz = json.loads(FZ.read_text(encoding='utf-8'))
        for f, h in fz['files'].items(): assert sha_file(HERE / f) == h, ('plik != FROZEN_E3b_SOLAR', f)
        F3 = json.loads((HERE / 'FROZEN_E3.json').read_text(encoding='utf-8'))
        for f, h in F3['files'].items():
            assert sha_file(HERE / f) == h, ('kod/PREREG E3 != FROZEN_E3 (Z1)', f)
        assert sha_file(HERE / 'FROZEN_E3b.json') == fz['frozen_e3b_sha'], 'FROZEN_E3b.json != Z1 E3b-SOLAR'
        for m, d in fz['revisions'].items():
            for f, h in d.items(): assert sha_file(R.MODEL_DIR[m] / f) == h, ('plik modelu != Z1', m, f)
            for f, n in fz['shard_sizes'][m].items(): assert (R.MODEL_DIR[m] / f).stat().st_size == n, ('rozmiar shardu != Z1', m, f)
        ok, info = start_condition()
        if not ok: raise SystemExit('warunek startu: ' + str(info))
    R.check_code = check_code
    R._an = lambda: analyzer()
    return R


def analyzer():
    """analyze_e3b z nazwą dziecka i etykietą PREREG SOLAR (podmiana dwóch napisów w źródle, reszta bez zmian)."""
    src = (HERE / 'analyze_e3b.py').read_text(encoding='utf-8')
    reps = [('f"dla_Yi-9B_{z[\'task\']}.npz"', 'f"dla_' + CHILD + '_{z[\'task\']}.npz"'),
            ("'PREREG_E3b_Yi.md (Z1: FROZEN_E3.json + FROZEN_E3b.json; Z2/Z3 w E3b/)'", "'PREREG_E3b_SOLAR.md (Z1: FROZEN_E3.json + FROZEN_E3b.json + FROZEN_E3b_SOLAR.json; Z2/Z3 w E3b_SOLAR/)'"),
            ("(HERE / 'FROZEN_E3b.json').exists() and res.get('label')", "(HERE / 'FROZEN_E3b_SOLAR.json').exists() and res.get('label')"),
            ("(OUT / 'WYNIK_E3b.json').write_text", "(OUT / 'WYNIK_E3b_SOLAR.json').write_text")]
    for a, b in reps:
        assert src.count(a) == 1, ('analyze_e3b: brak/wiele wystąpień', a); src = src.replace(a, b)
    import types
    m = types.ModuleType('analyze_e3b_solar'); m.__file__ = str(HERE / 'analyze_e3b.py')
    exec(compile(src, str(HERE / 'analyze_e3b.py'), 'exec'), m.__dict__); return m


def main(R, stage):
    assert stage in ('all', 'tasks', 'pilot', 'gate', 'parent', 'z2', 'checks', 'c1', 'z3', 'c2', 'valid2', 'analyze'), stage
    R.check_code(stage); R.lowprio(); R.log('E3b-SOLAR start', stage, 'DRY' if R.DRY else '', 'pid', os.getpid(), 'nommap', R.NOMMAP, 'OUT', R.OUT)
    J = lambda f: json.loads((R.OUT / f).read_text(encoding='utf-8'))
    if stage in ('tasks', 'pilot', 'all') and not (R.OUT / 'tasks_E3_Yi.json').exists(): R.stage_tasks()   # nazwa pliku jak w kodzie E3
    if stage == 'pilot' or (stage == 'all' and not (R.OUT / 'pilot_E3.json').exists()): R.stage_pilot()
    if stage in ('gate', 'all') and not (R.OUT / 'gate_E3.json').exists(): R.stage_gate()
    if stage in ('parent', 'all') and not (R.OUT / 'parent_records.json').exists(): R.stage_parent()
    if stage in ('z2', 'all'): R.stage_z2()
    if stage in ('checks', 'all') and not (R.OUT / 'checks.json').exists() and 'skipped' not in J('parent_records.json'): R.stage_checks()
    if stage in ('c1', 'all'): R.stage_c1()
    if stage in ('z3', 'all'): R.stage_z3()
    if stage in ('c2', 'all') and not (R.OUT / 'child_records.json').exists(): R.stage_c2()
    if stage == 'valid2' or (stage == 'all' and R._an().need_valid2(R.OUT)): R.stage_valid2()
    if stage in ('all', 'analyze'): R._an().analyze(R.OUT)
    R.log('E3b-SOLAR koniec', stage, f'peak {R.peak_gib():.2f} GiB')


def selftest():
    """Bez modeli: mapa SOLAR = struktura PREREG, podmiany źródeł się stosują, warunek startu działa. Pełny bieg na tiny: patrz docstring."""
    D = json.loads(MAP_SOLAR.read_text(encoding='utf-8'))
    par = {x['child']: x['best_parent'] for x in D['layers']}
    assert all(x['gate_cos'] - x['gate_cos2'] >= 0.5 for x in D['layers']) and D['agree'] == D['n'] == 48
    assert [par[c] for c in range(48)] == list(range(24)) + list(range(8, 32)), 'SOLAR != DUS (0-23 + 8-31)'
    A = analyzer(); assert hasattr(A, 'analyze') and hasattr(A, 'need_valid2')
    import run_e3b as B; B.selftest()
    ok, info = start_condition(); print('warunek startu teraz:', ok, info)
    print('selftest run_e3b_solar OK')


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if st == '--selftest': selftest(); sys.exit(0)
    R = install()
    try: main(R, st)
    except R.Stop as e: R.log('zatrzymane:', e); sys.exit(4)
