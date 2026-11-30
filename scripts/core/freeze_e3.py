"""Z1 E3: zamraża PREREG_E3_Yi.md + kod + tasks_E3_Yi.json + rewizje wag (sha) DOPIERO gdy adapter v2 ma PASS dla Yi-6B i Yi-9B
oraz pilot zasobów (E3/pilot_E3.json) ma PASS. Commit tylko zamrażanych plików + tag freeze/lineage_E3/20261122 (+ freeze/lineage_E3_Yi/1).
python freeze_e3.py [--check]   rc 0 = zamrożone (lub już było), 2 = warunki niespełnione."""
import sys, json, time, subprocess, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
AD = ROOT / 'analysis/families_20261118/adapter_real_v2'; F = H / 'FROZEN_E3.json'; E3 = H / 'E3'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def adapter_pass():
    out = {}
    for m in ('Yi-6B', 'Yi-9B'):
        try: out[m] = bool(json.loads((AD / f'{m}.json').read_text(encoding='utf-8')).get('PASS'))
        except Exception: out[m] = False
    return all(out.values()), out
def pilot_pass():
    try: return bool(json.loads((E3 / 'pilot_E3.json').read_text(encoding='utf-8')).get('PASS'))
    except Exception: return False
def main():
    if F.exists(): print('już zamrożone'); return 0
    ok, a = adapter_pass(); pp = pilot_pass(); print('adapter', a, 'pilot', pp)
    if not (ok and pp) or '--check' in sys.argv: return 0 if '--check' in sys.argv and ok and pp else 2
    sys.path.insert(0, str(H)); import run_e3 as R
    if not (E3 / 'tasks_E3_Yi.json').exists(): R.stage_tasks()
    files = {f: sha(H / f) for f in R.CODE_FILES}
    rev = R.revisions(full=True); sizes = {m: {f: (R.MODEL_DIR[m] / f).stat().st_size for f in d if f.endswith('.safetensors')} for m, d in rev.items()}
    d = dict(name='lineage_E3_Yi Z1', tag=R.ZTAG[1], frozen_at=time.strftime('%F %T'), files=files, tasks_sha=sha(E3 / 'tasks_E3_Yi.json'),
             revisions=rev, sizes=sizes, adapter=a, pilot=json.loads((E3 / 'pilot_E3.json').read_text(encoding='utf-8')))
    F.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding='utf-8')
    rel = [str(F.relative_to(ROOT)), str((E3 / 'tasks_E3_Yi.json').relative_to(ROOT)), str((E3 / 'pilot_E3.json').relative_to(ROOT))] + [str((H / f).resolve().relative_to(ROOT)) for f in R.CODE_FILES]
    g = lambda *c: subprocess.run(['git', *c], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    g('add', '-f', '--', *rel); g('commit', '-m', 'LINEAGE E3 Yi: Z1 (PREREG, kod, zadania, rewizje)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>', '--only', '--', *rel)
    h = g('rev-parse', 'HEAD'); g('tag', R.ZTAG[1], h); g('tag', 'freeze/lineage_E3_Yi/1', h); print('Z1', h); return 0
if __name__ == '__main__': sys.exit(main())
