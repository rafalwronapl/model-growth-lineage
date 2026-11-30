"""Z1 E3b: FROZEN_E3b.json (sha plików E3b + sha FROZEN_E3.json + manifest ponownego użycia) -> commit tylko tych plików + tag
freeze/lineage_E3b_Yi/1. Odmawia, gdy selftest nie przechodzi albo E3b/ ma już jednostki ablacji."""
import json, hashlib, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; F = H / 'FROZEN_E3b.json'; TAG = 'freeze/lineage_E3b_Yi/1'
FILES = ('run_e3b.py', 'analyze_e3b.py', 'waiter_e3b.py', 'freeze_e3b.py', 'PREREG_E3b_Yi.md', 'e3b/feasibility.py', 'e3b/feasibility.json', 'e3b/feas_child.py', 'e3b/RECENZJA_FABLE_E3b.md')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    if F.exists(): print('FROZEN_E3b.json już istnieje'); return 0
    assert not list((H / 'E3b' / 'units').glob('*')), 'E3b ma jednostki — zamrożenie po fakcie niedozwolone'
    rc = subprocess.call([sys.executable, '-I', str(H / 'run_e3b.py'), '--selftest'], cwd=str(H)); assert rc == 0, 'selftest'
    d = dict(files={f: sha(H / f) for f in FILES}, frozen_e3_sha=sha(H / 'FROZEN_E3.json'), reuse_manifest_sha=sha(H / 'E3b/REUSE_FROM_E3.json'),
             time=time.strftime('%F %T'), tag=TAG)
    F.write_text(json.dumps(d, indent=1), encoding='utf-8')
    rel = [str((H / f).relative_to(ROOT)) for f in FILES + ('FROZEN_E3b.json', 'e3b/REUSE_FROM_E3.json', 'KOLEJKA_WPIECIE_E3b.md')]
    subprocess.run(['git', 'add', '-f', '--', *rel], cwd=ROOT, check=True)
    subprocess.run(['git', 'commit', '-m', 'LINEAGE E3b Yi: Z1 (reguła partnera N, bez bramek 12/3)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>', '--only', '--', *rel], cwd=ROOT, check=True)
    h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(['git', 'tag', TAG, h], cwd=ROOT, check=True); print('Z1 E3b', h, TAG); return 0
if __name__ == '__main__': sys.exit(main())
