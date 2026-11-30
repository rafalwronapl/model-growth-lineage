"""Z1 E3b-SOLAR: FROZEN_E3b_SOLAR.json (sha plików + sha FROZEN_E3.json/FROZEN_E3b.json + sha plików modeli bez shardów, rozmiary shardów) -> commit tylko tych plików + tag
freeze/lineage_E3b_SOLAR/1. Odmawia, gdy selftest nie przechodzi albo E3b_SOLAR/ ma już jednostki."""
import json, hashlib, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; F = H / 'FROZEN_E3b_SOLAR.json'; TAG = 'freeze/lineage_E3b_SOLAR/1'
FILES = ('run_e3b_solar.py', 'waiter_e3b_solar.py', 'freeze_e3b_solar.py', 'PREREG_E3b_SOLAR.md', 'run_e3b.py', 'analyze_e3b.py', 'e3_tasks.py', 'RECENZJA_OPUS_E3b_SOLAR.md')
ROOTM = H.parents[1] / 'models'; MODELS = ('Mistral-7B-v0.1', 'SOLAR-10.7B-v1.0'); REV = ('config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer.model', 'tokenizer_config.json')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    if F.exists(): print('FROZEN_E3b_SOLAR.json już istnieje'); return 0
    assert not [p for p in (H / 'E3b_SOLAR').rglob('*') if p.is_file()], 'E3b_SOLAR/ ma pliki — zamrożenie po fakcie niedozwolone'
    rc = subprocess.call([sys.executable, '-I', str(H / 'run_e3b_solar.py'), '--selftest'], cwd=str(H)); assert rc == 0, 'selftest'
    d = dict(files={f: sha(H / f) for f in FILES}, frozen_e3_sha=sha(H / 'FROZEN_E3.json'), frozen_e3b_sha=sha(H / 'FROZEN_E3b.json'),
             revisions={m: {f: sha(ROOTM / m / f) for f in REV if (ROOTM / m / f).exists()} for m in MODELS},
             shard_sizes={m: {p.name: p.stat().st_size for p in sorted((ROOTM / m).glob('*.safetensors'))} for m in MODELS},
             start_condition='po wyniku E3b Yi (E3b/WYNIK_E3b.json); przy porażce reguły N aneks ANEKS_E3b_SOLAR*.md przed startem',
             time=time.strftime('%F %T'), tag=TAG)
    F.write_text(json.dumps(d, indent=1), encoding='utf-8')
    rel = [str((H / f).relative_to(ROOT)) for f in FILES + ('FROZEN_E3b_SOLAR.json', 'KOLEJKA_WPIECIE_E3b_SOLAR.md')]
    subprocess.run(['git', 'add', '-f', '--', *rel], cwd=ROOT, check=True)
    subprocess.run(['git', 'commit', '-m', 'LINEAGE E3b-SOLAR: Z1 (Mistral->SOLAR, reguła N + K; start po wyniku E3b Yi)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>', '--only', '--', *rel], cwd=ROOT, check=True)
    h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(['git', 'tag', TAG, h], cwd=ROOT, check=True); print('Z1 E3b-SOLAR', h, TAG); return 0
if __name__ == '__main__': sys.exit(main())
