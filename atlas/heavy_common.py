"""Shared helpers for the heavy chain of 2026-11-10 (atlas/heavy_chain_1110.py).
Output root: analysis/atlas/heavy_1110/<step>/ ; result.json is written atomically and is 'done' only with a non-empty 'verdict'.
SMOKE env var (int) = small slice for smoke tests (scripts write to <step>_smoke instead)."""
import os,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'analysis'/'atlas'/'heavy_1110'
SMOKE=int(os.environ.get('SMOKE','0') or 0)
def outdir(step):
    d=BASE/(step+('_smoke' if SMOKE else ''));d.mkdir(parents=True,exist_ok=True);return d
def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f:json.dump(obj,f,indent=1,ensure_ascii=False)
    os.replace(tmp,path)
def load(path,default=None):
    try:
        with open(path,encoding='utf-8') as f:return json.load(f)
    except Exception:return default
def log(*a):print(time.strftime('%m-%d %H:%M:%S'),*a,flush=True)
def below_normal():
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
