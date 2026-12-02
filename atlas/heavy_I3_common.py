"""TEST I3 = REPLICATION of test I on the second family pair Qwen3-14B -> Qwen3-32B (protocol plans/I3_PROTOKOL_2026-11-11.md).
Generated 11.11 from the frozen atlas/heavy_I_common.py (Qwen2.5 pair, not modified) by explicit substitutions; differences:
models, depth map (copy_fate spec 0-7:0;8-31:0,24;32-39:24), width twin n+17408 only for n<8192, output dir I_qwen3,
exposure patterns incl. Qwen3 files, smoke model Qwen3-1.7B-Base. Everything else (tasks, rows, K, controls) identical.

Original docstring follows.
Shared, FROZEN (11.11, before any run) definitions for test I of article L: "atlas 14B + lineage map predicts atlas 32B
without a 32B screen", on HELD-OUT tasks (protocol plans/I_PROTOKOL_2026-11-11.md).

- HELDOUT: v3-battery tasks (atlas.tasks.generate_v3) that are NOT in any 14B/32B atlas or decomposition of the program
  (exposure check: exposure_report(); it aborts before any model is loaded if a held-out task name occurs as a task in any
  14B/32B artefact). The 14B/32B atlases used: attractor, pronoun_so, yesno, capital, reflexive, sva_was (stream_atlas),
  pronoun_so/capital (stream_redundancy), data/paper_L tasks (pronoun_so, capital, blank, sva, yesno, sentiment, reflexive,
  gender_analogy), weight concepts (blank, male/female, yes/no, singular/plural verb).
  NEAR = same linguistic function as an exposed task (sva_has ~ sva_was/plural_verb concept; gender_noun_pronoun ~ pronoun_so).
  FAR  = no exposed analogue.
- rows(): identical selection to atlas.stream_atlas.main (build(version=3), select_rows(split_mode='hash', battery=3), rng 11),
  with atlas.stream_atlas.CONTRAST replaced by HELD_CONTRAST. FIT rows = screen, TEST rows = ablation; blocks disjoint.
- DEPTH_MAP: Qwen2.5-14B layer -> Qwen2.5-32B layer(s), from analysis/atlas/lineage/copy_fate (spec '0-15:0;16-31:0,16;32-47:16');
  same neuron index ('old' slot); width twin = index + 13824 ('twin' slot, secondary).
- Smoke: SMOKE=1 (heavy_common) + TODO_SMOKE=<rows per task>; I_SMOKE_SMALL=1 -> Qwen2.5-0.5B as parent AND child, identity map
  (code path test only, numbers meaningless). Smoke outputs go to analysis/atlas/heavy_1110/I_smoke/.
"""
import os,re,json,glob,hashlib
from pathlib import Path
import numpy as np
from atlas.heavy_common import ROOT,SMOKE,outdir
HELDOUT_FAR=['tense','plural_after_num','antonym','language','color','emotion']
HELDOUT_NEAR=['sva_has','gender_noun_pronoun']
HELDOUT=HELDOUT_FAR+HELDOUT_NEAR
HELD_CONTRAST={'tense':('past','present'),'plural_after_num':('sg','pl'),'antonym':None,'language':None,'color':None,
               'emotion':('happy','sad'),'sva_has':('sg','pl'),'gender_noun_pronoun':('female','male')}
EXPOSED=['attractor','pronoun_so','yesno','capital','reflexive','sva_was','blank','sva','sentiment','gender_analogy']
SMALL=os.environ.get('I_SMOKE_SMALL','')=='1'
assert not SMALL or SMOKE,'I_SMOKE_SMALL=1 requires SMOKE=1'
PARENT,CHILD=('Qwen3-1.7B-Base','Qwen3-1.7B-Base') if SMALL else ('Qwen3-14B','Qwen3-32B')   # models/Qwen3-{14B,32B} = junctions to D:/interpretability-lab-models
PER_TASK=int(os.environ.get('TODO_SMOKE','0') or 0) if SMOKE else 48
PER_TASK=PER_TASK or 8
K=4;N_CTRL_ATLAS=5          # identical to the 14B/32B v3 atlas (stream_atlas ... 4 5 48 battery 3)
O=outdir('I_qwen3')
PRED_F=O/'prediction.json'
def child_layers(l):
    # Qwen3-14B (40 layers) -> Qwen3-32B (64): child 0-31 = parent 0-31, child 32-63 = parent 8-39 (+24); spec of copy_fate
    # (light_queue/master_chain) '0-7:0;8-31:0,24;32-39:24'. Justification: plans/I3_PROTOKOL_2026-11-11.md section 'Mapa warstw'.
    if SMALL:return [l]
    if l<8:return [l]
    if l<32:return [l,l+24]
    return [l+24]
FF_PARENT,FF_CHILD=17408,25600
def twin(n):return None if SMALL or n>=FF_CHILD-FF_PARENT else n+FF_PARENT   # new block 17408..25599 copies parent 0..8191
def sha_obj(o):return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# ------------------------------------------------------------------ exposure check (held-out = not seen by any 14B/32B atlas)
def exposure_files():
    A=ROOT/'analysis'/'atlas';fs=[]
    for pat in ('stream_atlas/Qwen2.5-14B*.json','stream_atlas/Qwen2.5-32B*.json','stream_redundancy/*.json','heavy_1110/*/*.json',
                'lineage/copy_fate_Qwen_Qwen2.5-14B__Qwen_Qwen2.5-32B*.json','remote/Qwen__Qwen2.5-14B*.json','remote/Qwen__Qwen2.5-32B*.json',
                'yesno_massive/*.json','todo_model/*/result.json',
                # I3: every Qwen3-14B/32B artefact of the program
                'stream_atlas/Qwen3-14B*.json','stream_atlas/Qwen3-32B*.json','lineage/*Qwen3-14B*.json','lineage/*Qwen3-32B*.json',
                'remote/Qwen__Qwen3-14B*.json','remote/Qwen__Qwen3-32B*.json','**/*Qwen3-14B*.json','**/*Qwen3-32B*.json'):
        fs+=glob.glob(str(A/pat),recursive=True)
    fs+=glob.glob(str(ROOT/'data'/'paper_L'/'*.json'))
    return sorted({f for f in fs if '_smoke' not in f.replace('\\','/').split('/')[-2] and Path(f).stat().st_size<200e6 and '/I/' not in f.replace('\\','/') and '/I_qwen3' not in f.replace('\\','/')})
def _mentions(txt,t):
    """t used as a TASK: quoted name or 'name|' key prefix (atlas result keys are '<task>|L..N..')."""
    return bool(re.search(r'["\']'+re.escape(t)+r'(["\']|\|)',txt))
def exposure_report(strict=True):
    rep=dict(files=[],hits={});big=[f for f in exposure_files()]
    for f in big:
        try:txt=open(f,encoding='utf-8',errors='ignore').read()
        except Exception:continue
        is_big=any(k in f for k in ('14B','32B'))
        rep['files'].append(os.path.relpath(f,ROOT))
        for t in HELDOUT:
            if _mentions(txt,t) and (is_big or 'paper_L' in f):rep['hits'].setdefault(t,[]).append(os.path.relpath(f,ROOT))
    rep['n_files']=len(rep['files'])
    # positive control of the detector: exposed tasks must be found (pronoun_so, sva_was, yesno at least)
    pc={}
    for f in big:
        if not any(k in f for k in ('14B','32B')):continue
        try:txt=open(f,encoding='utf-8',errors='ignore').read()
        except Exception:continue
        for t in ('pronoun_so','sva_was','yesno'):
            if _mentions(txt,t):pc[t]=pc.get(t,0)+1
    rep['positive_control']=pc
    if strict and not SMALL:assert all(pc.get(t) for t in ('pronoun_so','sva_was','yesno')),('exposure detector failed its positive control',pc)
    if strict and not SMALL:assert not rep['hits'],('held-out task already used in a 14B/32B artefact',rep['hits'])
    return rep
# ------------------------------------------------------------------ rows (same procedure as stream_atlas.main, held-out tasks)
def rows(sh):
    from atlas import stream_atlas as SA
    from atlas.tasks import build
    SA.CONTRAST=dict(HELD_CONTRAST)
    rr=[r for r in build(sh,max_per_task=PER_TASK*2,tasks=HELDOUT,version=3)]
    for r in rr:r['ids']=sh.ids([r['text']])[0]
    rng=np.random.default_rng(11)
    fit,test,info=SA.select_rows(rr,PER_TASK,rng,'hash',3)
    return fit,test,info
def rows_digest(fit,test):
    d={}
    for t in HELDOUT:
        d[t]=dict(fit=sha_obj([r['text'] for r in fit if r['task']==t]),test=sha_obj([r['text'] for r in test if r['task']==t]),
                  n_fit=sum(r['task']==t for r in fit),n_test=sum(r['task']==t for r in test))
    return d
def lowprio(threads=2):
    import torch;torch.set_num_threads(threads);os.environ['ATLAS_THREADS']=str(threads)
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:print('nice failed',e,flush=True)
