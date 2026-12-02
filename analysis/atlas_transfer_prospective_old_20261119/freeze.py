"""Zapis FROZEN.json (sha plików protokołu + stan warunków zamrożenia + sha/mtime istniejących plików I35)."""
import hashlib,json,datetime,os,glob
from pathlib import Path
os.chdir(Path(__file__).parent)
fs=['PREREG.md','analyze.py','select.py','tasks_new.py','tasks_new_dry.json','inventory.py','inventory.json','PRE_RANKS_R_RULE.json','REVIEW_FABLE.md']
def sha(f):return hashlib.sha256(open(f,'rb').read()).hexdigest()
i35={Path(f).as_posix():dict(sha256=sha(f),mtime=datetime.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec='seconds'))
     for f in glob.glob('../atlas/heavy_1116/I35/*') if os.path.isfile(f) and os.path.getsize(f)<300e6}
cond=dict(i35_result_exists=os.path.exists('../atlas/heavy_1116/I35/result.json'),
          atlas27_exists=os.path.exists('../atlas/heavy_1116/I35/Qwen3.5-27B_atlasI35.json'),
          ancestor_ranks_result_exists=os.path.exists('../atlas_transfer_full_20261118/ancestor_ranks/result.json'))
assert not any(cond.values()),('warunek zamrożenia naruszony',cond)
d=dict(frozen_at=datetime.datetime.now().isoformat(timespec='seconds'),
       review='REVIEW_FABLE.md: runda 1 CHANGES_REQUESTED (8 high, zamknięte), runda 2 CHANGES_REQUESTED wąsko (N1–N3); N1–N3 wdrożone z testami w selfteście; recenzent R2.4: po wdrożeniu można zamrażać bez kolejnej pełnej rundy, wystarczy przejście rozszerzonego selftestu',
       selftests='analyze.py --selftest OK; select.py --selftest OK (Python 3.13.11)',
       files={f:sha(f) for f in fs},conditions=cond,i35_files_existing=i35,
       pending='run.py -> FROZEN_run.json (budowa pred, select_r ramienia R, test równoważności wariantu od swojej warstwy) przed przebiegiem 1 rodzica; FROZEN_pred_<pair>_<arm>.json przed pierwszym forwardem dziecka')
Path('FROZEN.json').write_text(json.dumps(d,indent=1,ensure_ascii=False),encoding='utf-8')
print(d['frozen_at'],cond,len(i35))
