"""P10 — „Punkt zerowy tuż po DUS": czy asymetria clone_1/clone_2 istnieje w kroku 0?  (PLAN.md, sekcja P10)

Rodzic: models/Qwen2.5-0.5B (24 warstwy). Dziecko DUS budowane w pamięci: warstwy 0..17, kopia 6..17, potem 18..23 -> 36.
Para klonów warstwy rodzica L in 6..17: clone_1 = L, clone_2 = L+12 (indeksy dziecka). Neuron = współrzędna iloczynu
SwiGLU (wejście down_proj), ablacja = wyzerowanie tej współrzędnej na OSTATNIEJ pozycji (jak LINEAGE/midblock).
Miara: margines m = logit(pos) - logit(neg) na ostatniej pozycji; d = m_ablacja - m_baza (średnia w klasie docelowej).

Tryby:
  --selftest             mini-Qwen2 FP32 z losowymi wagami (< 2 min): DUS bitowo, sham = 0, parytet ablacji (KV-cache vs
                         pełny forward HF), atrybucja vs różnica skończona, wybór + kontrola dopasowana, bramka (min n,
                         etykieta odwrócona), równość aktywacji clone_1 = rodzic, równa dawka, wznowienie + STOP, limit pauzy
                         RAM, krok treningu + stan wznowienia, integracja ścieżki etapu 0 + checkpoint 0.
  --smoke                ≤1 min: prawdziwy tokenizer + Qwen2.5-0.5B, DUS w pamięci, równość bitowa, jeden krok forward.
  --freeze               wybór par WYŁĄCZNIE w rodzicu (atrybucja na SEL=FIT, weryfikacja ablacją na PRED, kontrola
                         dopasowana wg |d| rodzica na PRED) -> FROZEN_P10.json. Blokada budowy dziecka.
  run --stage 0          TEST: rodzic, dziecko (clone_1, clone_2, joint, kontrole dopasowane, losowe, równa dawka), strata LM,
                         sprawdzenia na prawdziwym modelu -> WYNIK_P10_stage0.json z werdyktem twardej bramki.
  run --stage 1 --pilot-steps 5   pilot czasu/RAM -> eta_stage1.json (szczyt > wolny RAM - 2 GiB albo ETA > 6 h -> STOP)
  run --stage 1          krótki dalszy trening (warunkowo) z pomiarem na checkpointach.
  --analyze-only         przelicza WYNIK_P10_stage0.json z zapisanych jednostek.

Klasyfikacja scenariuszy: `classify_pair` importowane (importlib) z
analysis/lineage_v5_20261121/midblock_yi_pilot/run_midblock_yi.py — bez kopii. Progi tau: dokładnie jak midblock analyze():
pojedyncze = {ctrl1_matched, ctrl1_random, ctrl2_matched, ctrl2_random} po jednej na parę, łączne = ctrl_joint (dopasowana),
tau = max(0.02, p95(|d|)) w klasie docelowej. Formuła jest w midblock inline w analyze(), tu w `taus_from_controls`.
Kodowanie wyjścia: 0 OK, 4 STOP (wznawialne), 5 przerwanie z braku RAM (wznawialne).
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_THREADS = int(os.environ.get('P10_THREADS', '3'))
os.environ['OMP_NUM_THREADS'] = str(_THREADS)
os.environ['MKL_NUM_THREADS'] = str(_THREADS)
os.environ.setdefault('ATLAS_THREADS', str(_THREADS))

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIN_DIR = ROOT / 'analysis' / 'lineage_v5_20261121'
MB_PATH = LIN_DIR / 'midblock_yi_pilot' / 'run_midblock_yi.py'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(LIN_DIR))

MODEL_DIR = ROOT / 'models' / 'Qwen2.5-0.5B'
CORPUS = ROOT / 'data' / 'b2' / 'corpus.jsonl'
BOUND_CODE = [MB_PATH, LIN_DIR / 'e3_tasks.py', ROOT / 'atlas' / 'stream_redundancy.py', ROOT / 'atlas' / 'lineage_v5_common.py']

# --- protokół (PLAN.md P10 + poprawki recenzji RECENZJA_FABLE_P10.md) ---
TASKS = ['num_close', 'yesno', 'sva_was', 'pronoun_distract']   # = midblock TASKS (sprawdzane przy imporcie)
CAP = 48                                                         # = midblock CAP
N_PARENT_LAYERS = 24
COPY_START, COPY_END = 6, 18                                     # kopiowany blok 6..17
OFFSET = COPY_END - COPY_START                                   # 12: clone_2 = L + 12
SEL_LAYERS = list(range(COPY_START, COPY_END))
TOPK_CAND = 20
D_MIN = 0.10
N_RAND_VERIFY = 10
RAND_PCTL = 95
MAX_PER_TASK = 5
TARGET_PAIRS = (15, 20)
N_NOISE_PAIRS = 10
SEED = 20261202
GATE_ONE_SIDED_HI = 0.70
GATE_CLONE2_HI = 0.80          # także próg dla gałęzi odwróconej (clone_1)
GATE_ONE_SIDED_LO = 0.30
GATE_MIN_ACTIVE = 10           # H1
GATE_MIN_ONE_SIDED = 5         # H1
CHANCE_ACC_MAX = 0.55          # M2: dokładność dziecka ≤ 0.55 (2 klasy) = rozpad zadania (doradczo)
ACT_EQ_TOL = 1e-6              # H2/L8: |a(clone_1) - a(rodzic)| <= ACT_EQ_TOL * max(1, max|a_rodzic|) w kroku 0
SENS_TAUS = (0.05, 0.075)      # M3: wrażliwość bramki (doradczo)
# --- strata LM / etap 1 ---
SEQ = 256
N_EVAL_SEQ = int(os.environ.get('P10_N_EVAL_SEQ', '32'))
EVAL_SOURCE = 'wikitext-103-raw-v1/test'
MICRO_BS, ACCUM = 2, 8
LR, WARMUP = 2e-5, 20
CKPTS = [0, 25, 50, 100, 200, 400]
CKPTS_800 = CKPTS + [800]
ETA_LIMIT_H = 6.0
RAM_MARGIN_GB = 2.0
RESUME_EVERY_STEPS = 25        # H3
RESUME_EVERY_S = 900           # H3: albo co 15 min, co nastąpi pierwsze

RAM_PAUSE_GB = float(os.environ.get('RAM_PAUSE_GB', '1.0'))
PAUSE_LIMIT_S = float(os.environ.get('P10_RAM_PAUSE_LIMIT_S', '1800'))   # M6: 30 min
PAUSE_SLEEP_S = 60.0
MIN_FREE_START_GB = float(os.environ.get('P10_MIN_FREE_GB', '3.5'))      # M6: przed załadowaniem modelu w etapie 0
FROZEN_PATH = HERE / 'FROZEN_P10.json'
UNITS_FREEZE = HERE / 'units_freeze'
UNITS_S0 = HERE / 'units_stage0'
CHECKS_S0 = HERE / 'checks_stage0.json'
RESULT_S0 = HERE / 'WYNIK_P10_stage0.json'
S1_DIR = HERE / 'stage1'
ETA_S1 = HERE / 'eta_stage1.json'
STOP_PATH = HERE / 'STOP'
LOG_PATH = HERE / 'p10.log'
FREEZE_TAG = 'freeze/p10-dus-zero/20261202'

T0 = time.time()
_GROWN_FORBIDDEN = False


class StopRun(Exception):
    pass


class RamAbort(Exception):
    pass


# ================================================================== narzędzia
def log(*args):
    msg = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(a) for a in args)
    print(msg, flush=True)
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as fh:
            fh.write(msg + '\n')
    except Exception:
        pass


def jdump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True, default=float), encoding='utf-8')
    os.replace(tmp, path)


def jload(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).hexdigest()


def sha_file(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for buf in iter(lambda: fh.read(chunk), b''):
            h.update(buf)
    return h.hexdigest()


def lowprio(threads=None):
    torch.set_num_threads(threads or _THREADS)
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    except Exception as exc:
        log('nice failed:', exc)


def free_gb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def proc_stats():
    import psutil
    m = psutil.Process().memory_info()
    return dict(rss_gib=m.rss / 2 ** 30, peak_gib=getattr(m, 'peak_wset', m.rss) / 2 ** 30, free_ram_gib=free_gb())


def guard(stop_path=None):
    """STOP -> StopRun; wolny RAM < RAM_PAUSE_GB -> pauza, ale najwyżej PAUSE_LIMIT_S, potem RamAbort (kod 5)."""
    sp = stop_path or STOP_PATH
    if sp.exists():
        raise StopRun('plik STOP obecny')
    t_pause = None
    while free_gb() < RAM_PAUSE_GB:
        if t_pause is None:
            t_pause = time.time()
        if time.time() - t_pause > PAUSE_LIMIT_S:
            msg = (f'PRZERWANIE: wolny RAM < {RAM_PAUSE_GB} GiB dłużej niż {PAUSE_LIMIT_S / 60:.0f} min — kończę (kod 5); '
                   f'jednostki zapisane, wznowienie tym samym poleceniem')
            log(msg)
            raise RamAbort(msg)
        log(f'wolny RAM {free_gb():.2f} GiB < {RAM_PAUSE_GB} — pauza {PAUSE_SLEEP_S:.0f} s')
        time.sleep(PAUSE_SLEEP_S)
        if sp.exists():
            raise StopRun('plik STOP obecny')


def git_info(paths=()):
    def g(*a):
        try:
            return subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return None
    head = g('rev-parse', 'HEAD')
    dirty = {str(Path(p).relative_to(ROOT)): bool(g('status', '--porcelain', '--', str(p))) for p in paths}
    return dict(head=head, dirty=dirty)


def tag_exists():
    try:
        r = subprocess.run(['git', '-C', str(ROOT), 'tag', '-l', FREEZE_TAG], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() == FREEZE_TAG
    except Exception:
        return False


class Progress:
    def __init__(self, total, label):
        self.total, self.label, self.done, self.work_s, self.n_work = total, label, 0, 0.0, 0

    def tick(self, sec, what, skipped=False):
        self.done += 1
        if skipped:
            return
        self.work_s += sec
        self.n_work += 1
        rem = (self.total - self.done) * self.work_s / max(self.n_work, 1)
        st = proc_stats()
        log(f'[{self.label}] {self.done}/{self.total} ({100.0 * self.done / max(self.total, 1):.1f}%) ETA {rem / 60:.1f} min | '
            f'{what} {sec:.2f}s | rss={st["rss_gib"]:.2f} peak={st["peak_gib"]:.2f} free={st["free_ram_gib"]:.2f} GiB')


_MB = None


def mb():
    """Import midblock przez importlib (moduł lekki: setdefault env, sys.path, importy). Używamy classify_pair, TASKS, CAP."""
    global _MB
    if _MB is None:
        spec = importlib.util.spec_from_file_location('p10_midblock_ref', str(MB_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert list(mod.TASKS) == TASKS, (mod.TASKS, TASKS)
        assert int(mod.CAP) == CAP
        _MB = mod
    return _MB


def taus_from_controls(single_abs, joint_abs):
    """Ta sama formuła co midblock analyze() (run_midblock_yi.py:1200-1201): tau = max(0.02, p95(|d_ctrl|))."""
    return max(0.02, float(np.percentile(single_abs, 95))), max(0.02, float(np.percentile(joint_abs, 95)))


# ================================================================== jednostki: jeden plik JSON na jednostkę (atomowo)
def unit_file(udir, key):
    return Path(udir) / (hashlib.sha1(key.encode('utf-8')).hexdigest()[:24] + '.json')


def has_unit(udir, key):
    return unit_file(udir, key).exists()


def save_unit(udir, key, val):
    jdump(unit_file(udir, key), dict(key=key, val=val))


def get_unit(udir, key):
    return jload(unit_file(udir, key))['val']


def load_units(udir, prefix=None):
    out = {}
    if not Path(udir).exists():
        return out
    for f in Path(udir).glob('*.json'):
        o = jload(f)
        if prefix is None or o['key'].startswith(prefix):
            out[o['key']] = o['val']
    return out


# ================================================================== dane
def build_task_rows(tok):
    from atlas.stream_redundancy import Shim
    import e3_tasks as ET
    rows_all, info = ET.build_rows(Shim(tok), cap=CAP)
    rows, dropped = {}, {}
    for t in TASKS:
        tinfo = info.get(t)
        if not tinfo or not tinfo['candidate']:
            dropped[t] = None if not tinfo else tinfo['reason']
            continue
        rows[t] = {s: [dict(text=r['text'], ids=list(map(int, r['ids'])), pos_id=int(r['pos_id']), neg_id=int(r['neg_id']),
                            cls=r['cls'], block=r['block'], set=r['set'], task=t)
                       for r in rows_all if r['task'] == t and r['set'] == s] for s in ('SEL', 'PRED', 'TEST')}
        for s in ('SEL', 'PRED', 'TEST'):
            for c in tinfo['classes']:
                n = sum(r['cls'] == c for r in rows[t][s])
                if n < 24:
                    dropped[t] = f'za mało wierszy {s}/{c}: {n}'
        if t in dropped:
            rows.pop(t)
    counts = {t: {s: {c: sum(r['cls'] == c for r in v) for c in sorted({r['cls'] for r in v})} for s, v in d.items()} for t, d in rows.items()}
    return rows, dropped, counts


def rows_sha(rows_t_s):
    return sha_obj([(r['text'], r['ids'], r['pos_id'], r['neg_id'], r['cls'], r['block']) for r in rows_t_s])


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR)


def load_parent(dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype, attn_implementation='eager')
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def corpus_docs():
    with open(CORPUS, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh]


def pack_sequences(tok, docs, n_tokens_needed=None):
    """Dokumenty w kolejności sha256(id) (deterministycznie), konkatenacja z EOS, cięcie na okna SEQ."""
    docs = sorted(docs, key=lambda r: hashlib.sha256(f'p10|{r["id"]}'.encode()).hexdigest())
    eos = tok.eos_token_id
    buf, used = [], []
    for r in docs:
        buf.extend(tok(r['text'], add_special_tokens=False)['input_ids'] + [eos])
        used.append(r['id'])
        if n_tokens_needed and len(buf) >= n_tokens_needed:
            break
    n = len(buf) // SEQ
    return np.array(buf[:n * SEQ], dtype=np.int64).reshape(n, SEQ), used


def eval_sequences(tok):
    docs = [r for r in corpus_docs() if r['source'] == EVAL_SOURCE]
    seqs, used = pack_sequences(tok, docs, n_tokens_needed=N_EVAL_SEQ * SEQ + SEQ)
    return seqs[:N_EVAL_SEQ], used


# ================================================================== DUS
def layer_hash(layer):
    h = hashlib.sha256()
    for k, v in sorted(layer.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def grow_dus(model, copy_start=COPY_START, copy_end=COPY_END, verify=True):
    """W miejscu: warstwy 0..copy_end-1, głęboka kopia copy_start..copy_end-1, potem copy_end..n-1.
    Ustawia self_attn.layer_idx, config.num_hidden_layers i config.layer_types (bez tego HF wykona tylko pierwsze n warstw)."""
    assert not _GROWN_FORBIDDEN, 'model rozrośnięty zabroniony w trybie --freeze'
    layers = model.model.layers
    n = len(layers)
    pre_hash = {l: layer_hash(layers[l]) for l in range(copy_start, copy_end)} if verify else None
    src = list(range(copy_end)) + list(range(copy_start, copy_end)) + list(range(copy_end, n))
    new, seen = [], set()
    for s in src:
        if s in seen:
            new.append(copy.deepcopy(layers[s]))
        else:
            seen.add(s)
            new.append(layers[s])
    model.model.layers = torch.nn.ModuleList(new)
    for i, lay in enumerate(new):
        lay.self_attn.layer_idx = i
    cfg = model.config
    old_types = list(cfg.layer_types) if getattr(cfg, 'layer_types', None) else ['full_attention'] * n
    cfg.num_hidden_layers = len(new)
    cfg.layer_types = [old_types[s] for s in src]
    if model.model.config is not cfg:
        model.model.config.num_hidden_layers = len(new)
        model.model.config.layer_types = cfg.layer_types
    check = None
    if verify:
        off = copy_end - copy_start
        bad = []
        for l in range(copy_start, copy_end):
            a, b = new[l], new[l + off]
            assert a is not b
            for (ka, va), (kb, vb) in zip(sorted(a.state_dict().items()), sorted(b.state_dict().items())):
                assert ka == kb
                if not torch.equal(va, vb) or va.data_ptr() == vb.data_ptr():
                    bad.append((l, ka))
            if layer_hash(a) != pre_hash[l] or layer_hash(b) != pre_hash[l]:
                bad.append((l, 'hash'))
        assert not bad, f'kopie DUS nie są bitowo równe / dzielą pamięć: {bad[:5]}'
        check = dict(n_layers=len(new), src=src, bitwise_equal_pairs=copy_end - copy_start, layer_sha256=pre_hash, PASS=True)
    return src, check


# ================================================================== edycje i silnik pomiaru (KV-cache, ostatnia pozycja)
def _norm_edit(e):
    """(n, fac[, sub]): x_last[n] <- x_last[n]*(1-fac) - sub[wiersz]. fac=1 zero, fac=0 sham, sub = równa dawka."""
    return int(e[0]), float(e[1]), (None if len(e) < 3 or e[2] is None else np.asarray(e[2], dtype=np.float32))


def edits_json(edits):
    return {str(l): [[n, f, None if s is None else 'sub_parent_act'] for n, f, s in map(_norm_edit, eds)] for l, eds in edits.items()}


def register_edit_hooks(model, edits, ctx=None, capture=None):
    """Hooki na wejściu down_proj. capture[(l,n)] = wartość PRZED edycją (np. clone_2 po ablacji clone_1 w joint)."""
    hooks = []
    for l, eds in edits.items():
        eds_n = [_norm_edit(e) for e in eds]

        def make(l_, eds_):
            def pre(mod, args):
                x = args[0].clone()
                for n, fac, sub in eds_:
                    if capture is not None:
                        capture[(l_, n)] = x[:, -1, n].detach().clone()
                    v = x[:, -1, n] * (1.0 - fac)
                    if sub is not None:
                        v = v - torch.as_tensor(sub, dtype=x.dtype)[ctx['idx']]
                    x[:, -1, n] = v
                return (x,)
            return pre
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(make(int(l), eds_n)))
    return hooks


def full_forward_margins(model, rows, edits):
    """Referencja niezależna od cache: pełny forward HF (bez cache) wiersz po wierszu, edycja na ostatniej pozycji."""
    ctx = {}
    hooks = register_edit_hooks(model, edits, ctx)
    out = []
    try:
        with torch.inference_mode():
            for i, r in enumerate(rows):
                ctx['idx'] = torch.tensor([i])
                lo = model(torch.tensor([r['ids']]), use_cache=False).logits[0, -1]
                out.append(float(lo[r['pos_id']] - lo[r['neg_id']]))
    finally:
        for hk in hooks:
            hk.remove()
    return np.array(out)


class Engine:
    """Prefiks (tokeny 0..T-2) liczony raz z KV-cache dla każdej grupy długości; wariant = jeden krok ostatniego tokena
    z hookami na wejściu down_proj. m = <h_final_last, E[pos]-E[neg]> (lm_head bez biasu, wiązane embeddingi).
    act_base[l] = aktywacje SwiGLU ostatniej pozycji wszystkich warstw w przebiegu bazowym [n_rows, ff]."""

    def __init__(self, model, rows):
        from transformers import DynamicCache
        self.model, self.rows = model, rows
        self.inner = model.model
        W = model.get_output_embeddings().weight
        self.groups, self.ctx = [], {}
        by = {}
        for i, r in enumerate(rows):
            by.setdefault(len(r['ids']), []).append(i)
        with torch.inference_mode():
            for T, idx in sorted(by.items()):
                assert T >= 2, 'wiersz o długości 1 nieobsługiwany'
                ids = torch.tensor([rows[i]['ids'] for i in idx], dtype=torch.long)
                du = (W[[rows[i]['pos_id'] for i in idx]] - W[[rows[i]['neg_id'] for i in idx]]).float()
                cache = DynamicCache(config=model.config)
                self.inner(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True)
                self.groups.append(dict(T=T, idx=torch.tensor(idx), ids=ids, du=du, cache=cache))
        nL, ff = len(self.inner.layers), model.config.intermediate_size
        self.act_base = {l: np.zeros((len(rows), ff), dtype=np.float32) for l in range(nL)}
        cur = {}
        hooks = [self.inner.layers[l].mlp.down_proj.register_forward_pre_hook(
            (lambda l_: (lambda mod, args: cur.__setitem__(l_, args[0][:, -1].detach().float().numpy().copy())))(l)) for l in range(nL)]
        try:
            self.base, _ = self._run({}, cur_store=(cur, self.act_base))
        finally:
            for hk in hooks:
                hk.remove()

    def _run(self, edits, capture=False, cur_store=None):
        cap_g = {}
        hooks = register_edit_hooks(self.model, edits, self.ctx, cap_g if capture else None)
        out = np.zeros(len(self.rows), dtype=np.float64)
        pre = {}
        try:
            with torch.inference_mode():
                for g in self.groups:
                    self.ctx['idx'] = g['idx']
                    cap_g.clear()
                    o = self.inner(input_ids=g['ids'][:, -1:], past_key_values=g['cache'], use_cache=True)
                    g['cache'].crop(g['T'] - 1)
                    h = o.last_hidden_state[:, -1].float()
                    out[g['idx'].numpy()] = (h * g['du']).sum(-1).double().numpy()
                    for k, v in cap_g.items():
                        pre.setdefault(k, np.zeros(len(self.rows), dtype=np.float32))[g['idx'].numpy()] = v.float().numpy()
                    if cur_store is not None:
                        cur, store = cur_store
                        for l, a in cur.items():
                            store[l][g['idx'].numpy()] = a
                        cur.clear()
        finally:
            for hk in hooks:
                hk.remove()
        return out, pre

    def margins(self, edits):
        return self._run(edits, capture=True)

    def d(self, edits):
        m, pre = self.margins(edits)
        return m - self.base, pre

    def self_check(self, tol=1e-5):
        diff = float(np.abs(self.margins({})[0] - self.base).max())
        assert diff <= tol, f'KV self-check: baza zmieniona o {diff}'
        return diff


def attribution(model, rows, layers, chunk=16):
    """Attribution patching: a_n * dm/da_n dla współrzędnej SwiGLU (wejście down_proj) na ostatniej pozycji.
    Zwraca {l: np.array [n_rows, ff]}. Parametry zamrożone; gradient przez inputs_embeds (cały graf zachowany).
    M5: porcje ≤ chunk wierszy (wynik identyczny — gradient liczony z sumy po wierszach), guard() na porcję."""
    W = model.get_output_embeddings().weight
    ff = model.config.intermediate_size
    res = {l: np.zeros((len(rows), ff), dtype=np.float64) for l in layers}
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(len(r['ids']), []).append(i)
    for T, idx_all in sorted(by.items()):
        for c0 in range(0, len(idx_all), chunk):
            guard()
            idx = idx_all[c0:c0 + chunk]
            ids = torch.tensor([rows[i]['ids'] for i in idx], dtype=torch.long)
            du = (W[[rows[i]['pos_id'] for i in idx]] - W[[rows[i]['neg_id'] for i in idx]]).detach().float()
            store, hooks = {}, []
            for l in layers:
                def make(l_):
                    def pre(mod, args):
                        x = args[0]
                        x.retain_grad()
                        store[l_] = x
                    return pre
                hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(make(l)))
            try:
                emb = model.model.embed_tokens(ids).detach().requires_grad_(True)
                h = model.model(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1].float()
                (h * du).sum().backward()
                for l in layers:
                    x = store[l]
                    res[l][idx] = (x[:, -1].detach() * x.grad[:, -1]).double().numpy()
            finally:
                for hk in hooks:
                    hk.remove()
                store.clear()
    return res


# ================================================================== pętla jednostek (atomowy zapis + wznowienie)
def ensure_base_unit(udir, which, task, eng):
    key = f'base|{which}|{task}'
    if not has_unit(udir, key):
        save_unit(udir, key, dict(base=[float(x) for x in eng.base], cls=[r['cls'] for r in eng.rows],
                                  acc=float(np.mean(eng.base > 0))))


def run_units(specs, udir, engines_fn, label, stop_after=None, stop_path=None, on_unit=None):
    """specs: lista (key, task, edits). Jednostka = jeden wariant = jeden plik. Zapis: d, marginesy bazowe, aktywacje
    edytowanych neuronów w przebiegu bazowym (act_base) i tuż przed edycją w wariancie (act_pre)."""
    pg = Progress(len(specs), label)
    n_new = 0
    cur_task, eng = None, None
    for key, task, edits in specs:
        if has_unit(udir, key):
            pg.tick(0, key, skipped=True)
            continue
        guard(stop_path)
        if task != cur_task:
            if eng is not None:
                eng.self_check()
            eng = engines_fn(task)
            cur_task = task
            ensure_base_unit(udir, key.split('|')[0], task, eng)
        t = time.time()
        d, pre = eng.d(edits)
        act_base = {f'L{l}N{n}': [float(x) for x in eng.act_base[int(l)][:, n]] for l, eds in edits.items() for n, _, _ in map(_norm_edit, eds)}
        save_unit(udir, key, dict(d=[float(x) for x in d], base=[float(x) for x in eng.base], act_base=act_base,
                                  act_pre={f'L{l}N{n}': [float(x) for x in v] for (l, n), v in pre.items()}, edits=edits_json(edits)))
        if on_unit is not None:
            on_unit(key, get_unit(udir, key))
        pg.tick(time.time() - t, key)
        n_new += 1
        if stop_after is not None and n_new >= stop_after:
            raise StopRun(f'symulowane przerwanie po {n_new} jednostkach')
    if eng is not None:
        eng.self_check()
    return load_units(udir)


def by_class_mean(d, rows):
    out = {}
    for c in sorted({r['cls'] for r in rows}):
        m = np.array([r['cls'] == c for r in rows])
        out[c] = float(np.asarray(d, dtype=np.float64)[m].mean())
    return out


# ================================================================== wybór w rodzicu (--freeze)
def select_pairs(model, rows, udir, d_min=D_MIN, topk=TOPK_CAND, n_rand=N_RAND_VERIFY, max_per_task=MAX_PER_TASK,
                 layers=SEL_LAYERS, ff=None, stop_after=None):
    """rows: {task: {'SEL':[...], 'PRED':[...]}}. Tylko rodzic. Zwraca (pairs, stats).
    Kontrola dopasowana (N1, jak midblock run_midblock_yi.py:706-748, ale w rodzicu i z góry): ten sam L,
    j = argmin |log(am_j/am_n)| + |log(wn_j/wn_n)|, am = średnie |a| ostatniej pozycji na PRED rodzica (wszystkie wiersze
    zadania, przebieg bazowy), wn = ||w_down[:, j]||. Wykluczone: kandydaci top-20 WSZYSTKICH zadań, cele, losowe neurony
    weryfikacji wszystkich zadań i wcześniej wybrane kontrole tej warstwy. Bez efektów ablacji."""
    ff = ff or model.config.intermediate_size
    tasks = [x for x in TASKS if x in rows]
    params = dict(layers=list(layers), topk=topk, n_rand=n_rand, d_min=d_min, max_per_task=max_per_task,
                  matched='log|act|+log||w_down|| (rodzic, PRED)', seed=SEED, ff=ff,
                  rows={t: [rows_sha(rows[t]['SEL']), rows_sha(rows[t]['PRED'])] for t in tasks})
    psha = sha_obj(params)[:12]
    P = f'pred{psha}'
    Path(udir).mkdir(parents=True, exist_ok=True)
    used = set()                     # (L, n) celów z wcześniejszych zadań
    all_cand, all_rand = set(), set()
    am_by_task = {}
    accepted, stats = [], {}
    for t in tasks:
        npz = Path(udir) / f'attr_{t}_{psha}.npz'
        if not npz.exists():
            ts = time.time()
            A = attribution(model, rows[t]['SEL'], layers)
            classes = sorted({r['cls'] for r in rows[t]['SEL']})
            arr = {}
            for c in classes:
                msk = np.array([r['cls'] == c for r in rows[t]['SEL']])
                arr[f'm_{c}'] = np.stack([A[l][msk].mean(0) for l in layers])
            tmp = npz.with_name(npz.stem + '.tmp.npz')
            with open(tmp, 'wb') as fh:
                np.savez(fh, classes=np.array(classes), **arr)
            os.replace(tmp, npz)
            log(f'atrybucja {t}: {len(rows[t]["SEL"])} wierszy SEL ({time.time() - ts:.1f}s)')
        z = np.load(npz)
        classes = [str(c) for c in z['classes']]
        means = {c: z[f'm_{c}'] for c in classes}           # [len(layers), ff]
        absmax = np.max(np.stack([np.abs(means[c]) for c in classes]), 0)
        argc = np.argmax(np.stack([np.abs(means[c]) for c in classes]), 0)
        order = np.lexsort((np.tile(np.arange(ff), len(layers)), np.repeat(np.arange(len(layers)), ff), -absmax.ravel()))
        top = []
        for flat in order:
            i, n = divmod(int(flat), ff)
            l = layers[i]
            if (l, n) in used:
                continue
            c = classes[int(argc[i, n])]
            top.append(dict(L=l, n=n, target_cls=c, attr=float(means[c][i, n]), attr_abs=float(absmax[i, n])))
            if len(top) >= topk:
                break
        cand_by_l = {}
        for c in top:
            cand_by_l.setdefault(c['L'], set()).add(c['n'])
            all_cand.add((c['L'], c['n']))
        rand_by_l = {}
        for l in sorted(cand_by_l):
            rng = np.random.default_rng([SEED, TASKS.index(t), l, 1])
            pool = [j for j in range(ff) if j not in cand_by_l[l] and (l, j) not in used]
            rand_by_l[l] = sorted(int(x) for x in rng.choice(pool, size=n_rand, replace=False))
            all_rand.update((l, r) for r in rand_by_l[l])
        eng_cache = {}

        def eng_fn(task):
            if task not in eng_cache:
                eng_cache.clear()
                eng_cache[task] = Engine(model, rows[task]['PRED'])
            return eng_cache[task]
        specs = [(f'{P}|{t}|cand|L{c["L"]}N{c["n"]}', t, {c['L']: [(c['n'], 1.0)]}) for c in top]
        specs += [(f'{P}|{t}|rand|L{l}N{r}', t, {l: [(r, 1.0)]}) for l in sorted(rand_by_l) for r in rand_by_l[l]]
        units = run_units(specs, udir, eng_fn, f'freeze-PRED {t}', stop_after=stop_after)
        prow = rows[t]['PRED']
        dpred = lambda kind, l, n, tc: by_class_mean(units[f'{P}|{t}|{kind}|L{l}N{n}']['d'], prow)[tc]
        verified = []
        for c in top:
            d_c = dpred('cand', c['L'], c['n'], c['target_cls'])
            rabs = [abs(dpred('rand', c['L'], r, c['target_cls'])) for r in rand_by_l[c['L']]]
            p95 = float(np.percentile(rabs, RAND_PCTL))
            ok = abs(d_c) >= d_min and abs(d_c) > p95
            verified.append(dict(c, d_pred=d_c, rand_p95_abs=p95, rand_neurons=rand_by_l[c['L']], verified=bool(ok)))
        acc = sorted([v for v in verified if v['verified']], key=lambda v: (-abs(v['d_pred']), v['L'], v['n']))[:max_per_task]
        for v in acc:
            used.add((v['L'], v['n']))
            accepted.append((t, v))
        # średnie |a| na PRED rodzica (przebieg bazowy — bez etykiet i efektów) dla warstw przyjętych celów
        acc_layers = sorted({v['L'] for v in acc})
        if acc_layers:
            akey = f'{P}am|{t}'
            if not has_unit(udir, akey):
                eng = eng_fn(t)
                save_unit(udir, akey, {str(l): [float(x) for x in np.abs(eng.act_base[l]).mean(0)] for l in acc_layers})
            am_by_task[t] = {int(l): np.array(v, dtype=np.float64) for l, v in get_unit(udir, akey).items()}
        eng_cache.clear()
        stats[t] = dict(n_candidates=len(top), n_verified=sum(v['verified'] for v in verified), n_chosen=len(acc), candidates=verified)
        log(f'wybór {t}: kandydaci={len(top)} zweryfikowane={stats[t]["n_verified"]} wybrane={len(acc)}')
    # --- kontrole dopasowane (N1): po wszystkich zadaniach, żeby wykluczyć top-20 każdego zadania
    pairs = []
    chosen_by_l = {}
    for t, v in accepted:
        l, n = v['L'], v['n']
        am = np.clip(am_by_task[t][l], 1e-6, None)
        wn = np.clip(model.model.layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).numpy().astype(np.float64), 1e-6, None)
        dist = np.abs(np.log(am / am[n])) + np.abs(np.log(wn / wn[n]))
        excl = {j for (ll, j) in (all_cand | all_rand | used) if ll == l} | chosen_by_l.get(l, set())
        dist[sorted(excl)] = np.inf
        j = int(np.argmin(dist))
        assert np.isfinite(dist[j]), f'brak kandydata kontroli dopasowanej dla L{l}N{n}'
        chosen_by_l.setdefault(l, set()).add(j)
        pairs.append(dict(
            pair_id=f'P{len(pairs) + 1:02d}_{t}_L{l}N{n}', task=t, target_cls=v['target_cls'],
            L=l, n=n, clone_1_L=l, clone_2_L=l + OFFSET,
            attr_sel=v['attr'], d_pred=v['d_pred'], rand_p95_abs_pred=v['rand_p95_abs'],
            ctrl_matched=j, ctrl_matched_dist=float(dist[j]), abs_act_target=float(am[n]), abs_act_ctrl=float(am[j]),
            wnorm_target=float(wn[n]), wnorm_ctrl=float(wn[j])))
    return pairs, dict(per_task=stats, params=params, params_sha=psha,
                       excluded_for_matched=dict(n_candidates_all_tasks=len(all_cand), n_random_verify=len(all_rand)),
                       candidates_all=sorted([int(ll), int(jj)] for (ll, jj) in all_cand))


def noise_controls(pairs, ff, n=N_NOISE_PAIRS, cand=()):
    """Po n losowych indeksów r na (zadanie, L): para klonów (L, r) i (L+12, r), rozłączne z celami i kontrolami
    dopasowanymi tej warstwy. Do pary k-tej w (zadanie, L) przypisana kontrola losowa noise[k] (jak midblock: 1 losowa/parę)."""
    excl_by_l = {}
    for p in pairs:
        excl_by_l.setdefault(p['L'], set()).update({p['n'], p['ctrl_matched']})
    for ll, jj in cand:  # recenzja Fable, re-recenzja 2 (low): losowe kontrole rozłączne także z kandydatami top-20
        if ll in excl_by_l:
            excl_by_l[ll].add(int(jj))
    out = {}
    for t, l in sorted({(p['task'], p['L']) for p in pairs}):
        rng = np.random.default_rng([SEED, TASKS.index(t), l, 2])
        pool = [j for j in range(ff) if j not in excl_by_l[l]]
        out[f'{t}|{l}'] = sorted(int(x) for x in rng.choice(pool, size=n, replace=False))
    k_by = {}
    for p in pairs:
        key = f'{p["task"]}|{p["L"]}'
        k = k_by.get(key, 0)
        assert k < n, 'za mało losowych kontroli na (zadanie, L)'
        p['ctrl_random'] = out[key][k]
        k_by[key] = k + 1
    return out


def freeze():
    global _GROWN_FORBIDDEN
    _GROWN_FORBIDDEN = True
    lowprio()
    assert not tag_exists(), f'tag {FREEZE_TAG} już istnieje — ponowne zamrożenie niedozwolone'
    assert not (UNITS_S0.exists() and any(UNITS_S0.glob('*.json'))), 'istnieją jednostki etapu 0 — zamrożenie po fakcie niedozwolone'
    tok = load_tokenizer()
    rows, dropped, counts = build_task_rows(tok)
    log('wiersze:', counts, 'odrzucone zadania:', dropped)
    t = time.time()
    model_sha = sha_file(MODEL_DIR / 'model.safetensors')
    log(f'sha256 wag {model_sha[:16]} ({time.time() - t:.0f}s)')
    guard()
    model = load_parent()
    assert len(model.model.layers) == N_PARENT_LAYERS
    pairs, stats = select_pairs(model, rows, UNITS_FREEZE)
    ff = model.config.intermediate_size
    ctrls = noise_controls(pairs, ff, cand=stats.get('candidates_all', ()))
    n_pairs = len(pairs)
    if n_pairs < TARGET_PAIRS[0]:
        log(f'UWAGA: tylko {n_pairs} par < celu {TARGET_PAIRS[0]} — bramka wymaga >= {GATE_MIN_ACTIVE} aktywnych par w dziecku; '
            f'wynik może być NIEROZSTRZYGNIĘTE z powodu małego n')
    gi = git_info([Path(__file__), *BOUND_CODE])
    fz = dict(
        name='P10_dus_zero_stage0', created_at=time.strftime('%F %T'), label_if_committed='TEST',
        parent='Qwen2.5-0.5B', parent_weights_sha256=model_sha, dtype='float32', attn_implementation='eager',
        dus=dict(parent_layers=N_PARENT_LAYERS, copy_block=[COPY_START, COPY_END - 1], offset=OFFSET, grown_layers=N_PARENT_LAYERS + OFFSET),
        tasks_used=list(rows), tasks_dropped=dropped, row_counts=counts,
        rows_sha256={t: {s: rows_sha(rows[t][s]) for s in rows[t]} for t in rows},
        selection_rule=dict(fit_set='SEL (=FIT)', verify_set='PRED', layers=f'{COPY_START}..{COPY_END - 1}',
                            score='max_klasa |mean_FIT(a_n * dm/da_n)|, ostatnia pozycja', topk_per_task=TOPK_CAND,
                            verify=f'|d_PRED| >= {D_MIN} i > p{RAND_PCTL} |d| {N_RAND_VERIFY} losowych neuronów tej warstwy (klasa docelowa)',
                            order='zweryfikowane wg malejącego |d_PRED|', max_per_task=MAX_PER_TASK, unique_LN_across_tasks=True,
                            target_pairs=list(TARGET_PAIRS)),
        control_rule=dict(
            matched='jak midblock (run_midblock_yi.py:706-748), ale w rodzicu i z góry: ten sam L, argmin |log(am_j/am_n)| + |log(wn_j/wn_n)|, am = średnie |a| ostatniej pozycji na PRED rodzica, wn = ||w_down[:, j]||; wykluczeni kandydaci top-20 wszystkich zadań, cele, losowe weryfikacji, wcześniej wybrane kontrole; bez efektów ablacji',
            random=f'{N_NOISE_PAIRS} losowych r na (zadanie, L), para (L, r)+(L+{OFFSET}, r), seed={SEED}; k-ta para dostaje noise[k] jako ctrl_random',
            tau='midblock: single = {ctrlm_c1, ctrl_c1(r_pary), ctrlm_c2, ctrl_c2(r_pary)}, joint = ctrlm_joint; tau = max(0.02, p95)',
            equal_dose='DORADCZO: w clone_1 i clone_2 odjęta ta sama wartość a_rodzic (wiersz) od współrzędnej SwiGLU -> ten sam wektor delta = a*w_down w kroku 0'),
        gate=dict(type='twarda', min_active=GATE_MIN_ACTIVE, min_one_sided=GATE_MIN_ONE_SIDED, one_sided_hi=GATE_ONE_SIDED_HI,
                  direction_hi=GATE_CLONE2_HI, one_sided_lo=GATE_ONE_SIDED_LO,
                  labels=['ASYMETRIA_OBECNA_PRZY_INICJALIZACJI', 'ASYMETRIA_ODWROTNA_CLONE1', 'ASYMETRIA_NIEOBECNA_W_KROKU_0', 'NIEROZSTRZYGNIĘTE']),
        advisory=dict(validity=f'dokładność dziecka <= {CHANCE_ACC_MAX} = rozpad zadania; bramka bez zadań rozpadniętych',
                      tau_sensitivity=list(SENS_TAUS), equal_dose=True, noise_c2_vs_c1=True),
        n_pairs=n_pairs, target_met=TARGET_PAIRS[0] <= n_pairs <= TARGET_PAIRS[1],
        pairs=pairs, pairs_sha256=sha_obj(pairs), noise_controls=ctrls,
        selection_stats=stats, seed=SEED,
        code_sha256=sha_file(Path(__file__)), git=gi, freeze_tag_expected=FREEZE_TAG,
        grown_model_loaded=False,
    )
    jdump(FROZEN_PATH, fz)
    log(f'Zapisano FROZEN_P10.json: par={n_pairs} (cel {TARGET_PAIRS}), sha={fz["pairs_sha256"][:16]}. '
        f'Teraz: git commit + tag {FREEZE_TAG} PRZED run --stage 0.')
    return fz


def verify_freeze(rows, allow_code_change=False):
    fz = jload(FROZEN_PATH)
    assert fz['pairs_sha256'] == sha_obj(fz['pairs']), 'pairs_sha256 niezgodny'
    for t, d in fz['rows_sha256'].items():
        for s, h in d.items():
            assert rows_sha(rows[t][s]) == h, f'zmienione wiersze {t}/{s}'
    code_ok = fz['code_sha256'] == sha_file(Path(__file__))
    if not code_ok:
        msg = 'kod run_p10.py zmieniony od zamrożenia'
        assert allow_code_change, msg + ' (użyj --allow-code-change, zostanie zapisane w wyniku)'
        log('UWAGA:', msg)
    tag_ok, tag_same = False, False
    if tag_exists():
        try:
            r = subprocess.run(['git', '-C', str(ROOT), 'show', f'{FREEZE_TAG}:{FROZEN_PATH.relative_to(ROOT).as_posix()}'],
                               capture_output=True, timeout=30)
            tag_ok = r.returncode == 0
            if tag_ok:
                tag_same = json.loads(r.stdout.decode('utf-8'))['pairs_sha256'] == fz['pairs_sha256']
        except Exception:
            pass
    return fz, dict(code_unchanged=code_ok, freeze_tag_present=tag_ok, freeze_tag_matches_pairs=tag_same)


# ================================================================== etap 0
def stage0_specs(fz, which, parent_units=None):
    specs = []
    ctrls = fz['noise_controls']
    for t in fz['tasks_used']:
        ps = [p for p in fz['pairs'] if p['task'] == t]
        if not ps:
            continue
        if which == 'parent':
            for p in ps:
                specs.append((f'parent|{t}|target|{p["pair_id"]}', t, {p['L']: [(p['n'], 1.0)]}))
                specs.append((f'parent|{t}|ctrlm|{p["pair_id"]}', t, {p['L']: [(p['ctrl_matched'], 1.0)]}))
            for l in sorted({p['L'] for p in ps}):
                for r in ctrls[f'{t}|{l}']:
                    specs.append((f'parent|{t}|ctrl|L{l}N{r}', t, {l: [(r, 1.0)]}))
        else:
            assert parent_units is not None, 'równa dawka wymaga jednostek rodzica (aktywacje)'
            for p in ps:
                l1, l2, n, m = p['clone_1_L'], p['clone_2_L'], p['n'], p['ctrl_matched']
                pid = p['pair_id']
                a_par = parent_units[f'parent|{t}|target|{pid}']['act_base'][f'L{p["L"]}N{n}']
                specs.append((f'{which}|{t}|clone_1|{pid}', t, {l1: [(n, 1.0)]}))
                specs.append((f'{which}|{t}|clone_2|{pid}', t, {l2: [(n, 1.0)]}))
                specs.append((f'{which}|{t}|joint|{pid}', t, {l1: [(n, 1.0)], l2: [(n, 1.0)]}))
                specs.append((f'{which}|{t}|ctrlm_c1|{pid}', t, {l1: [(m, 1.0)]}))
                specs.append((f'{which}|{t}|ctrlm_c2|{pid}', t, {l2: [(m, 1.0)]}))
                specs.append((f'{which}|{t}|ctrlm_joint|{pid}', t, {l1: [(m, 1.0)], l2: [(m, 1.0)]}))
                specs.append((f'{which}|{t}|dose_c1|{pid}', t, {l1: [(n, 0.0, a_par)]}))
                specs.append((f'{which}|{t}|dose_c2|{pid}', t, {l2: [(n, 0.0, a_par)]}))
            for l in sorted({p['L'] for p in ps}):
                for r in ctrls[f'{t}|{l}']:
                    specs.append((f'{which}|{t}|ctrl_c1|L{l}N{r}', t, {l: [(r, 1.0)]}))
                    specs.append((f'{which}|{t}|ctrl_c2|L{l}N{r}', t, {l + OFFSET: [(r, 1.0)]}))
                    specs.append((f'{which}|{t}|ctrl_joint|L{l}N{r}', t, {l: [(r, 1.0)], l + OFFSET: [(r, 1.0)]}))
    return specs


def n_grown_variants(fz):
    return 8 * len(fz['pairs']) + 3 * sum(len(v) for v in fz['noise_controls'].values())


def classify_all(fz, units, rows_test, which, tau_s, tau_j):
    classify_pair = mb().classify_pair
    out = []
    for p in fz['pairs']:
        t, pid, tc = p['task'], p['pair_id'], p['target_cls']
        rt = rows_test[t]
        bc = {c: by_class_mean(units[f'{which}|{t}|{c}|{pid}']['d'], rt) for c in ('clone_1', 'clone_2', 'joint')}
        others = [c for c in bc['clone_1'] if c != tc]
        oc = others[0] if others else None
        cl = classify_pair(bc['clone_1'][tc], bc['clone_2'][tc], bc['joint'][tc], tau_s, tau_j,
                           bc['clone_1'][oc] if oc else None, bc['clone_2'][oc] if oc else None)
        out.append((p, bc, oc, cl))
    return out


def analyze_grown(fz, units, rows_test, which='grown'):
    """Klasyfikacja par (midblock.classify_pair) + tau dokładnie jak midblock + analizy doradcze."""
    single_abs, joint_abs = [], []
    for p in fz['pairs']:
        t, pid, tc, rt = p['task'], p['pair_id'], p['target_cls'], rows_test[p['task']]
        dc = lambda key: abs(by_class_mean(units[key]['d'], rt)[tc])
        r = p['ctrl_random']
        single_abs += [dc(f'{which}|{t}|ctrlm_c1|{pid}'), dc(f'{which}|{t}|ctrl_c1|L{p["L"]}N{r}'),
                       dc(f'{which}|{t}|ctrlm_c2|{pid}'), dc(f'{which}|{t}|ctrl_c2|L{p["L"]}N{r}')]
        joint_abs.append(dc(f'{which}|{t}|ctrlm_joint|{pid}'))
    tau_s, tau_j = taus_from_controls(single_abs, joint_abs)
    # doradczo: rozkład szumu (10 losowych par klonów na (zadanie, L)): czy późniejsza pozycja ogólnie silniejsza
    noise_rows = []
    rand_single, rand_joint = [], []
    for key_tl, rs in fz['noise_controls'].items():
        t, l = key_tl.split('|')
        l = int(l)
        tcs = sorted({p['target_cls'] for p in fz['pairs'] if p['task'] == t and p['L'] == l})
        for r in rs:
            for tc in tcs:
                a1 = abs(by_class_mean(units[f'{which}|{t}|ctrl_c1|L{l}N{r}']['d'], rows_test[t])[tc])
                a2 = abs(by_class_mean(units[f'{which}|{t}|ctrl_c2|L{l}N{r}']['d'], rows_test[t])[tc])
                aj = abs(by_class_mean(units[f'{which}|{t}|ctrl_joint|L{l}N{r}']['d'], rows_test[t])[tc])
                noise_rows.append((a1, a2))
                rand_single += [a1, a2]
                rand_joint.append(aj)
    n1 = np.array(noise_rows) if noise_rows else np.zeros((0, 2))
    noise = dict(n=len(noise_rows), median_abs_c1=float(np.median(n1[:, 0])) if len(n1) else None,
                 median_abs_c2=float(np.median(n1[:, 1])) if len(n1) else None,
                 frac_c2_gt_c1=float(np.mean(n1[:, 1] > n1[:, 0])) if len(n1) else None)
    res = []
    for p, bc, oc, cl in classify_all(fz, units, rows_test, which, tau_s, tau_j):
        t, pid, tc, rt = p['task'], p['pair_id'], p['target_cls'], rows_test[p['task']]
        msk = np.array([r['cls'] == tc for r in rt])
        u1 = units[f'{which}|{t}|clone_1|{pid}']
        u2 = units[f'{which}|{t}|clone_2|{pid}']
        a1 = float(np.mean(np.array(u1['act_base'][f'L{p["clone_1_L"]}N{p["n"]}'])[msk]))
        a2 = float(np.mean(np.array(u2['act_base'][f'L{p["clone_2_L"]}N{p["n"]}'])[msk]))
        d1, d2, dj = bc['clone_1'][tc], bc['clone_2'][tc], bc['joint'][tc]
        dd1 = by_class_mean(units[f'{which}|{t}|dose_c1|{pid}']['d'], rt)[tc]
        dd2 = by_class_mean(units[f'{which}|{t}|dose_c2|{pid}']['d'], rt)[tc]
        uj = units[f'{which}|{t}|joint|{pid}']
        a2_in_joint = uj['act_pre'].get(f'L{p["clone_2_L"]}N{p["n"]}')
        ad1, ad2 = abs(d1), abs(d2)
        res.append(dict(
            pair_id=pid, task=t, L=p['L'], n=p['n'], target_cls=tc, other_cls=oc,
            d_clone_1=d1, d_clone_2=d2, d_joint=dj,
            d_other_cls=None if oc is None else {c: bc[c][oc] for c in bc},
            clone_2_share=ad2 / (ad1 + ad2) if ad1 + ad2 > 1e-12 else None,
            act_clone_1_mean=a1, act_clone_2_mean=a2, act_ratio_c2_c1=a2 / a1 if abs(a1) > 1e-9 else None,
            act_clone_2_in_joint_mean=None if a2_in_joint is None else float(np.mean(np.array(a2_in_joint)[msk])),
            gain_clone_1=d1 / a1 if abs(a1) > 1e-9 else None, gain_clone_2=d2 / a2 if abs(a2) > 1e-9 else None,
            advisory_equal_dose=dict(d_dose_c1=dd1, d_dose_c2=dd2, diff_c2_minus_c1=dd2 - dd1,
                                     note='DORADCZO, poza bramką: ta sama delta (a_rodzic*w_down) w obu klonach; różnica = różnica drogi w dół'),
            **cl))
    # doradczo: wrażliwość bramki na tau
    sens = {}
    for tv in SENS_TAUS:
        prs = [dict(cl) for _, _, _, cl in classify_all(fz, units, rows_test, which, tv, tv)]
        sens[str(tv)] = hard_gate(prs)['verdict']
    thr = dict(tau_single=tau_s, tau_joint=tau_j,
               controls=dict(single=dict(n=len(single_abs), median=float(np.median(single_abs)), p95=float(np.percentile(single_abs, 95))),
                             joint=dict(n=len(joint_abs), median=float(np.median(joint_abs)), p95=float(np.percentile(joint_abs, 95)))),
               advisory_tau_random_only=list(taus_from_controls(rand_single, rand_joint)) if rand_single else None,
               advisory_gate_sensitivity=sens,
               note='tau = max(0.02, p95|d_ctrl|): single = ctrlm_c1, ctrl_c1(r), ctrlm_c2, ctrl_c2(r) na parę; joint = ctrlm_joint (jak midblock)')
    return res, thr, noise


def hard_gate(pair_results, min_active=GATE_MIN_ACTIVE, min_one_sided=GATE_MIN_ONE_SIDED):
    act = [p for p in pair_results if p['active_in_child']]
    one = [p for p in act if p['scenario'] == 'Wyciszenie jednego klonu']
    c2 = [p for p in one if p['silenced_which'] == 'clone_1_silenced']
    c1 = [p for p in one if p['silenced_which'] == 'clone_2_silenced']
    f_one = len(one) / len(act) if act else None
    f_c2 = len(c2) / len(one) if one else None
    f_c1 = len(c1) / len(one) if one else None
    scope = 'w tym modelu (Qwen2.5-0.5B 24->36)'
    if len(act) < min_active:
        verdict, label = 'NIEROZSTRZYGNIĘTE', f'NIEROZSTRZYGNIĘTE (za mało aktywnych par: {len(act)} < {min_active})'
    elif f_one >= GATE_ONE_SIDED_HI:
        if len(one) < min_one_sided:
            verdict, label = 'NIEROZSTRZYGNIĘTE', f'NIEROZSTRZYGNIĘTE (za mało jednostronnych: {len(one)} < {min_one_sided})'
        elif f_c2 >= GATE_CLONE2_HI:
            verdict, label = 'ASYMETRIA_OBECNA_PRZY_INICJALIZACJI', f'WSPARTE (małe n={len(act)}) — asymetria clone_2 obecna w kroku 0 {scope}'
        elif f_c1 >= GATE_CLONE2_HI:
            verdict, label = 'ASYMETRIA_ODWROTNA_CLONE1', f'WSPARTE (małe n={len(act)}) — w kroku 0 dominuje clone_1 {scope}; kierunek Yi/SOLAR musiałby powstać w treningu'
        else:
            verdict, label = 'NIEROZSTRZYGNIĘTE', 'NIEROZSTRZYGNIĘTE (jednostronne, kierunek mieszany)'
    elif f_one <= GATE_ONE_SIDED_LO:
        verdict, label = 'ASYMETRIA_NIEOBECNA_W_KROKU_0', f'OBALONE (małe n={len(act)}) dla asymetrii w kroku 0 {scope} — etap 1 ma sens'
    else:
        verdict, label = 'NIEROZSTRZYGNIĘTE', 'NIEROZSTRZYGNIĘTE — opisać rozkład'
    sc = {}
    for p in act:
        sc[p['scenario']] = sc.get(p['scenario'], 0) + 1
    return dict(n_pairs=len(pair_results), n_active=len(act), n_one_sided=len(one), n_one_sided_clone2=len(c2),
                n_one_sided_clone1=len(c1), frac_one_sided=f_one, frac_clone2_among_one_sided=f_c2,
                frac_clone1_among_one_sided=f_c1, scenario_counts_active=sc, n_or_gate=sc.get('Redundancja kompensacyjna', 0),
                thresholds=dict(min_active=min_active, min_one_sided=min_one_sided, one_sided_hi=GATE_ONE_SIDED_HI,
                                direction_hi=GATE_CLONE2_HI, one_sided_lo=GATE_ONE_SIDED_LO),
                verdict=verdict, etykieta=label)


def act_tol(a_parent):
    return ACT_EQ_TOL * max(1.0, float(np.abs(np.asarray(a_parent)).max()))


def act_check(fz, units, which='grown'):
    """H2: w kroku 0 aktywacja w clone_1 (warstwy 0..17 bez zmian) musi być równa aktywacji rodzica (tolerancja względna)."""
    diffs, ok = {}, True
    for p in fz['pairs']:
        t, pid, L = p['task'], p['pair_id'], p['L']
        for role_p, role_g, n in (('target', 'clone_1', p['n']), ('ctrlm', 'ctrlm_c1', p['ctrl_matched'])):
            ap = np.array(units[f'parent|{t}|{role_p}|{pid}']['act_base'][f'L{L}N{n}'])
            ag = np.array(units[f'{which}|{t}|{role_g}|{pid}']['act_base'][f'L{L}N{n}'])
            diffs[f'{pid}|{role_g}'] = float(np.abs(ap - ag).max())
            ok = ok and diffs[f'{pid}|{role_g}'] <= act_tol(ap)
        for r in fz['noise_controls'][f'{t}|{L}']:
            ap = np.array(units[f'parent|{t}|ctrl|L{L}N{r}']['act_base'][f'L{L}N{r}'])
            ag = np.array(units[f'{which}|{t}|ctrl_c1|L{L}N{r}']['act_base'][f'L{L}N{r}'])
            diffs[f'{t}|L{L}N{r}|ctrl_c1'] = float(np.abs(ap - ag).max())
            ok = ok and diffs[f'{t}|L{L}N{r}|ctrl_c1'] <= act_tol(ap)
    mx = max(diffs.values()) if diffs else 0.0
    return dict(max_abs_diff=mx, tol_rel=ACT_EQ_TOL, n=len(diffs), PASS=bool(ok))


def validity(fz, units, rows_test, which='grown'):
    """M2 (doradczo): dokładność zadań (m>0, pos = poprawna odpowiedź) i znak średniego marginesu w klasie, rodzic vs dziecko."""
    out = {}
    for t in fz['tasks_used']:
        bp = np.array(units[f'base|parent|{t}']['base']) if f'base|parent|{t}' in units else None
        bg = np.array(units[f'base|{which}|{t}']['base'])
        rt = rows_test[t]
        mp = by_class_mean(bp, rt) if bp is not None else None
        mg = by_class_mean(bg, rt)
        acc_g = float(np.mean(bg > 0))
        out[t] = dict(acc_parent=None if bp is None else float(np.mean(bp > 0)), acc_grown=acc_g,
                      class_mean_margin_parent=mp, class_mean_margin_grown=mg,
                      sign_agree=None if mp is None else {c: bool(np.sign(mp[c]) == np.sign(mg[c])) for c in mg},
                      collapsed=bool(acc_g <= CHANCE_ACC_MAX))
    return out


def lm_loss_batches(model, seqs, prefix, udir, bs=4, chunk=64):
    """Średnia NLL na token (SEQ-1 predykcji na sekwencję). Jednostka = batch, zapis po każdym."""
    W = model.get_output_embeddings().weight
    nb = math.ceil(len(seqs) / bs)
    pg = Progress(nb, f'LM {prefix}')
    for b in range(nb):
        key = f'lm|{prefix}|b{b}'
        if has_unit(udir, key):
            pg.tick(0, key, skipped=True)
            continue
        guard()
        t = time.time()
        x = torch.tensor(seqs[b * bs:(b + 1) * bs])
        with torch.inference_mode():
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            tot, cnt = 0.0, 0
            for s in range(0, x.shape[1] - 1, chunk):
                e = min(s + chunk, x.shape[1] - 1)
                lo = (h[:, s:e] @ W.T).float()
                tot += float(F.cross_entropy(lo.reshape(-1, lo.shape[-1]), x[:, s + 1:e + 1].reshape(-1), reduction='sum'))
                cnt += lo.shape[0] * lo.shape[1]
        save_unit(udir, key, dict(nll_sum=tot, n_tok=cnt))
        pg.tick(time.time() - t, key)
    return lm_summary(load_units(udir, f'lm|{prefix}|'), prefix, len(seqs))


def lm_summary(units, prefix, n_seq):
    ks = [k for k in units if k.startswith(f'lm|{prefix}|')]
    s = sum(units[k]['nll_sum'] for k in ks)
    n = sum(units[k]['n_tok'] for k in ks)
    return dict(mean_nll=s / n, ppl=math.exp(s / n), n_tokens=n, n_seq=n_seq)


def real_parity_check(model, rows, edits, tol_rel=1e-4):
    """M4: na prawdziwym modelu — Engine (KV-cache) vs pełny forward HF dla bazy i jednej ablacji, oraz dowód,
    że wykonała się OSTATNIA warstwa (hook na model.layers[-1])."""
    n_layers = len(model.model.layers)
    fired = [0]
    hk = model.model.layers[-1].register_forward_hook(lambda *a: fired.__setitem__(0, fired[0] + 1))
    try:
        eng = Engine(model, rows)
        fb = full_forward_margins(model, rows, {})
        fe = full_forward_margins(model, rows, edits)
        de, _ = eng.d(edits)
    finally:
        hk.remove()
    scale = max(1.0, float(np.abs(fb).max()))
    out = dict(n_layers=n_layers, config_num_hidden_layers=int(model.config.num_hidden_layers), last_layer_hook_calls=fired[0],
               base_max_abs_diff=float(np.abs(eng.base - fb).max()), d_max_abs_diff=float(np.abs(de - (fe - fb)).max()),
               d_mean_abs=float(np.abs(fe - fb).mean()), margin_scale=scale, tol=tol_rel * scale, edits=edits_json(edits), n_rows=len(rows))
    out['PASS'] = bool(out['base_max_abs_diff'] <= out['tol'] and out['d_max_abs_diff'] <= out['tol'] and fired[0] > 0
                       and out['config_num_hidden_layers'] == n_layers)
    assert out['PASS'], f'sprawdzenie parytetu na prawdziwym modelu nie przeszło: {out}'
    return out


def early_act_checker(fz, parent_units):
    """L8: sprawdzenie clone_1 = rodzic od razu po każdej jednostce clone_1/ctrlm_c1/ctrl_c1 (pierwsza jednostka zatrzymuje błędny bieg)."""
    by_pid = {p['pair_id']: p for p in fz['pairs']}

    def chk(key, val):
        parts = key.split('|')
        if len(parts) < 4 or parts[2] not in ('clone_1', 'ctrlm_c1', 'ctrl_c1'):
            return
        t, role, ident = parts[1], parts[2], parts[3]
        if role == 'ctrl_c1':
            pkey, nk = f'parent|{t}|ctrl|{ident}', ident
        else:
            p = by_pid[ident]
            pkey = f'parent|{t}|{"target" if role == "clone_1" else "ctrlm"}|{ident}'
            nk = f'L{p["L"]}N{p["n"] if role == "clone_1" else p["ctrl_matched"]}'
        ap = np.array(parent_units[pkey]['act_base'][nk])
        ag = np.array(val['act_base'][nk])
        diff = float(np.abs(ap - ag).max())
        assert diff <= act_tol(ap), f'aktywacja clone_1 != rodzic w kroku 0 ({key}): {diff}'
    return chk


def parity_rows(rows_t):
    out = []
    for c in sorted({r['cls'] for r in rows_t}):
        out += [r for r in rows_t if r['cls'] == c][:2]
    return out


def stage0(allow_code_change=False):
    lowprio()
    t_start = time.time()
    if free_gb() < MIN_FREE_START_GB:
        msg = f'wolny RAM {free_gb():.2f} GiB < {MIN_FREE_START_GB} GiB przed załadowaniem modelu — nie startuję (kod 5)'
        log(msg)
        raise RamAbort(msg)
    tok = load_tokenizer()
    rows, dropped, counts = build_task_rows(tok)
    fz, fchk = verify_freeze(rows, allow_code_change)
    assert sha_file(MODEL_DIR / 'model.safetensors') == fz['parent_weights_sha256'], 'zmienione wagi rodzica'
    rows_test = {t: rows[t]['TEST'] for t in fz['tasks_used']}
    seqs, eval_ids = eval_sequences(tok)
    log(f'etap 0: par={len(fz["pairs"])}, zamrożenie {fchk}, eval LM {len(seqs)}x{SEQ} tok')
    timing = {}
    checks = {}
    model = load_parent()
    p0 = fz['pairs'][0]
    pr_rows = parity_rows(rows_test[p0['task']])
    checks['parent'] = real_parity_check(model, pr_rows, {p0['L']: [(p0['n'], 1.0)]})
    jdump(CHECKS_S0, checks)
    log('parytet rodzic PASS:', {k: checks['parent'][k] for k in ('base_max_abs_diff', 'd_max_abs_diff', 'last_layer_hook_calls')})
    t = time.time()
    eng = {}

    def eng_fn(task):
        eng.clear()
        eng[task] = Engine(model, rows_test[task])
        return eng[task]
    run_units(stage0_specs(fz, 'parent'), UNITS_S0, eng_fn, 'S0 rodzic')
    for task in fz['tasks_used']:
        if not has_unit(UNITS_S0, f'base|parent|{task}'):
            ensure_base_unit(UNITS_S0, 'parent', task, eng_fn(task))
    eng.clear()
    lm_parent = lm_loss_batches(model, seqs, 'parent', UNITS_S0)
    timing['parent_s'] = time.time() - t
    # --- dziecko DUS w pamięci (w miejscu: rodzic przestaje istnieć jako osobny obiekt)
    t = time.time()
    src, dus_check = grow_dus(model)
    timing['grow_s'] = time.time() - t
    log(f'DUS zbudowany: {len(model.model.layers)} warstw, równość bitowa PASS ({timing["grow_s"]:.1f}s), rss={proc_stats()["rss_gib"]:.2f} GiB')
    checks['grown'] = real_parity_check(model, pr_rows, {p0['clone_1_L']: [(p0['n'], 1.0)], p0['clone_2_L']: [(p0['n'], 1.0)]})
    jdump(CHECKS_S0, checks)
    log('parytet dziecko PASS:', {k: checks['grown'][k] for k in ('base_max_abs_diff', 'd_max_abs_diff', 'last_layer_hook_calls', 'n_layers')})
    parent_units = load_units(UNITS_S0, 'parent|')
    t = time.time()
    specs_g = stage0_specs(fz, 'grown', parent_units)
    run_units(specs_g, UNITS_S0, eng_fn, 'S0 dziecko', on_unit=early_act_checker(fz, parent_units))
    for task in fz['tasks_used']:
        if not has_unit(UNITS_S0, f'base|grown|{task}'):
            ensure_base_unit(UNITS_S0, 'grown', task, eng_fn(task))
    eng.clear()
    timing['grown_measure_s'] = time.time() - t
    timing['grown_n_variants'] = len(specs_g)
    lm_grown = lm_loss_batches(model, seqs, 'grown', UNITS_S0)
    units = load_units(UNITS_S0)
    ac = act_check(fz, units, 'grown')
    checks['act_clone1_eq_parent'] = ac
    jdump(CHECKS_S0, checks)
    assert ac['PASS'], f'aktywacja clone_1 != rodzic w kroku 0: {ac}'
    return analyze_stage0(fz, units, rows_test, lm_parent, lm_grown, dus_check, fchk, eval_ids, timing, time.time() - t_start, checks)


def parent_summary(fz, units, rows_test):
    res = {}
    for p in fz['pairs']:
        t, rt, tc = p['task'], rows_test[p['task']], p['target_cls']
        d = by_class_mean(units[f'parent|{t}|target|{p["pair_id"]}']['d'], rt)[tc]
        dm = by_class_mean(units[f'parent|{t}|ctrlm|{p["pair_id"]}']['d'], rt)[tc]
        cabs = [abs(by_class_mean(units[f'parent|{t}|ctrl|L{p["L"]}N{r}']['d'], rt)[tc]) for r in fz['noise_controls'][f'{t}|{p["L"]}']]
        msk = np.array([r['cls'] == tc for r in rt])
        a_par = float(np.mean(np.array(units[f'parent|{t}|target|{p["pair_id"]}']['act_base'][f'L{p["L"]}N{p["n"]}'])[msk]))
        res[p['pair_id']] = dict(d_parent_test=d, d_parent_ctrl_matched=dm, act_parent_mean=a_par,
                                 gain_parent=d / a_par if abs(a_par) > 1e-9 else None,
                                 ctrl_random_p95_abs=float(np.percentile(cabs, 95)),
                                 active_parent=bool(abs(d) > max(0.02, float(np.percentile(cabs, 95)))))
    return res


def analyze_stage0(fz, units, rows_test, lm_parent, lm_grown, dus_check, fchk, eval_ids, timing, elapsed, checks=None, write=True):
    pr, thr, noise = analyze_grown(fz, units, rows_test, 'grown')
    ps = parent_summary(fz, units, rows_test)
    for p in pr:
        p.update(ps[p['pair_id']])
        p['retention_joint_vs_parent'] = p['d_joint'] / p['d_parent_test'] if abs(p['d_parent_test']) >= 0.02 else None
    gate = hard_gate(pr)
    val = validity(fz, units, rows_test, 'grown')
    collapsed = [t for t, v in val.items() if v['collapsed']]
    gate_valid = hard_gate([p for p in pr if p['task'] not in collapsed]) if collapsed else None
    ac = act_check(fz, units, 'grown')
    label = 'TEST' if fchk.get('freeze_tag_present') and fchk.get('freeze_tag_matches_pairs') and fchk.get('code_unchanged') else 'EKSPLORACYJNE'
    out = dict(
        experiment='P10 etap 0 — asymetria clone_1/clone_2 w kroku 0 po DUS (Qwen2.5-0.5B 24->36)',
        label=label, label_reason=None if label == 'TEST' else 'brak tagu zamrożenia zgodnego z FROZEN_P10.json lub kod zmieniony od zamrożenia',
        freeze_checks=fchk, frozen_pairs_sha256=fz['pairs_sha256'], dus_check=dus_check, checks=checks,
        act_clone1_eq_parent=ac, thresholds=thr, gate=gate,
        advisory=dict(validity=val, collapsed_tasks=collapsed, gate_without_collapsed_tasks=gate_valid,
                      noise_c2_vs_c1=noise, note='Doradcze: nie zmieniają werdyktu twardej bramki.'),
        pairs=pr,
        lm_loss=dict(parent=lm_parent, grown_step0=lm_grown, delta_nll=lm_grown['mean_nll'] - lm_parent['mean_nll'],
                     eval_source=EVAL_SOURCE, eval_doc_ids_sha256=sha_obj(eval_ids), n_eval_docs=len(eval_ids)),
        timing=timing, elapsed_s=elapsed, git=git_info([Path(__file__), *BOUND_CODE]) if write else None,
        notes=['--smoke (2026-12-02 06:19) uruchomił dziecko na TEST num_close, neuron L6N0+L18N0, zapis tylko czasów i średniego marginesu bazowego; bez wpływu na wybór.'],
        caveat='Inna rodzina i skala niż Yi/SOLAR; model mechanizmu, nie replikacja. EKSPLORACYJNY pilotaż poza tym jednym pytaniem.',
        completed_at=time.strftime('%F %T'))
    if write:
        jdump(RESULT_S0, out)
        log('Zapisano WYNIK_P10_stage0.json | werdykt:', gate['verdict'], '|', gate['etykieta'],
            f'| aktywne={gate["n_active"]} jednostronne={gate["n_one_sided"]} clone2={gate["n_one_sided_clone2"]}',
            f'| dNLL={out["lm_loss"]["delta_nll"]:.3f} | tau=({thr["tau_single"]:.3f},{thr["tau_joint"]:.3f})')
    return out


def analyze_only():
    tok = load_tokenizer()
    rows, _, _ = build_task_rows(tok)
    fz = jload(FROZEN_PATH)
    units = load_units(UNITS_S0)
    rows_test = {t: rows[t]['TEST'] for t in fz['tasks_used']}
    prev = jload(RESULT_S0) if RESULT_S0.exists() else {}
    _, fchk = verify_freeze(rows, allow_code_change=True)
    _, ids = eval_sequences(tok)
    return analyze_stage0(fz, units, rows_test, lm_summary(units, 'parent', N_EVAL_SEQ), lm_summary(units, 'grown', N_EVAL_SEQ),
                          prev.get('dus_check'), fchk, ids, prev.get('timing', {}), prev.get('elapsed_s'),
                          jload(CHECKS_S0) if CHECKS_S0.exists() else None)


# ================================================================== etap 1
def chunked_lm_loss(model, x, chunk=64):
    from torch.utils.checkpoint import checkpoint
    W = model.get_output_embeddings().weight
    h = model.model(input_ids=x, use_cache=False).last_hidden_state
    T = x.shape[1]

    def f(hs, ys):
        lo = (hs @ W.T).float()
        return F.cross_entropy(lo.reshape(-1, lo.shape[-1]), ys.reshape(-1), reduction='sum')
    tot = 0.0
    for s in range(0, T - 1, chunk):
        e = min(s + chunk, T - 1)
        tot = tot + checkpoint(f, h[:, s:e], x[:, s + 1:e + 1], use_reentrant=False)
    return tot / (x.shape[0] * (T - 1))


def setup_training(model, grad_ckpt=True):
    from transformers.optimization import Adafactor
    emb = model.model.embed_tokens.weight
    assert model.get_output_embeddings().weight is emb or model.get_output_embeddings().weight.data_ptr() == emb.data_ptr(), 'embeddingi nie są wiązane'
    for n_, p in model.named_parameters():
        p.requires_grad_(not n_.startswith('model.embed_tokens') and not n_.startswith('lm_head'))
    emb.requires_grad_(False)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = Adafactor(params, lr=LR, scale_parameter=False, relative_step=False, warmup_init=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    return opt, sched


def train_step(model, opt, sched, batch_fn, step, micro_bs=MICRO_BS, accum=ACCUM):
    model.train()
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for k in range(accum):
        x = batch_fn(step, k, micro_bs)
        loss = chunked_lm_loss(model, x) / accum
        loss.backward()
        tot += float(loss.detach())
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    model.eval()
    return tot


def save_resume(model, opt, sched, step, rs_path, rs_meta):
    """H3: jeden nadpisywany plik stanu (parametry trenowalne + Adafactor + harmonogram), atomowo."""
    if shutil.disk_usage(Path(rs_path).parent).free / 2 ** 30 <= 8:
        log('UWAGA: < 8 GiB dysku — stan wznowienia nie zapisany')
        return False
    tmp = Path(str(rs_path) + '.tmp')
    torch.save(dict(step=step, trainable={k: v for k, v in model.state_dict().items() if not k.startswith(('model.embed_tokens', 'lm_head'))},
                    opt=opt.state_dict(), sched=sched.state_dict()), tmp)
    os.replace(tmp, rs_path)
    jdump(rs_meta, dict(step=step, time=time.strftime('%F %T')))
    return True


def load_resume(model, opt, sched, rs_path):
    st = torch.load(rs_path, weights_only=False)
    res = model.load_state_dict(st['trainable'], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    assert all(k.startswith(('model.embed_tokens', 'lm_head')) for k in res.missing_keys), res.missing_keys
    opt.load_state_dict(st['opt'])
    sched.load_state_dict(st['sched'])
    return st['step']


def train_pool(tok, sources):
    cache = S1_DIR / f'train_tokens_{sources}.npy'
    ids_cache = S1_DIR / f'train_ids_{sources}.json'
    if cache.exists() and ids_cache.exists():
        return np.load(cache), jload(ids_cache)
    docs = [r for r in corpus_docs() if r['source'] != EVAL_SOURCE]
    if sources == 'wikitext':
        docs = [r for r in docs if r['source'].startswith('wikitext')]
    seqs, used = pack_sequences(tok, docs)
    S1_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, seqs)
    jdump(ids_cache, used)
    return seqs, used


def make_batch_fn(pool):
    n = len(pool)

    def fn(step, k, bs):
        rows = []
        for j in range(bs):
            g = (step * ACCUM + k) * bs + j          # globalny indeks sekwencji
            ep, pos = divmod(g, n)
            perm = np.random.default_rng([SEED, ep]).permutation(n)
            rows.append(pool[perm[pos]])
        return torch.tensor(np.stack(rows))
    return fn


STAGE1_ALLOWED = ('ASYMETRIA_NIEOBECNA_W_KROKU_0', 'ASYMETRIA_ODWROTNA_CLONE1')


def stage1(pilot_steps=None, steps_max=400, train_sources='all_but_eval', force=False, keep_resume_state=True):
    lowprio()
    free_start = free_gb()
    tok = load_tokenizer()
    rows, _, _ = build_task_rows(tok)
    fz, fchk = verify_freeze(rows, allow_code_change=True)
    rows_test = {t: rows[t]['TEST'] for t in fz['tasks_used']}
    pool, train_ids = train_pool(tok, train_sources)
    seqs_eval, eval_ids = eval_sequences(tok)
    assert not (set(train_ids) & set(eval_ids)), 'trening i ewaluacja nie są rozłączne'
    ckpts = [c for c in (CKPTS_800 if steps_max >= 800 else CKPTS) if c <= steps_max]
    epochs = steps_max * ACCUM * MICRO_BS / len(pool)
    if pilot_steps is None:
        assert ETA_S1.exists(), 'brak eta_stage1.json — najpierw run --stage 1 --pilot-steps 5'
        eta = jload(ETA_S1)
        assert eta['verdict'] == 'OK' or force, f'bramka zasobów: {eta["verdict"]} — STOP, pytanie do C (RunPod)'
        assert eta['peak_gib'] <= free_gb() - RAM_MARGIN_GB or force, f'szczyt {eta["peak_gib"]:.2f} GiB > wolny {free_gb():.2f} - {RAM_MARGIN_GB}'
        assert RESULT_S0.exists(), 'brak wyniku etapu 0'
        v0 = jload(RESULT_S0)['gate']['verdict']
        assert v0 in STAGE1_ALLOWED or force, f'etap 1 warunkowy: werdykt etapu 0 = {v0} (użyj --force-stage1 po decyzji C)'
    model = load_parent()
    grow_dus(model)
    opt, sched = setup_training(model)
    batch_fn = make_batch_fn(pool)
    W_emb0 = model.model.embed_tokens.weight[:4].clone()

    if pilot_steps is not None:
        times = []
        for s in range(pilot_steps):
            guard()
            t = time.time()
            loss = train_step(model, opt, sched, batch_fn, s)
            times.append(time.time() - t)
            log(f'[pilot S1] {s + 1}/{pilot_steps} ({100 * (s + 1) / pilot_steps:.0f}%) {times[-1]:.1f}s/krok loss={loss:.4f} | {proc_stats()}')
        assert torch.equal(W_emb0, model.model.embed_tokens.weight[:4]), 'embeddingi zmienione mimo zamrożenia'
        sps = float(np.median(times[1:] if len(times) > 1 else times))
        t0_task = fz['tasks_used'][0]
        t = time.time()
        eng = Engine(model, rows_test[t0_task])
        t_prep = time.time() - t
        p0 = [p for p in fz['pairs'] if p['task'] == t0_task][0]
        t = time.time()
        for ed in ({p0['clone_1_L']: [(p0['n'], 1.0)]}, {p0['clone_2_L']: [(p0['n'], 1.0)]}, {p0['clone_1_L']: [(p0['n'], 1.0)], p0['clone_2_L']: [(p0['n'], 1.0)]}):
            eng.d(ed)
        s_var = (time.time() - t) / 3
        n_var = n_grown_variants(fz)
        lm_s = N_EVAL_SEQ / (MICRO_BS * ACCUM) * sps * 0.25    # forward-only ~ 1/4 kroku z checkpointingiem
        meas_s = n_var * s_var + len(fz['tasks_used']) * t_prep + lm_s
        st = proc_stats()
        n_meas = len([c for c in ckpts if c > 0])
        n_saves = steps_max / min(RESUME_EVERY_STEPS, max(1, RESUME_EVERY_S / sps))
        eta_s = sps * steps_max + n_meas * meas_s + n_saves * 20.0
        peak = st['peak_gib']
        reasons = []
        if peak > free_start - RAM_MARGIN_GB:
            reasons.append(f'szczyt RAM {peak:.2f} GiB > wolny {free_start:.2f} - {RAM_MARGIN_GB}')
        if eta_s / 3600 > ETA_LIMIT_H:
            reasons.append(f'ETA {eta_s / 3600:.2f} h > {ETA_LIMIT_H} h')
        out = dict(verdict='OK' if not reasons else 'STOP', reasons=reasons, s_per_step=sps, step_times=times,
                   peak_gib=peak, free_ram_start_gib=free_start, measure_s_per_ckpt=meas_s, s_per_variant=s_var,
                   n_variants_per_ckpt=n_var, steps_max=steps_max, ckpts=ckpts, eta_h=eta_s / 3600,
                   train_pool_seqs=len(pool), train_epochs=epochs, train_sources=train_sources, threads=_THREADS,
                   time=time.strftime('%F %T'))
        jdump(ETA_S1, out)
        log('eta_stage1.json:', out['verdict'], reasons, f's/krok={sps:.1f} ETA={eta_s / 3600:.2f} h peak={peak:.2f} GiB')
        return out

    # --- pełny bieg; stan wznowienia (jeden nadpisywany plik) co RESUME_EVERY_STEPS kroków albo co RESUME_EVERY_S s
    S1_DIR.mkdir(parents=True, exist_ok=True)
    rs_path = S1_DIR / 'resume_state.pt'
    rs_meta = S1_DIR / 'resume_state.json'
    loss_log = S1_DIR / 'train_loss.jsonl'
    step = 0
    if rs_path.exists() and rs_meta.exists():
        step = load_resume(model, opt, sched, rs_path)
        assert step == jload(rs_meta)['step']
        if loss_log.exists():
            keep = [ln for ln in loss_log.read_text(encoding='utf-8').splitlines() if ln.strip() and json.loads(ln)['step'] <= step]
            loss_log.write_text(''.join(ln + '\n' for ln in keep), encoding='utf-8')
        log(f'wznowienie z kroku {step}')
    parent_units = load_units(UNITS_S0, 'parent|')
    pg = Progress(steps_max, 'S1 trening')
    pg.done = step
    last_save = time.time()
    while True:
        if step in ckpts:
            res_path = S1_DIR / f'WYNIK_ckpt_{step:04d}.json'
            if not res_path.exists():
                if keep_resume_state and step > 0 and not (rs_meta.exists() and jload(rs_meta)['step'] == step):
                    save_resume(model, opt, sched, step, rs_path, rs_meta)
                    last_save = time.time()
                measure_checkpoint(model, fz, rows_test, seqs_eval, step, res_path, parent_units)
        if step >= steps_max:
            break
        guard()
        t = time.time()
        loss = train_step(model, opt, sched, batch_fn, step)
        step += 1
        pg.tick(time.time() - t, f'krok {step} loss={loss:.4f}')
        with open(loss_log, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(dict(step=step, loss=loss, t=time.strftime('%F %T'))) + '\n')
        if keep_resume_state and (step % RESUME_EVERY_STEPS == 0 or time.time() - last_save >= RESUME_EVERY_S):
            ts = time.time()
            if save_resume(model, opt, sched, step, rs_path, rs_meta):
                log(f'stan wznowienia zapisany (krok {step}, {time.time() - ts:.1f}s)')
            last_save = time.time()
    assert torch.equal(W_emb0, model.model.embed_tokens.weight[:4])
    log('etap 1 zakończony; stan wznowienia można usunąć:', rs_path)


def measure_checkpoint(model, fz, rows_test, seqs_eval, step, res_path, parent_units):
    """Ten sam pomiar TEST co etap 0 (dziecko) + strata LM. Krok 0 = model identyczny z etapem 0 -> jednostki z etapu 0."""
    which = f'ck{step:04d}'
    udir = S1_DIR / f'units_ckpt_{step:04d}'
    if step == 0 and UNITS_S0.exists() and not udir.exists():
        for k, v in load_units(UNITS_S0).items():
            if k.startswith('grown|'):
                save_unit(udir, which + k[len('grown'):], v)
            elif k.startswith('base|grown|'):
                save_unit(udir, f'base|{which}|' + k[len('base|grown|'):], v)
            elif k.startswith('lm|grown|'):
                save_unit(udir, f'lm|{which}|' + k[len('lm|grown|'):], v)
            elif k.startswith(('parent|', 'base|parent|')):
                save_unit(udir, k, v)
    for k, v in parent_units.items():
        if not has_unit(udir, k):
            save_unit(udir, k, v)
    eng = {}

    def eng_fn(task):
        eng.clear()
        eng[task] = Engine(model, rows_test[task])
        return eng[task]
    model.eval()
    run_units(stage0_specs(fz, which, parent_units), udir, eng_fn, f'S1 pomiar krok {step}')
    for task in fz['tasks_used']:
        if not has_unit(udir, f'base|{which}|{task}'):
            ensure_base_unit(udir, which, task, eng_fn(task))
    eng.clear()
    lm = lm_loss_batches(model, seqs_eval, which, udir)
    units = load_units(udir)
    pr, thr, noise = analyze_grown(fz, units, rows_test, which)
    gate = hard_gate(pr)
    jdump(res_path, dict(step=step, label='EKSPLORACYJNE (etap 1, wczesna dynamika)', thresholds=thr, gate=gate, pairs=pr,
                         advisory=dict(validity=validity(fz, units, rows_test, which), noise_c2_vs_c1=noise,
                                       act_clone1_vs_parent=act_check(fz, units, which)),
                         lm_loss=lm, time=time.strftime('%F %T')))
    log(f'checkpoint {step}: {gate["verdict"]} | NLL={lm["mean_nll"]:.3f}')


# ================================================================== selftest
def tiny_model(n_layers=8, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=True, rms_norm_eps=1e-6,
                      rope_theta=1e6, attn_implementation='eager')
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.15)
        E = m.get_output_embeddings().weight
        u = (E[5] - E[9]) * m.model.norm.weight
        u = u / u.norm()
        for l, n in ((3, 7), (5, 11)):
            m.model.layers[l].mlp.down_proj.weight[:, n] = 2.0 * u
            m.model.layers[l].mlp.gate_proj.weight[n, :] += 0.3 * u
            m.model.layers[l].mlp.up_proj.weight[n, :] += 0.3 * u
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def tiny_rows(n=16, seed=1):
    rng = np.random.default_rng(seed)
    return [dict(ids=[int(x) for x in rng.integers(10, 97, int(rng.integers(5, 9)))], pos_id=5, neg_id=9,
                 cls='a' if i % 2 else 'b', block=f'b{i}', text=str(i)) for i in range(n)]


def selftest():
    global LOG_PATH, _GROWN_FORBIDDEN, OFFSET, SEQ, RESULT_S0, S1_DIR, UNITS_S0, CHECKS_S0, RAM_PAUSE_GB, PAUSE_LIMIT_S, PAUSE_SLEEP_S
    t_all = time.time()
    lowprio()
    LOG_PATH = Path(tempfile.gettempdir()) / 'p10_selftest.log'
    report = {}
    torch.set_default_dtype(torch.float32)
    rows = tiny_rows()
    # 1) DUS: tiny 8 warstw, kopia 2..5 -> 12 warstw, clone_2 = L+4
    m = tiny_model()
    base_full = full_forward_margins(m, rows, {})
    eng_p = Engine(m, rows)
    report['parent_cache_vs_full'] = float(np.abs(eng_p.base - base_full).max())
    report['margin_scale'] = float(np.abs(base_full).max())
    TOL = 1e-5 * max(1.0, report['margin_scale'])            # 1e-5 względem skali marginesu (FP32)
    report['tol'] = TOL
    assert report['parent_cache_vs_full'] < TOL, report
    _GROWN_FORBIDDEN = True
    try:
        grow_dus(m, 2, 6)
        raise AssertionError('blokada --freeze nie zadziałała')
    except AssertionError as e:
        assert 'zabroniony' in str(e), e
    _GROWN_FORBIDDEN = False
    src, chk = grow_dus(m, 2, 6)
    assert chk['PASS'] and len(m.model.layers) == 12 and src == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7], src
    assert all(m.model.layers[i].self_attn.layer_idx == i for i in range(12))
    report['dus'] = dict(n_layers=12, src=src, bitwise=chk['PASS'])
    # 2) sham + parytet ablacji (ścieżka KV vs pełny forward), pojedyncza i łączna; sprawdzenie M4 (ostatnia warstwa)
    eng = Engine(m, rows)
    report['grown_cache_vs_full_base'] = float(np.abs(eng.base - full_forward_margins(m, rows, {})).max())
    l1, l2, n = 3, 7, 7
    sham, _ = eng.d({l1: [(n, 0.0)], l2: [(n, 0.0)]})
    report['sham_max_abs_d'] = float(np.abs(sham).max())
    assert report['sham_max_abs_d'] == 0.0, report
    par = {}
    fb = full_forward_margins(m, rows, {})
    for name, ed in (('clone_1', {l1: [(n, 1.0)]}), ('clone_2', {l2: [(n, 1.0)]}), ('joint', {l1: [(n, 1.0)], l2: [(n, 1.0)]}),
                     ('dose_c2', {l2: [(n, 0.0, eng_p.act_base[l1][:, n])]})):
        d_c, _ = eng.d(ed)
        d_f = full_forward_margins(m, rows, ed) - fb
        par[name] = dict(max_abs_diff=float(np.abs(d_c - d_f).max()), mean_abs_effect=float(np.abs(d_f).mean()))
    report['parity'] = par
    assert all(v['max_abs_diff'] < TOL for v in par.values()), par
    assert all(v['mean_abs_effect'] > 0.05 for v in par.values()), par
    rpc = real_parity_check(m, rows[:4], {l1: [(n, 1.0)], l2: [(n, 1.0)]})
    report['real_parity_check_tiny'] = dict(last_layer_hook_calls=rpc['last_layer_hook_calls'], PASS=rpc['PASS'])
    report['kv_self_check'] = eng.self_check()
    # H2: aktywacja clone_1 w dziecku == rodzic (bitowo), clone_2 inna; równa dawka w clone_1 == ablacja clone_1
    report['act_clone1_vs_parent_max'] = float(np.abs(eng.act_base[l1][:, n] - eng_p.act_base[l1][:, n]).max())
    assert report['act_clone1_vs_parent_max'] <= ACT_EQ_TOL, report
    report['act_clone2_vs_parent_max'] = float(np.abs(eng.act_base[l2][:, n] - eng_p.act_base[l1][:, n]).max())
    dd1, _ = eng.d({l1: [(n, 0.0, eng_p.act_base[l1][:, n])]})
    dc1, _ = eng.d({l1: [(n, 1.0)]})
    report['dose_c1_vs_clone1_max'] = float(np.abs(dd1 - dc1).max())
    assert report['dose_c1_vs_clone1_max'] < TOL, report
    _, pre = eng.d({l1: [(n, 1.0)], l2: [(n, 1.0)]})
    report['act_pre_c2_in_joint_changed'] = float(np.abs(pre[(l2, n)] - eng.act_base[l2][:, n]).max())
    assert np.allclose(pre[(l1, n)], eng.act_base[l1][:, n], atol=1e-6)
    # 3) atrybucja vs różnica skończona (porcje po 5 wierszy, M5)
    m2 = tiny_model()
    A = attribution(m2, rows, [3], chunk=5)
    A_full = attribution(m2, rows, [3], chunk=100)
    report['attr_chunk_vs_full'] = float(np.abs(A[3] - A_full[3]).max())
    assert report['attr_chunk_vs_full'] < 1e-6, report
    eps = 1e-3
    e2 = Engine(m2, rows)
    fd = (e2.d({3: [(n, -eps)]})[0] - e2.d({3: [(n, eps)]})[0]) / (2 * eps)   # x*(1±eps): różnica centralna
    report['attr_vs_ablation_corr'] = float(np.corrcoef(A[3][:, n], -e2.d({3: [(n, 1.0)]})[0])[0, 1])
    report['attr_vs_fd_max_abs'] = float(np.abs(A[3][:, n] - fd).max())
    report['attr_scale'] = float(np.abs(A[3][:, n]).max())
    assert report['attr_vs_fd_max_abs'] < 2e-3 * (1 + report['attr_scale']), report
    # 4) wybór w rodzicu z kontrolą dopasowaną (progi zerowe) + kontrole szumu
    with tempfile.TemporaryDirectory() as td:
        trows = {t: {'SEL': tiny_rows(12, 10 + i), 'PRED': tiny_rows(12, 20 + i)} for i, t in enumerate(TASKS[:2])}
        pairs, stats = select_pairs(m2, trows, Path(td) / 'uf', d_min=0.0, topk=4, n_rand=3, max_per_task=2,
                                    layers=[2, 3, 4, 5], ff=128)
        lns = [(p['L'], p['n']) for p in pairs] + [(p['L'], p['ctrl_matched']) for p in pairs]
        assert 1 <= len(pairs) <= 4 and len(set(lns)) == len(lns), pairs
        # N1: kontrola dopasowana poza kandydatami top-k i losowymi weryfikacji WSZYSTKICH zadań; brak jednostek ablacji puli
        excl = {(c['L'], c['n']) for st in stats['per_task'].values() for c in st['candidates']}
        excl |= {(c['L'], r) for st in stats['per_task'].values() for c in st['candidates'] for r in c['rand_neurons']}
        assert all((p['L'], p['ctrl_matched']) not in excl for p in pairs), pairs
        assert not any('mpool' in k for k in load_units(Path(td) / 'uf'))
        # niezależne przeliczenie dopasowania dla pierwszej pary (|log act| + |log ||w_down|||, PRED rodzica)
        p0 = pairs[0]
        am = np.clip(np.abs(Engine(m2, trows[p0['task']]['PRED']).act_base[p0['L']]).mean(0).astype(np.float64), 1e-6, None)
        wn = np.clip(m2.model.layers[p0['L']].mlp.down_proj.weight.float().norm(dim=0).numpy().astype(np.float64), 1e-6, None)
        dist = np.abs(np.log(am / am[p0['n']])) + np.abs(np.log(wn / wn[p0['n']]))
        dist[sorted({j for (ll, j) in excl if ll == p0['L']} | {q['n'] for q in pairs if q['L'] == p0['L']})] = np.inf
        assert int(np.argmin(dist)) == p0['ctrl_matched'], (int(np.argmin(dist)), p0)
        nc = noise_controls(pairs, 128, n=3)
        assert all(len(v) == 3 for v in nc.values())
        assert all(p['ctrl_random'] in nc[f'{p["task"]}|{p["L"]}'] and p['ctrl_random'] not in (p['n'], p['ctrl_matched']) for p in pairs)
        report['select_tiny'] = dict(n_pairs=len(pairs), first=pairs[0]['pair_id'],
                                     matched_dist=[round(p['ctrl_matched_dist'], 4) for p in pairs], matched_recheck='PASS')
    # 5) klasyfikacja (midblock.classify_pair) + bramka na liczbach syntetycznych (H1, M1)
    cp = mb().classify_pair
    ts, tj = 0.025, 0.030
    assert taus_from_controls([0.0, 0.01], [0.0]) == (0.02, 0.02)
    assert abs(taus_from_controls(list(np.linspace(0, 1, 101)), [0.5])[0] - 0.95) < 1e-12
    syn = lambda d1, d2, dj: dict(cp(d1, d2, dj, ts, tj, None, None))
    c2 = syn(-0.01, -0.48, -0.49)
    assert c2['scenario'] == 'Wyciszenie jednego klonu' and c2['silenced_which'] == 'clone_1_silenced'
    c1 = syn(-0.42, 0.01, -0.41)
    assert c1['silenced_which'] == 'clone_2_silenced'
    split = syn(-0.24, -0.22, -0.45)
    assert split['scenario'] == 'Podział funkcji'
    org = syn(-0.04, -0.05, -0.45)
    assert org['scenario'] == 'Redundancja kompensacyjna'
    none = syn(-0.01, 0.005, -0.015)
    assert not none['active_in_child']
    g = lambda prs, **kw: hard_gate(prs, **kw)['verdict']
    assert g([c2] * 8 + [c1] * 1 + [split] * 1 + [none] * 3) == 'ASYMETRIA_OBECNA_PRZY_INICJALIZACJI'
    assert g([split] * 7 + [org] * 1 + [c2] * 2) == 'ASYMETRIA_NIEOBECNA_W_KROKU_0'
    assert g([c1] * 9 + [split]) == 'ASYMETRIA_ODWROTNA_CLONE1'
    assert g([c2] * 4 + [c1] * 4 + [split] * 2) == 'NIEROZSTRZYGNIĘTE'      # 80% jednostronnych, kierunek mieszany
    assert g([c2] * 5 + [split] * 5) == 'NIEROZSTRZYGNIĘTE'
    assert g([c2] * 9) == 'NIEROZSTRZYGNIĘTE'                              # n=9 < 10 aktywnych
    assert g([c2] * 2) == 'NIEROZSTRZYGNIĘTE'                              # n=2
    assert g([split] * 9) == 'NIEROZSTRZYGNIĘTE'                           # n=9 < 10 także dla gałęzi „nieobecna”
    assert g([c2] * 4, min_active=3) == 'NIEROZSTRZYGNIĘTE'                # 4 < 5 jednostronnych
    assert g([none] * 3) == 'NIEROZSTRZYGNIĘTE'
    report['gate_synthetic'] = 'PASS'
    # 6) wznowienie po przerwaniu + STOP + limit pauzy RAM
    saved = (OFFSET, SEQ, RESULT_S0, S1_DIR, UNITS_S0, CHECKS_S0, RAM_PAUSE_GB, PAUSE_LIMIT_S, PAUSE_SLEEP_S)
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            OFFSET = 4
            fzr = dict(tasks_used=['num_close'], pairs=[dict(pair_id='P01', task='num_close', target_cls='a', L=3, n=7, clone_1_L=3,
                                                             clone_2_L=7, ctrl_matched=11, ctrl_random=1)],
                       noise_controls={'num_close|3': [1, 2, 4]})
            mg = tiny_model()
            pu_specs = stage0_specs(fzr, 'parent')
            rt = {'num_close': rows}
            mkp = lambda task: Engine(mg, rt[task])
            pu = run_units(pu_specs, td / 'p', mkp, 'resume-parent')
            grow_dus(mg, 2, 6)
            specs = stage0_specs(fzr, 'grown', pu)
            mk = lambda task: Engine(mg, rt[task])
            run_units(specs, td / 'full', mk, 'resume-ref')
            try:
                run_units(specs, td / 'res', mk, 'resume-a', stop_after=3)
                raise AssertionError('brak przerwania')
            except StopRun:
                pass
            assert len([k for k in load_units(td / 'res') if not k.startswith('base|')]) == 3
            stop_file = td / 'STOP'
            stop_file.write_text('x')
            try:
                run_units(specs, td / 'res', mk, 'resume-stop', stop_path=stop_file)
                raise AssertionError('STOP zignorowany')
            except StopRun:
                pass
            stop_file.unlink()
            run_units(specs, td / 'res', mk, 'resume-b')
            a, b = load_units(td / 'full'), load_units(td / 'res')
            assert set(a) == set(b) and len([k for k in a if not k.startswith('base|')]) == len(specs)
            report['resume_max_abs_diff'] = max(float(np.abs(np.array(a[k].get('d', a[k].get('base'))) - np.array(b[k].get('d', b[k].get('base')))).max()) for k in a)
            assert report['resume_max_abs_diff'] < 1e-9, report
            RAM_PAUSE_GB, PAUSE_LIMIT_S, PAUSE_SLEEP_S = 1e9, 0.2, 0.05
            try:
                guard(td / 'NOSTOP')
                raise AssertionError('limit pauzy RAM nie zadziałał')
            except RamAbort:
                report['ram_pause_limit'] = 'PASS'
    finally:
        OFFSET, SEQ, RESULT_S0, S1_DIR, UNITS_S0, CHECKS_S0, RAM_PAUSE_GB, PAUSE_LIMIT_S, PAUSE_SLEEP_S = saved
    # 7) krok treningu etapu 1 + stan wznowienia (H3)
    mt = tiny_model()
    grow_dus(mt, 2, 6)
    opt, sched = setup_training(mt)
    pool = np.random.default_rng(3).integers(0, 97, size=(40, 32))
    bf = make_batch_fn(pool)
    e0 = mt.model.embed_tokens.weight.clone()
    w1 = mt.model.layers[3].mlp.down_proj.weight.clone()
    l0 = train_step(mt, opt, sched, lambda s, k, bs: torch.tensor(pool[(s * 2 + k) * bs:(s * 2 + k + 1) * bs]), 0, micro_bs=2, accum=2)
    assert torch.equal(e0, mt.model.embed_tokens.weight), 'embeddingi zmienione'
    assert not torch.equal(w1, mt.model.layers[3].mlp.down_proj.weight), 'warstwa nie trenowana'
    assert not torch.equal(mt.model.layers[3].mlp.down_proj.weight, mt.model.layers[7].mlp.down_proj.weight), 'klony dzielą wagi'
    assert bf(0, 0, 2).shape == (2, 32)
    with tempfile.TemporaryDirectory() as td:
        assert save_resume(mt, opt, sched, 1, Path(td) / 'rs.pt', Path(td) / 'rs.json')
        mr = tiny_model()
        grow_dus(mr, 2, 6)
        optr, schedr = setup_training(mr)
        assert load_resume(mr, optr, schedr, Path(td) / 'rs.pt') == 1
        assert all(torch.equal(a_, b_) for a_, b_ in zip(mt.state_dict().values(), mr.state_dict().values()))
        bfn = lambda s, k, bs: torch.tensor(pool[(s * 2 + k) * bs:(s * 2 + k + 1) * bs])
        train_step(mt, opt, sched, bfn, 1, micro_bs=2, accum=2)
        train_step(mr, optr, schedr, bfn, 1, micro_bs=2, accum=2)
        report['resume_state_next_step_max_diff'] = max(float((a_ - b_).abs().max()) for a_, b_ in zip(mt.state_dict().values(), mr.state_dict().values()))
        assert report['resume_state_next_step_max_diff'] < 1e-6, report
    report['train_step'] = dict(loss=l0, emb_frozen=True, clones_diverged=True)
    # 8) integracja ścieżki etapu 0 na tiny: rodzic -> DUS w miejscu -> dziecko -> analiza -> checkpoint 0 etapu 1
    saved = (OFFSET, SEQ, RESULT_S0, S1_DIR, UNITS_S0, CHECKS_S0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        OFFSET, SEQ, RESULT_S0, S1_DIR, UNITS_S0, CHECKS_S0 = 4, 32, td / 'W.json', td / 's1', td / 'u', td / 'chk.json'
        try:
            mi = tiny_model()
            fz = dict(tasks_used=['num_close', 'yesno'], pairs_sha256='x',
                      pairs=[dict(pair_id='P01', task='num_close', target_cls='a', L=3, n=7, clone_1_L=3, clone_2_L=7, ctrl_matched=20),
                             dict(pair_id='P02', task='yesno', target_cls='b', L=5, n=11, clone_1_L=5, clone_2_L=9, ctrl_matched=30)],
                      noise_controls={'num_close|3': [1, 2, 4, 8, 9], 'yesno|5': [1, 2, 3, 4, 5]})
            for p in fz['pairs']:
                p['ctrl_random'] = fz['noise_controls'][f'{p["task"]}|{p["L"]}'][0]
            rt = {'num_close': rows, 'yesno': tiny_rows(16, 7)}
            mk = lambda task: Engine(mi, rt[task])
            run_units(stage0_specs(fz, 'parent'), UNITS_S0, mk, 'int-parent')
            seqs = np.random.default_rng(0).integers(0, 97, (6, 32))
            lp = lm_loss_batches(mi, seqs, 'parent', UNITS_S0)
            grow_dus(mi, 2, 6)
            pu = load_units(UNITS_S0, 'parent|')
            run_units(stage0_specs(fz, 'grown', pu), UNITS_S0, mk, 'int-grown', on_unit=early_act_checker(fz, pu))
            bad = dict(pu)
            k0 = 'parent|num_close|target|P01'
            bad[k0] = dict(pu[k0], act_base={kk: [x + 1e-3 for x in vv] for kk, vv in pu[k0]['act_base'].items()})
            try:
                early_act_checker(fz, bad)('grown|num_close|clone_1|P01', load_units(UNITS_S0)['grown|num_close|clone_1|P01'])
                raise AssertionError('wczesne sprawdzenie clone_1 nie wykryło różnicy')
            except AssertionError as e:
                assert 'kroku 0' in str(e), e
            lg = lm_loss_batches(mi, seqs, 'grown', UNITS_S0)
            u = load_units(UNITS_S0)
            ac = act_check(fz, u, 'grown')
            assert ac['PASS'] and ac['max_abs_diff'] == 0.0, ac
            out = analyze_stage0(fz, u, rt, lp, lg, {'PASS': True}, {'freeze_tag_present': False, 'code_unchanged': True}, ['x'], {}, 0.0,
                                 {'act_clone1_eq_parent': ac}, write=True)
            assert out['label'] == 'EKSPLORACYJNE' and out['gate']['n_pairs'] == 2 and RESULT_S0.exists()
            assert out['gate']['verdict'] == 'NIEROZSTRZYGNIĘTE'          # n=2 < 10 aktywnych
            assert all(abs(p['advisory_equal_dose']['d_dose_c1'] - p['d_clone_1']) < TOL for p in out['pairs'])
            assert set(out['advisory']['validity']) == {'num_close', 'yesno'}
            measure_checkpoint(mi, fz, rt, seqs, 0, S1_DIR / 'W0.json', pu)
            w0 = jload(S1_DIR / 'W0.json')
            assert w0['gate'] == out['gate'], 'checkpoint 0 != etap 0'
            report['stage0_integration'] = dict(verdict=out['gate']['verdict'], label=out['gate']['etykieta'],
                                                tau=[out['thresholds']['tau_single'], out['thresholds']['tau_joint']],
                                                delta_nll=out['lm_loss']['delta_nll'], act_check=ac['max_abs_diff'],
                                                validity={t: v['acc_grown'] for t, v in out['advisory']['validity'].items()},
                                                scenarios=[p['scenario'] for p in out['pairs']])
        finally:
            OFFSET, SEQ, RESULT_S0, S1_DIR, UNITS_S0, CHECKS_S0 = saved
    report['elapsed_s'] = time.time() - t_all
    log('SELFTEST OK:', json.dumps(report, ensure_ascii=False, default=float))
    return report


# ================================================================== smoke (≤1 min, prawdziwy model)
def smoke():
    lowprio(2)
    t = time.time()
    tok = load_tokenizer()
    rows, dropped, counts = build_task_rows(tok)
    t_rows = time.time() - t
    model = load_parent()
    t_load = time.time() - t
    src, chk = grow_dus(model)
    t_grow = time.time() - t
    r = rows['num_close']['SEL']                 # L2: smoke na SEL, nie na TEST
    t1 = time.time()
    eng = Engine(model, r)
    t_eng = time.time() - t1
    t2 = time.time()
    eng.d({6: [(0, 1.0)], 18: [(0, 1.0)]})
    t_var = time.time() - t2
    out = dict(rows_counts=counts, dropped=dropped, n_layers=len(model.model.layers), dus_bitwise=chk['PASS'],
               t_rows_s=t_rows, t_load_s=t_load - t_rows, t_grow_s=t_grow - t_load,
               t_engine_prep_s=t_eng, t_one_variant_s=t_var, n_rows=len(r), rss_gib=proc_stats()['rss_gib'],
               peak_gib=proc_stats()['peak_gib'], total_s=time.time() - t)
    log('SMOKE:', json.dumps(out, ensure_ascii=False, default=float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default=None, choices=[None, 'run'])
    ap.add_argument('--stage', type=int, choices=[0, 1])
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--pilot-steps', type=int, default=None)
    ap.add_argument('--steps', type=int, default=400, choices=[400, 800])
    ap.add_argument('--train-sources', default='all_but_eval', choices=['all_but_eval', 'wikitext'])
    ap.add_argument('--allow-code-change', action='store_true')
    ap.add_argument('--force-stage1', action='store_true')
    a = ap.parse_args()
    try:
        if a.selftest:
            selftest()
        elif a.smoke:
            smoke()
        elif a.freeze:
            freeze()
        elif a.analyze_only:
            analyze_only()
        elif a.cmd == 'run' and a.stage == 0:
            stage0(a.allow_code_change)
        elif a.cmd == 'run' and a.stage == 1:
            stage1(a.pilot_steps, a.steps, a.train_sources, a.force_stage1)
        else:
            ap.print_help()
            return 2
        return 0
    except StopRun as exc:
        log('ZATRZYMANO czysto (wznawialne):', exc)
        return 4
    except RamAbort as exc:
        log('PRZERWANO z braku RAM (wznawialne):', exc)
        return 5


if __name__ == '__main__':
    sys.exit(main())
