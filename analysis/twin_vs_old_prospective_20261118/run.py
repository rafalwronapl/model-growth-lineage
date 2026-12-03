"""Twin-vs-old prospective test, MEASUREMENT stage (protocol PREREG.md, rounds 1-3).
Zero ablation (last token, down_proj input, as atlas.stream_atlas pass 2 / ancestors/run.py) on the FRESH rows frozen in
fresh_rows.json (sha checked against prediction.json), evaluable pairs only.
  --model 32B : per pair old, twin, both (old+twin together), 3 fake twins (frozen in prediction.json); 1 base per task; L0 = 54.
  --model 14B : per pair the parent neuron (for Q = s(e_old+e_tw)/s e_parent); 1 base per task.
Refuses to start without prediction.json + prediction.sha256 (predict.py --weights --rows --freeze). Output result_<model>.json
(atomic), per-row margins for every variant (analysis in analyze.py). DRY=1: tokenizer only, no model; uses candidates.json if no
prediction.json exists (fakes replaced by placeholders), writes nothing but the log.
Usage: python analysis/twin_vs_old_prospective_20261118/run.py --model 32B   (DRY=1 for dry run)"""
import os, sys, json, time, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
HERE = Path(__file__).parent; DRY = os.environ.get('DRY') == '1'
MODEL = {'32B': 'Qwen2.5-32B', '14B': 'Qwen2.5-14B'}[sys.argv[sys.argv.index('--model') + 1]]
LOG = HERE / (f'log_dry_{MODEL}.txt' if DRY else f'log_{MODEL}.txt'); OUTF = HERE / f'result_{MODEL}.json'
import numpy as np


def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(map(str, a)); print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(s + '\n')


def parse(s): l, n = s[1:].split('N'); return int(l), int(n)


def load_prediction():
    pf, sf = HERE / 'prediction.json', HERE / 'prediction.sha256'
    if pf.exists() and sf.exists():
        txt = pf.read_text(encoding='utf-8')
        assert hashlib.sha256(txt.encode()).hexdigest() == sf.read_text().strip(), 'prediction.json sha mismatch'
        P = json.loads(txt)
        assert hashlib.sha256((HERE / 'fresh_rows.json').read_bytes()).hexdigest() == P['fresh_rows_sha256'], 'fresh_rows.json changed'
        return P, False
    if not DRY: sys.exit('REFUSED: prediction.json / prediction.sha256 missing -- run predict.py --weights --rows --freeze first')
    P = json.load(open(HERE / 'candidates.json', encoding='utf-8'))
    for c in P['pairs']:
        if not c.get('fakes'):
            cl = c['child_layer']; c['fakes'] = [dict(child=f'L{cl}N{13824 + 1000 * k + 7}') for k in range(1, 4)]  # DRY placeholders
    return P, True


def variants(pairs):
    """(task, label, {layer:[neurons]}); labels unique per task; identical neuron sets shared across pairs."""
    V = {}
    for c in pairs:
        t = c['task']
        if MODEL == 'Qwen2.5-14B':
            l, n = parse(c['parent']); V[(t, f'parent|{c["parent"]}')] = {l: [n]}; continue
        lo, no = parse(c['old']); lt, nt = parse(c['twin']); assert lo == lt
        V[(t, f'old|{c["old"]}')] = {lo: [no]}; V[(t, f'twin|{c["twin"]}')] = {lt: [nt]}
        V[(t, f'both|{c["old"]}+{c["twin"]}')] = {lo: [no, nt]}
        for f in c['fakes']:
            lf, nf = parse(f['child']); V[(t, f'fake|{f["child"]}')] = {lf: [nf]}
    return [(t, k, z) for (t, k), z in sorted(V.items())]


def fresh_rows(sh, tasks):
    """Rebuild token ids for the frozen fresh texts (single-token pos/neg, same filter as tasks.build)."""
    from atlas import tasks as T, stream_atlas as SA
    FR = json.load(open(HERE / 'fresh_rows.json', encoding='utf-8'))
    gen = {(e['task'], e['text']): e for e in T.generate_v3()}
    for e in SA.attractor_rows(sh, 3): gen[('attractor', e['text'])] = e
    rows = []
    for t in tasks:
        for txt, b, c in zip(FR[t]['texts'], FR[t]['blocks'], FR[t]['cls']):
            e = gen[(t, txt)]; assert e['block'] == b and e['cls'] == c, (t, txt)
            p, n = (e['pos_id'], e['neg_id']) if 'pos_id' in e else (sh.token_id(e['pos']), sh.token_id(e['neg'])); assert p is not None and n is not None and p != n, (t, txt)
            rows.append(dict(task=t, text=txt, block=b, cls=c, pos_id=p, neg_id=n, ids=sh.ids([txt])[0]))
    return rows


def main():
    P, dry_source = load_prediction()
    pairs = [c for c in P['pairs'] if c.get('evaluable')]
    assert pairs, 'no evaluable pairs (run predict.py --rows)'
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    from atlas import heavy_I_common as IC
    path = ROOT / 'models' / MODEL; tok = AutoTokenizer.from_pretrained(path); sh = Shim(tok)
    TASKS = sorted({c['task'] for c in pairs}); test = fresh_rows(sh, TASKS); V = variants(pairs)
    log('model', MODEL, 'pairs', len(pairs), 'tasks', TASKS, 'rows', len(test), 'variants', len(V), 'dry_source_candidates' if dry_source else '')
    if DRY:
        L0 = min(l for _, _, z in V for l in z); log('L0', L0, 'labels', [f'{t}|{k}' for t, k, _ in V][:12], '...'); log('DRY done'); return
    IC.lowprio(int(os.environ.get('ATLAS_THREADS', '4')))
    import psutil, torch
    while psutil.virtual_memory().available / 2**30 < 8: log('waiting for >=8 GiB free RAM'); time.sleep(60)
    from atlas.stream_atlas import Streamer
    S = Streamer(path); t0 = time.time(); CHUNK = int(os.environ.get('STREAM_CHUNK_ROWS', '48'))
    assert S.cfg.intermediate_size == (27648 if MODEL == 'Qwen2.5-32B' else 13824)
    under = [i for tt, i in tok.get_vocab().items() if set(tok.convert_tokens_to_string([tt]).strip()) == {'_'}]
    L0 = min(l for _, _, z in V for l in z); tg = {}
    for i, r in enumerate(test): tg.setdefault((r['task'], len(r['ids'])), []).append(i)
    H = {g: S.emb(torch.tensor([test[i]['ids'] for i in idx])) for g, idx in tg.items()}; VS = {}; l2 = 0
    # checkpoint/resume (review R3-M1), as atlas/heavy_I_test.py: state saved atomically every CK_EVERY layers; signature guards inputs
    CK = HERE / f'partial_{MODEL}.ckpt'; CK_EVERY = int(os.environ.get('CK_EVERY', '4'))
    sig = dict(model=MODEL, prediction_sha=(HERE / 'prediction.sha256').read_text().strip(), n_rows=len(test), variants=[f'{t}|{k}' for t, k, _ in V], L0=L0)
    if CK.exists():
        try:
            st = torch.load(CK, weights_only=False)
            if st.get('sig') == sig: H, VS, l2 = st['H'], st['VS'], st['l'] + 1; log('resume after layer', st['l'])
            else: log('checkpoint signature mismatch -> start over')
        except Exception as e: log('checkpoint unreadable -> start over', repr(e))
    def ck(l): tmp = CK.with_suffix('.tmp'); torch.save(dict(H=H, VS=VS, l=l, sig=sig), tmp); os.replace(tmp, CK)
    log('model loaded; L0', L0, 'groups', len(tg), 'start layer', l2)
    with torch.inference_mode():
        for l in range(l2, S.L):
            S.layer.load_state_dict(S.W.layer_sd(l), strict=False); S.cur = l
            for g, idx in tg.items():
                x = H[g]
                if l == L0: VS[g] = [vi for vi, (t, _, _) in enumerate(V) if t == g[0]]; x = torch.cat([x] * (1 + len(VS[g])), 0)
                Pn = len(idx); Z = [((j + 1), V[vi][2]) for j, vi in enumerate(VS[g])] if l >= L0 else []
                nb = x.shape[0] // Pn; CB = max(1, int(CHUNK // max(Pn, 1))); outs = []
                for a in range(0, nb, CB):
                    S.zero = [(slice((j - a) * Pn, (j - a + 1) * Pn), z) for j, z in Z if a <= j < a + CB]; outs.append(S.step(x[a * Pn:min(nb, a + CB) * Pn]))
                H[g] = torch.cat(outs, 0) if len(outs) > 1 else outs[0]; S.zero = []; del outs
            if l % CK_EVERY == CK_EVERY - 1 or l == S.L - 1: ck(l)
            log('layer', l, f'{time.time() - t0:.0f}s')
        res = {}
        for g, idx in tg.items():
            h = S.norm(H[g][:, -1]); lp = torch.log_softmax(h @ S.head.T, -1); Pn = len(idx)
            pid = torch.tensor([test[i]['pos_id'] for i in idx]); nid = torch.tensor([test[i]['neg_id'] for i in idx])
            for j, vi in enumerate([None] + VS[g]):
                s = lp[j * Pn:(j + 1) * Pn]; m = (s.gather(1, pid[:, None]) - s.gather(1, nid[:, None]))[:, 0]
                key = f'{g[0]}|' + ('base' if vi is None else V[vi][1]); d = res.setdefault(key, dict(m=[], blank=[], row=[]))
                d['m'] += m.tolist(); d['blank'] += s[:, under].exp().sum(1).tolist(); d['row'] += idx
    rows_meta = [dict(task=r['task'], block=r['block'], cls=r['cls'], text=r['text']) for r in test]
    R = dict(model=MODEL, prediction_sha256=(HERE / 'prediction.sha256').read_text().strip(), margins=res, rows=rows_meta,
             variants=[[t, k, {str(a): b for a, b in z.items()}] for t, k, z in V], L0=L0, seconds=time.time() - t0, prereg='PREREG.md')
    tmp = OUTF.with_suffix('.tmp'); tmp.write_text(json.dumps(R, ensure_ascii=False), encoding='utf-8'); os.replace(tmp, OUTF)
    log('checkpoint kept until result verified:', CK.name)
    log('DONE', MODEL, len(res), 'variants', f'{time.time() - t0:.0f}s')


if __name__ == '__main__': main()
