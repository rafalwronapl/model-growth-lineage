"""Niezależne przeliczenie map rodowodu z wag (recenzja LINEAGE v6, rozdz. 3). Kod NIE korzysta ze skryptów autora.
Metoda: dla każdej pary (rodzic->dziecko) losujemy R indeksów neuronów (< min szerokości MLP w porównaniu), czytamy TYLKO
te wiersze gate_proj i up_proj (pierwsze dA współrzędnych, dA = min d_model) bezpośrednio z pliku safetensors (seek+readinto,
bez mmap, bez wczytywania całego tensora). Macierz S[c,p] = średni cos wiersza i dziecka c z wierszem i rodzica p (gate; up osobno).
Mapa: best parent = argmax_p S_gate[c,p]. Tła: (1) random-pair: cos(wiersz i dziecka, wiersz pi(i) rodzica) w najlepszej
warstwie; (2) przemieszane warstwy = rozkład S poza najlepszą warstwą (second best, mediana); (3) niespokrewniony model tej
samej architektury jako 'rodzic' lub 'dziecko' (max S). Falcon3: pełny test permutacji — dla 64 wierszy z każdej z 40 warstw
dziecka max|cos| względem WSZYSTKICH 23040 wierszy każdej z 28 warstw rodzica (czytane kawałkami), null = te same wiersze
dziecka z przemieszanymi współrzędnymi. Zapis po każdej jednostce do out/<unit>.json (wznawialny: gotowe są pomijane).
Strażnik RAM: przy dostępnej pamięci < MIN_GIB czeka (log co 5 min). Linie postępu: 'mapsrev unit i/N '.
SELFTEST=1: syntetyczny mini-model w katalogu tymczasowym."""
import os, sys, json, struct, time, glob, re, random, tempfile
from pathlib import Path
import torch, psutil
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
D = Path(__file__).resolve().parent; OUT = D / 'out'
M = Path(os.environ.get('MAPSREV_MODELS', 'D:/interpretability-lab-models'))
R = int(os.environ.get('MAPSREV_R', '256')); MIN_GIB = float(os.environ.get('MAPSREV_MIN_GIB', '1.5')); SEED = 20261126
DT = {'BF16': (torch.bfloat16, 2), 'F16': (torch.float16, 2), 'F32': (torch.float32, 4)}

def ram_wait():
    t = 0
    while psutil.virtual_memory().available / 2**30 < MIN_GIB:
        if time.time() - t > 300: print('mapsrev RAM low, czekam', round(psutil.virtual_memory().available / 2**30, 2), flush=True); t = time.time()
        time.sleep(30)

class ST:
    """Czytnik safetensors bez mmap: nagłówki raz, wiersze przez seek."""
    def __init__(s, path):
        s.path = Path(path); s.meta = {}
        fs = sorted(s.path.glob('*.safetensors'))
        if not fs: raise FileNotFoundError(f'brak safetensors w {path}')
        for f in fs:
            with open(f, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n))
            h.pop('__metadata__', None)
            for k, v in h.items(): s.meta[k] = (f, 8 + n, v)
        pat = re.compile(r'^(.*?)layers\.(\d+)\.mlp\.gate_proj\.weight$'); pre = {}
        for k in s.meta:
            m = pat.match(k)
            if m and not m.group(1).startswith('mtp'): pre.setdefault(m.group(1), set()).add(int(m.group(2)))
        s.prefix = max(pre, key=lambda p: len(pre[p])); s.L = max(pre[s.prefix]) + 1
        g = s.meta[s.key(0, 'gate')][2]['shape']; s.width, s.d = g
    def key(s, l, w): return f'{s.prefix}layers.{l}.mlp.{w}_proj.weight'
    def rows(s, l, w, idx, dA):
        f, base, v = s.meta[s.key(l, w)]; dt, sz = DT[v['dtype']]; cols = v['shape'][1]; a = v['data_offsets'][0]
        out = torch.empty(len(idx), dA); buf = bytearray(dA * sz)
        order = sorted(range(len(idx)), key=lambda j: idx[j])
        with open(f, 'rb', buffering=0) as fh:
            for j in order:
                fh.seek(base + a + idx[j] * cols * sz); mv = memoryview(buf); got = 0
                while got < len(buf):
                    r = fh.readinto(mv[got:])
                    if not r: raise IOError('short read')
                    got += r
                out[j] = torch.frombuffer(buf, dtype=dt).float()
        return out
    def chunks(s, l, w, dA, step=2048):
        f, base, v = s.meta[s.key(l, w)]; dt, sz = DT[v['dtype']]; rows_, cols = v['shape']; a = v['data_offsets'][0]
        with open(f, 'rb', buffering=0) as fh:
            for r0 in range(0, rows_, step):
                n = min(step, rows_ - r0); buf = bytearray(n * cols * sz); fh.seek(base + a + r0 * cols * sz)
                mv = memoryview(buf); got = 0
                while got < len(buf):
                    r = fh.readinto(mv[got:])
                    if not r: raise IOError('short read')
                    got += r
                yield torch.frombuffer(buf, dtype=dt).view(n, cols)[:, :dA].float()

def feats(st, idx, dA):
    """[L, R, dA] znormalizowane wiersze gate i up (fp16 dla oszczędności RAM)."""
    G = torch.empty(st.L, len(idx), dA, dtype=torch.float16); U = torch.empty_like(G)
    for l in range(st.L):
        ram_wait()
        G[l] = torch.nn.functional.normalize(st.rows(l, 'gate', idx, dA), dim=1).half()
        U[l] = torch.nn.functional.normalize(st.rows(l, 'up', idx, dA), dim=1).half()
    return G, U

def simmat(Fc, Fp):
    """S[c,p] = średnia po wierszach i cos(Fc[c,i], Fp[p,i])."""
    return torch.einsum('cid,pid->cp', Fc.float(), Fp.float()) / Fc.shape[1]

def segments(best, ok):
    seg = [];
    for c, (p, o) in enumerate(zip(best, ok)):
        p = p if o else None
        if seg and ((p is None and seg[-1][2] is None) or (p is not None and seg[-1][2] is not None and p == seg[-1][3] + 1)):
            seg[-1][1] = c; seg[-1][3] = p
        else: seg.append([c, c, p, p])
    return [f'child {a}-{b} <- ' + ('none' if p0 is None else f'parent {p0}-{p1}') for a, b, p0, p1 in seg]

def compare(parent, child, unrel_parents=(), unrel_children=(), thr=0.20):
    P, C = ST(M / parent), ST(M / child)
    Up = [ST(M / u) for u in unrel_parents]; Uc = [ST(M / u) for u in unrel_children]
    dA = min([P.d, C.d] + [u.d for u in Up + Uc]); W = min([P.width, C.width] + [u.width for u in Up + Uc])
    rng = random.Random(SEED); idx = rng.sample(range(W), R); perm = idx[:]; rng.shuffle(perm)
    Gp, Up_ = feats(P, idx, dA); res = {'parent': parent, 'child': child, 'R': R, 'dA': dA, 'W_sampled': W,
                                         'L_parent': P.L, 'L_child': C.L}
    Gc, Uc_ = feats(C, idx, dA)
    S = simmat(Gc, Gp); SU = simmat(Uc_, Up_)
    best = S.argmax(1).tolist(); bv = S.max(1).values
    srt = S.sort(1, descending=True).values; second = srt[:, 1]
    # random-pair null w najlepszej warstwie: wiersze rodzica pod przemieszanymi indeksami
    pos = {v: j for j, v in enumerate(idx)}; pj = torch.tensor([pos[v] for v in perm])
    rp = torch.stack([(Gc[c].float() * Gp[best[c]][pj].float()).sum(1).mean() for c in range(C.L)])
    res['layers'] = [{'c': c, 'best_p': best[c], 'gate': round(bv[c].item(), 4), 'up_at_best': round(SU[c, best[c]].item(), 4),
                      'up_best_p': int(SU[c].argmax()), 'second': round(second[c].item(), 4),
                      'median_other': round(srt[c, 1:].median().item(), 4), 'randpair': round(rp[c].item(), 5)} for c in range(C.L)]
    ok = [bv[c].item() >= thr for c in range(C.L)]
    res['segments_thr020'] = segments(best, ok)
    margin = (bv - torch.maximum(second, rp.abs()))
    res['summary'] = {'n_copy_thr020': sum(ok), 'min_copy_gate': round(min([bv[c].item() for c in range(C.L) if ok[c]], default=0), 4),
                      'max_gate_noncopy': round(max([bv[c].item() for c in range(C.L) if not ok[c]], default=0), 4),
                      'max_second_among_copies': round(max([second[c].item() for c in range(C.L) if ok[c]], default=0), 4),
                      'max_abs_randpair': round(rp.abs().max().item(), 5), 'min_margin_copies': round(min([margin[c].item() for c in range(C.L) if ok[c]], default=0), 4)}
    res['S_gate'] = [[round(x, 4) for x in row] for row in S.tolist()]
    del Gp, Up_
    res['unrelated'] = []
    for u in Up:  # niespokrewniony jako rodzic dla tego dziecka
        Gu, _u = feats(u, idx, dA); Su = simmat(Gc, Gu)
        res['unrelated'].append({'role': 'parent', 'model': u.path.name, 'max': round(Su.max().item(), 4),
                                 'max_per_child_layer_max': round(Su.max(1).values.max().item(), 4), 'median': round(Su.median().item(), 5)}); del Gu, _u
    if Uc:
        Gp, _p = feats(P, idx, dA)
        for u in Uc:
            Gu, _u = feats(u, idx, dA); Su = simmat(Gu, Gp)
            res['unrelated'].append({'role': 'child', 'model': u.path.name, 'max': round(Su.max().item(), 4), 'median': round(Su.median().item(), 5)}); del Gu, _u
    if res['unrelated']: res['summary']['max_unrelated'] = max(x['max'] for x in res['unrelated'])
    else: res['summary']['max_unrelated'] = None; res['unrelated_note'] = 'brak niespokrewnionego modelu tej samej architektury i d_model na dysku'
    return res

def falcon_perm(parent='Falcon3-7B-Base', child='Falcon3-10B-Base', k=64):
    P, C = ST(M / parent), ST(M / child); dA = min(P.d, C.d); rng = random.Random(SEED + 1)
    rows = []; layer_of = []
    for c in range(C.L):
        ram_wait(); idx = sorted(rng.sample(range(C.width), k))
        rows.append(torch.nn.functional.normalize(C.rows(c, 'gate', idx, dA), dim=1)); layer_of += [c] * k
    X = torch.cat(rows); g = torch.Generator().manual_seed(SEED)
    Xn = torch.stack([x[torch.randperm(dA, generator=g)] for x in X])  # null: przemieszane współrzędne
    lo = torch.tensor(layer_of); res = {'parent': parent, 'child': child, 'k_rows_per_child_layer': k, 'dA': dA, 'cells': []}
    for p in range(P.L):
        ram_wait(); mx = torch.zeros(len(X)); mxn = torch.zeros(len(X)); same = torch.zeros(len(X), dtype=torch.bool); r0 = 0
        arg = torch.full((len(X),), -1, dtype=torch.long)
        for ch in P.chunks(p, 'gate', dA):
            chn = torch.nn.functional.normalize(ch, dim=1); A = (X @ chn.T).abs(); v, a = A.max(1)
            upd = v > mx; mx[upd] = v[upd]; arg[upd] = a[upd] + r0
            mxn = torch.maximum(mxn, (Xn @ chn.T).abs().max(1).values); r0 += ch.shape[0]
        for c in range(C.L):
            m = lo == c
            res['cells'].append({'c': c, 'p': p, 'max_abs_cos_median': round(mx[m].median().item(), 4), 'max_abs_cos_max': round(mx[m].max().item(), 4),
                                 'null_median': round(mxn[m].median().item(), 4), 'null_max': round(mxn[m].max().item(), 4), 'argmax_rows': arg[m].tolist()})
        print('mapsrev falcon perm parent layer', p + 1, '/', P.L, flush=True)
    # same-index frakcja: odtwarzamy indeksy wierszy dziecka (ta sama sekwencja rng)
    rng = random.Random(SEED + 1); cid = [sorted(rng.sample(range(C.width), k)) for _ in range(C.L)]
    for cell in res['cells']:
        cell['same_index_frac'] = round(sum(int(a == b) for a, b in zip(cell.pop('argmax_rows'), cid[cell['c']])) / k, 3)
    best = {}
    for cell in res['cells']:
        if cell['c'] not in best or cell['max_abs_cos_median'] > best[cell['c']]['max_abs_cos_median']: best[cell['c']] = cell
    res['best_per_child_layer'] = [{k2: best[c][k2] for k2 in ('c', 'p', 'max_abs_cos_median', 'null_median', 'null_max', 'same_index_frac')} for c in sorted(best)]
    return res

UNITS = [
    ('Yi', lambda: compare('Yi-6B', 'Yi-9B', unrel_parents=['Mistral-7B-v0.1'])),
    ('Falcon3', lambda: compare('Falcon3-7B-Base', 'Falcon3-10B-Base', unrel_parents=['Mistral-7B-v0.1'])),  # Mistral: inny d (4096), obcięty do 3072 -> tło SŁABE
    ('SOLAR', lambda: compare('Mistral-7B-v0.1', 'SOLAR-10.7B-v1.0', unrel_parents=['Yi-6B'])),
    ('Falcon3_perm', falcon_perm),
    ('Qwen35_9B_27B', lambda: compare('Qwen3.5-9B', 'Qwen3.5-27B', unrel_parents=['Mistral-7B-v0.1'], unrel_children=['Qwen3-32B'])),
]
# Qwen2.5 14B->32B i Qwen3 14B->32B: wag 14B (ani Qwen2.5-32B) brak na dysku (HF cache ma tylko config) -> nieprzeliczalne bez pobrania.

def main(units=UNITS):
    OUT.mkdir(exist_ok=True); N = len(units); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for i, (name, fn) in enumerate(units, 1):
        f = OUT / f'{name}.json'
        if f.exists(): print(f'mapsrev unit {i}/{N} {name} skip (gotowe)', flush=True); continue
        t = time.time(); ram_wait(); r = fn(); r['seconds'] = round(time.time() - t, 1)
        r['peak_rss_gib'] = round(psutil.Process().memory_info().peak_wset / 2**30, 3) if hasattr(psutil.Process().memory_info(), 'peak_wset') else None
        tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(r, indent=1), encoding='utf-8'); os.replace(tmp, f)
        print(f'mapsrev unit {i}/{N} {name} done {r["seconds"]}s {json.dumps(r.get("summary", {}))}', flush=True)
    write_result()

def write_result():
    L = ['# Wynik niezależnego przeliczenia map (recompute_maps.py)', '']
    for f in sorted(OUT.glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8')); L.append(f'## {f.stem}')
        if 'segments_thr020' in r:
            L += [f'- {s}' for s in r['segments_thr020']]; L.append(f'- summary: {json.dumps(r["summary"])}')
            L.append(f'- best_p per child layer: {[x["best_p"] for x in r["layers"]]}')
            L.append(f'- gate per child layer: {[x["gate"] for x in r["layers"]]}')
        if 'best_per_child_layer' in r:
            L += [f'- c{x["c"]}: best p{x["p"]} med {x["max_abs_cos_median"]} (null med {x["null_median"]}, max {x["null_max"]}) same_idx {x["same_index_frac"]}' for x in r['best_per_child_layer']]
        L.append('')
    (OUT / 'RESULT.md').write_text('\n'.join(L), encoding='utf-8')

def selftest():
    """Mini-modele: rodzic 6 warstw, dziecko 9: 0-3<-0-3, 4-6<-1-3 (+szum), 7-8 nowe losowe; niespokrewniony 6 warstw."""
    from safetensors.torch import save_file
    global M, OUT, R
    tmp = Path(tempfile.mkdtemp(prefix='mapsrev_st_')); M = tmp; OUT = tmp / 'out'; R = 32
    g = torch.Generator().manual_seed(0); W, d = 96, 48
    par = [(torch.randn(W, d, generator=g), torch.randn(W, d, generator=g)) for _ in range(6)]
    def save(name, layers, dtype):
        (tmp / name).mkdir(); sd = {}
        for l, (a, b) in enumerate(layers):
            sd[f'model.layers.{l}.mlp.gate_proj.weight'] = a.to(dtype).contiguous(); sd[f'model.layers.{l}.mlp.up_proj.weight'] = b.to(dtype).contiguous()
        save_file(sd, str(tmp / name / 'model.safetensors'))
    nz = lambda t, s: t + s * torch.randn(t.shape, generator=g)
    ch = [(nz(a, .3), nz(b, .3)) for a, b in par[:4]] + [(nz(a, .8), nz(b, .8)) for a, b in par[1:4]] + [(torch.randn(W, d, generator=g), torch.randn(W, d, generator=g)) for _ in range(2)]
    save('P', par, torch.bfloat16); save('C', ch, torch.float16); save('U', [(torch.randn(W, d, generator=g), torch.randn(W, d, generator=g)) for _ in range(6)], torch.bfloat16)
    # wersja permutacyjna: dziecko z permutowanymi wierszami
    pi = torch.randperm(W, generator=g); save('Cp', [(a[pi], b[pi]) for a, b in ch], torch.bfloat16)
    r = compare('P', 'C', unrel_parents=['U'], unrel_children=['U'])
    exp = [0, 1, 2, 3, 1, 2, 3, None, None]; got = [x['best_p'] if x['gate'] >= .2 else None for x in r['layers']]
    assert got == exp, (got, exp); assert r['summary']['max_unrelated'] < .2, r['summary']
    fp = falcon_perm('P', 'Cp', k=16); bp = [(x['p'], x['max_abs_cos_median'] > .5) for x in fp['best_per_child_layer']]
    assert [p for p, ok in bp[:7]] == [0, 1, 2, 3, 1, 2, 3] and all(ok for _, ok in bp[:7]) and not any(ok for _, ok in bp[7:]), bp
    print('SELFTEST OK', got, r['segments_thr020'], 'peak_rss_gib', round(psutil.Process().memory_info().peak_wset / 2**30, 3))

if __name__ == '__main__':
    selftest() if os.environ.get('SELFTEST') == '1' else main()
