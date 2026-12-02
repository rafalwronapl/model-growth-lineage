"""nommap_e3 (25.11): odczyt wag BEZ mmap dla LINEAGE v5 E3 (Yi-6B/Yi-9B), włączany WYŁĄCZNIE flagą ATLAS_WEIGHTS_NOMMAP=1.
Powód: E3 pilot 24.11 14:08 rc 0xC0000005 (natywny odczyt zmapowanego safetensors pod presją pamięci, jak Mistral 24.11).
Pliki decomp_pron.py / decomp_pron_llama.py / stream_atlas_llama.py / stream_redundancy.py NIE są zmieniane (sha zamrożone w E0/OLMo);
install() podmienia w ich przestrzeniach nazw: Weights -> atlas.weights_nommap.WeightsNoMmap oraz decomp_pron.safe_open -> czytnik
wierszy bez mmap (Stream.rows: h.get_slice(key)[t:t+1]). Te same bajty, ten sam dtype -> bitowo te same tensory (test:
analysis/lineage_v5_20261121/nommap_equiv/). Bez flagi: brak zmian. Patrz docs/ANEKS_NOMMAP_E3_20261125.md."""
import os
import torch
from atlas.weights_nommap import WeightsNoMmap, DT

_W = {}


class _Slice:
    def __init__(s, f, key, meta):
        s.f, s.key = f, key; s.base, s.v = meta
    def __getitem__(s, sl):
        assert isinstance(sl, slice) and sl.step in (None, 1), sl
        shp = s.v['shape']; dt = DT[s.v['dtype']]; esz = torch.empty(0, dtype=dt).element_size()
        row = esz
        for d in shp[1:]: row *= d
        a0 = s.v['data_offsets'][0]; lo, hi, _ = sl.indices(shp[0]); n = max(0, hi - lo)
        buf = bytearray(n * row)
        if n:
            with open(s.f, 'rb', buffering=0) as fh:
                fh.seek(s.base + a0 + lo * row); mv = memoryview(buf); got = 0
                while got < len(buf):
                    r = fh.readinto(mv[got:])
                    if not r: raise IOError(f'short read {s.key}')
                    got += r
        t = torch.frombuffer(buf, dtype=torch.uint8) if n else torch.empty(0, dtype=torch.uint8)
        return t.view(dt).reshape([n] + list(shp[1:]))


class _Handle:
    def __init__(s, f): s.f = str(f); s.W = _hdr(f)
    def __enter__(s): return s
    def __exit__(s, *a): return False
    def keys(s): return [k for k, f in s.W.keys.items() if str(f) == s.f]
    def get_slice(s, k): return _Slice(s.f, k, s.W.meta[k])
    def get_tensor(s, k): return _Slice(s.f, k, s.W.meta[k])[:] if s.W.meta[k][1]['shape'] else s.W.get(k).to(DT[s.W.meta[k][1]['dtype']])


def _hdr(f):
    from pathlib import Path
    d = str(Path(f).parent)
    if d not in _W: _W[d] = WeightsNoMmap(d)
    return _W[d]


def safe_open_nommap(f, framework='pt', device='cpu'):
    assert framework == 'pt' and device == 'cpu', (framework, device)
    return _Handle(f)


def install(force=False):
    """Podmienia czytniki wag w modułach E3. Zwraca True, gdy podmiana nastąpiła."""
    if not (force or os.environ.get('ATLAS_WEIGHTS_NOMMAP') == '1'): return False
    from atlas import decomp_pron as DP, decomp_pron_llama as DL, stream_atlas_llama as SAL
    DP.Weights = WeightsNoMmap; DL.Weights = WeightsNoMmap; SAL.Weights = WeightsNoMmap; DP.safe_open = safe_open_nommap
    return True
