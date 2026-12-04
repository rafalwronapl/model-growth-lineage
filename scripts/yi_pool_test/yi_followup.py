"""LINEAGE / Yi — dalsze testy po uwagach external reviewer (PROTOKOL_YI_DALSZE_TESTY.md, decyzja C 03.12.2026).

Test 1: bezpośredni zapis zmian aktywacji. W tym samym przejściu zapisuje osobno act_arm - act_clean (RAW),
        q @ W oraz ich iloczyn (profil ważony jak w archiwum) dla ablacji i pięciu zaburzeń dopasowanych
        w normie i zapisie bezpośrednim. Pilot: jedna jednostka FIT (L24N2454, 8 bloków FIT) w Yi-6B i Yi-9B,
        porównanie z archiwum. Potem odtworzenie 12 znanych źródeł (panel obejrzany: tylko walidacja pomiaru).
Test 2: większe pule prawdziwych neuronów dopasowanych znakiem i wielkością zapisu bezpośredniego (FIT),
        zamrożenie progów/pul po pilocie FIT, świeże prompty TEST, ranga kopii vs dopasowane perturbacje.

Tryby (jeden na wywołanie):
  --env-check        wersje, urządzenie (bez zmiennych środowiskowych, bez poświadczeń)
  --check-prompts    lokalnie, tylko tokenizery: buduje i sprawdza świeże panele TEST -> test_panels_fresh.json
  --build-ref        lokalnie, bez modelu: kompaktowa referencja archiwum -> archive_ref/ (do wysłania na pod)
  --verify-models    SHA-256 wszystkich plików obu modeli wobec manifestu archiwum (admission_v1/external_models.json)
  --pilot            jednostka FIT w obu modelach + kontrole + czasy (PILOT_RESULT.json, warunek dalszych etapów)
  --reproduce12      12 znanych źródeł, zapis RAW per blok; analiza i porównanie z 10/12 (REPRODUCE_RESULT.json)
  --fit-pools        zapis bezpośredni wszystkich neuronów trzech głębokości na FIT, propozycje pul (FIT_RESULT.json)
  --freeze-pools     deterministyczne pule z wybranymi progami -> POOLS_FROZEN.json + .sha256 (potem commit+tag)
  --test             ZABLOKOWANY bez zamrożonego POOLS_FROZEN.json; pomiar TEST i analiza (TEST_RESULT.json)
  --compare-archive  lokalnie po pobraniu: RAW vs rekonstrukcja archiwalna na niemaskowanych współrzędnych
  --make-bundle      lokalnie: paczka plików dla poda (kod + prompty + archive_ref) z manifestem SHA-256

Archiwalny kod jest importowany (nie kopiowany, nie edytowany): atlas.decomp_pron(_llama) (strumień warstw),
run_p4.step_last_parts / readout / nm_module, p4_panel_analysis (matrix/hits/update_geometry),
p4_replikacja_rank.summarize. Zapis po każdej jednostce (atomowo), wznawianie, log i/N, %, ETA.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path

# Determinizm CUDA musi być ustawiony przed inicjalizacją CUDA (import torch jest leniwy).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
KB = LAB / "analysis" / "kolejne_B_LINEAGE_20261202"
P4DIR = KB / "P4_SENTIMENT_DIRECT_V1"
MEDDIR = KB / "P4_mediatory_yi"
LIN = LAB / "analysis" / "lineage_v5_20261121"
for _p in (LAB, LIN, LIN / "synth_writedir_a3", MEDDIR, P4DIR, KB):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CODE_VERSION = "yi_followup_v1_20261203"
PARENT, CHILD = "Yi-6B", "Yi-9B"
HF_REPO = {PARENT: "01-ai/Yi-6B", CHILD: "01-ai/Yi-9B"}
REVISIONS = {PARENT: "80080be87ec5a0103f643195f2d9003b8068941b", CHILD: "7b7ca5cf23753f488859321e2439dc4bcbc0eca0"}
ROLE_MODEL = {"parent": PARENT, "child": CHILD}
SHIFT = 16
DEPTHS = (24, 25, 26)
CHUNK_ROWS = 16                      # 8 bloków (pos+neg) na partię, jak archiwum
N_CHUNKS = 4
THRESHOLDS = (1e-5, 1e-4, 1e-3)      # maski małej projekcji jak raw_profiles.py
PILOT_SOURCE = "L24N2454"

# Ramiona (obie role): 0 sham, 1 ablacja, 2..6 pięć zaburzeń dopasowanych, 7 zerowa interwencja, 8 połowa ablacji.
SHAM, ABL, ZERO, HALF = 0, 1, 7, 8
PERT = (2, 3, 4, 5, 6)
N_ARMS = 9
PROFILE_ARMS = (1, 2, 3, 4, 5, 6)    # kolejność profili jak archiwum: ablacja, potem 5 zaburzeń
ARCH_MARGIN_COLS = {"parent": [0, 1, 2, 3, 4, 5, 6], "child": [0, 1, 16, 17, 18, 19, 20]}

TOLS = {
    "fp32": dict(kv=2e-3, margin_abs=1e-4, margin_rel=1e-5, zero=1e-6,
                 arch_margin_abs=1e-3, arch_margin_rel=1e-4, arch_prod_rel=1e-3, arch_input_rel=1e-4, sim_abs=1e-3),
    "bf16": dict(kv=5e-2, margin_abs=5e-2, margin_rel=1e-2, zero=1e-3,
                 arch_margin_abs=1e-1, arch_margin_rel=1e-2, arch_prod_rel=5e-2, arch_input_rel=5e-2, sim_abs=5e-2),
}


class StopRun(Exception):
    pass


class CheckFailed(Exception):
    pass


# ------------------------------------------------------------------ narzędzia
def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def _jdef(x):
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def jdump(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_jdef) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, default=_jdef).encode()).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def savez_atomic(path, meta, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta, default=_jdef)), **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_meta(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta"]))


class Log:
    def __init__(self, out):
        self.f = Path(out) / "log.txt"
        self.f.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a):
        s = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True)
        with open(self.f, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


class Progress:
    """Log i/N, %, ETA po każdej jednostce (pominięte jednostki nie wchodzą do średniego czasu)."""

    def __init__(self, log, total, label):
        self.log, self.total, self.label = log, total, label
        self.done = 0
        self.secs = []
        self.t0 = time.monotonic()

    def tick(self, what, seconds=None):
        self.done += 1
        if seconds is not None:
            self.secs.append(seconds)
        rem = self.total - self.done
        eta = (sum(self.secs) / len(self.secs) * rem) if self.secs else float("nan")
        self.log(f"[{self.label}] {self.done}/{self.total} ({100 * self.done / max(self.total, 1):.1f}%) "
                 f"ETA {eta / 60:.1f} min | {what}" + ("" if seconds is None else f" | {seconds:.2f}s")
                 + (" (pominięte: gotowe)" if seconds is None else ""))


def norm_block(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().replace("-", " ").split())


def parse_addr(a):
    l, n = a[1:].split("N")
    return int(l), int(n)


# ------------------------------------------------------------------ torch / urządzenie
def torch_setup(device, threads=None, deterministic=True):
    import torch
    if threads:
        torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise CheckFailed("Wybrano cuda, ale CUDA niedostępna")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        except AttributeError:
            pass
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return device


def env_record(device, dtype):
    import torch
    import transformers
    import safetensors
    rec = dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
               numpy=np.__version__, safetensors=safetensors.__version__, device=device, dtype=dtype,
               cuda=torch.version.cuda, deterministic=torch.are_deterministic_algorithms_enabled(),
               tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32), code=CODE_VERSION)
    if device.startswith("cuda"):
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_mem_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    return rec


def arch():
    """Leniwy import archiwalnych modułów (nie są kopiowane ani edytowane)."""
    import run_p4 as AR                        # step_last_parts, readout, nm_module, TOL
    from atlas import decomp_pron as DP
    from atlas import decomp_pron_llama as DL
    import p4_panel_analysis as AN             # vector, matrix, hits, update_geometry
    import p4_replikacja_rank as RK            # summarize (4x4 x 3 głębokości)
    return AR, DP, DL, AN, RK


def make_stream(model_dir, device, dtype, cache_from=None):
    """Archiwalny strumień warstw (StreamL dla Llama/Yi, DP.Stream dla Qwen2) przeniesiony na urządzenie.
    Obliczenia identyczne z archiwum; różnice: tensory na `device`, dtype obliczeń, opcjonalna pamięć podręczna
    warstw >= cache_from na urządzeniu (bez ponownego czytania safetensors przy każdym źródle)."""
    import torch
    from transformers import AutoConfig
    AR, DP, DL, _, _ = arch()
    mt = AutoConfig.from_pretrained(model_dir).model_type
    base = DL.StreamL if mt in ("llama", "mistral") else DP.Stream
    cd = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]

    class DevStream(base):
        def __init__(s):
            base.__init__(s, model_dir)
            s.dev = torch.device(device)
            s.cdtype = cd
            s.layer.to(device=s.dev, dtype=cd)
            s.g = s.g.to(s.dev)             # fp32: odczyt i margines zawsze w fp32
            s.cache_from = cache_from
            s.lcache = {}
            s.down_cpu = {}

        def cossin(s, T):
            if T not in s.cs:
                c, si = s.rot(torch.zeros(1, 1, s.d), torch.arange(T)[None])
                s.cs[T] = (c[0].to(s.dev, cd), si[0].to(s.dev, cd))
            return s.cs[T]

        def rows(s, key, ids):
            return base.rows(s, key, ids).to(s.dev)

        def load(s, l):
            if l in s.lcache:
                sd = s.layer.state_dict()
                for k, t in s.lcache[l].items():
                    sd[k].copy_(t)
                s.cur = l
                return
            base.load(s, l)
            if s.cache_from is not None and l >= s.cache_from:
                s.lcache[l] = {k: v.detach().clone() for k, v in s.layer.state_dict().items()}

        def down_col(s, l, n):
            if l not in s.down_cpu:
                s.down_cpu[l] = s.W.get(f"model.layers.{l}.mlp.down_proj.weight")
            return s.down_cpu[l][:, n].clone()

    return DevStream()


def margin32(S, h, du):
    """= DP.Stream.margin (bez zamrożonego mianownika), zawsze w fp32."""
    import torch
    h = h.float()
    return ((S.g * h) * du).sum(-1) * torch.rsqrt(h.pow(2).mean(-1) + S.eps)


def base_pass_dev(S, rows, tlayers):
    """Odpowiednik atlas.decomp_pron.base_pass (n_ctrl=0) z tensorami na urządzeniu S.dev.
    Zapisuje hin (l >= L0), K/V (l > L0), aktywacje przed down_proj na tlayers, hfin, du, margin_base, var_fin."""
    import torch
    dev, cd = S.dev, S.cdtype
    L0 = min(tlayers)
    P = len(rows)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(len(r["ids"]), []).append(i)
    H = {T: S.embed(torch.tensor([rows[i]["ids"] for i in idx])).to(cd) for T, idx in by.items()}
    C = dict(L0=L0, by=by, kv={}, hin={}, act={})
    t0 = time.monotonic()
    with torch.inference_mode():
        for l in range(S.L):
            S.load(l)
            S.want = l in tlayers
            S.wantkv = l > L0
            acts = {}
            if l >= L0:
                C["hin"][l] = torch.zeros(P, S.d, device=dev, dtype=cd)
            for T, idx in by.items():
                it = torch.tensor(idx, device=dev)
                if l >= L0:
                    C["hin"][l][it] = H[T][:, -1]
                if l > L0:
                    S.kv = [None, None]
                H[T] = S.step_full(H[T])
                if l > L0:
                    C["kv"].setdefault(l, {})[T] = (S.kv[0], S.kv[1])
                    S.kv = None
                if S.want:
                    acts[T] = S.cap
            S.want = False
            S.wantkv = False
            if l in tlayers:
                A = torch.zeros(P, S.ff, device=dev, dtype=cd)
                for T, idx in by.items():
                    A[torch.tensor(idx, device=dev)] = acts[T]
                C["act"][l] = A
        hf = torch.zeros(P, S.d, device=dev, dtype=cd)
        for T, idx in by.items():
            hf[torch.tensor(idx, device=dev)] = H[T][:, -1]
        du = S.rows(S.hkey, [r["pos_id"] for r in rows]) - S.rows(S.hkey, [r["neg_id"] for r in rows])
        C["hfin"] = hf
        C["du"] = du.float()
        C["margin_base"] = margin32(S, hf, C["du"])
        C["var_fin"] = hf.float().pow(2).mean(-1)
    C["seconds"] = time.monotonic() - t0
    return C


def _to(obj, dev):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: _to(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], torch.Tensor):
        return type(obj)(_to(v, dev) for v in obj)
    return obj


def get_base(S, rows, tlayers, cache_file, key, log):
    """Baza z pamięci podręcznej na dysku (klucz: wiersze, warstwy, model, dtype, kod) albo nowe przejście."""
    import torch
    cache_file = Path(cache_file)
    if cache_file.exists():
        C = torch.load(cache_file, weights_only=False)
        if C.get("key") == key:
            return _to(C, S.dev), 0.0
        raise CheckFailed(f"Nieaktualna baza w pamięci podręcznej: {cache_file}")
    C = base_pass_dev(S, rows, tlayers)
    if not all(bool(torch.isfinite(C[k]).all()) for k in ("hfin", "margin_base")):
        raise CheckFailed("Nieskończone wartości w bazie")
    C["key"] = key
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.name + ".tmp")
    torch.save(_to(C, "cpu"), tmp)
    os.replace(tmp, cache_file)
    log(f"baza {cache_file.name}: {len(rows)} wierszy, {C['seconds']:.1f}s")
    return C, C["seconds"]


_CODE_ID = None


def code_id():
    """SHA-256 kodu workera i importowanych modułów archiwalnych (tożsamość kodu w kluczach baz i jednostek)."""
    global _CODE_ID
    if _CODE_ID is None:
        _CODE_ID = sha_obj({f: sha_file(LAB / f) for f in BUNDLE_CODE if (LAB / f).exists() and not f.endswith("test_yi_followup.py")})
    return _CODE_ID


def base_key(rows, tlayers, extra):
    return sha_obj(dict(rows=rows_key(rows), tlayers=sorted(tlayers), extra=extra, code=CODE_VERSION, code_id=code_id()))


def readout_q(S, C, index):
    AR = arch()[0]
    return AR.readout(S, C, index).float()


# ------------------------------------------------------------------ jedna jednostka (źródło x partia x rola)
def measure_unit(S, C, rows, src_layer, q, delta, ghosts, record, tol, require_nonzero=True):
    """Ablacja (delta), 5 zaburzeń (ghosts), zerowa interwencja i połowa ablacji wstrzyknięte na wyjściu warstwy
    src_layer (ostatni token), strumieniowane przez src_layer+1..L-1 razem z ramieniem sham.
    Na każdej warstwie i bloku zapisuje w tym samym przejściu: RAW = act_arm - act_sham (wejście down_proj,
    natywna współrzędna SwiGLU), qW = q @ W_down (1 wiersz FP32 jak archiwum) i iloczyn RAW * qW.
    record='raw': tablice per blok; record='sums': sumy po blokach (float64). Zwraca słownik tablic + kontrole."""
    import torch
    AR = arch()[0]
    dev, cd = S.dev, S.cdtype
    neg = [i for i, r in enumerate(rows) if r["cls"] == "neg"]
    n = len(neg)
    index = torch.tensor(neg, device=dev)
    q = q.to(dev).float()
    delta = delta.to(dev).float()
    ghosts = [g.to(dev).float() for g in ghosts]
    if len(ghosts) != 5 or q.shape != (n, S.d) or delta.shape != (n, S.d):
        raise CheckFailed("Zły kształt wejść jednostki")
    inj = torch.zeros(N_ARMS, n, S.d, device=dev)
    inj[ABL] = delta
    for j, g in enumerate(ghosts):
        inj[PERT[j]] = g
    inj[ZERO] = 0.0 * delta                 # ta sama ścieżka kodu co interwencja, wartość zero
    inj[HALF] = 0.5 * delta
    direct = (inj * q[None]).sum(-1).T.double().cpu().numpy()       # (n, N_ARMS) zapis bezpośredni q . delta
    layers = list(range(src_layer + 1, S.L))
    nL = len(layers)
    state = C["hin"][src_layer + 1][index].float().unsqueeze(1).repeat(1, N_ARMS, 1) + inj.transpose(0, 1)
    out = {}
    if record == "raw":
        raw = np.zeros((n, 6, nL, S.ff), np.float32)
        prod = np.zeros((n, 6, nL, S.ff), np.float32)
        qw = np.zeros((n, nL, S.ff), np.float32)
        masked = {t: np.zeros((6, nL, S.ff), np.float64) for t in THRESHOLDS}
    raw_sum = np.zeros((6, nL, S.ff), np.float64)
    prod_sum = np.zeros((6, nL, S.ff), np.float64)
    chk = dict(kv_max_rel=0.0, zero_max_abs=0.0, zero_exact=True, first_layer_ablation_max_abs=0.0,
               first_layer_half_ratio=[], first_layer_half_differs=True, act_scale=0.0)
    with torch.inference_mode():
        for li, layer in enumerate(layers):
            S.load(layer)
            w = S.layer.mlp.down_proj.weight
            if S.layer.mlp.down_proj.bias is not None:
                raise CheckFailed("Oczekiwano liniowego down_proj bez biasu")
            for b, i in enumerate(neg):
                T = len(rows[i]["ids"])
                j = C["by"][T].index(i)
                k, v = C["kv"][layer][T]
                y, _, _, _, act = AR.step_last_parts(S, state[b].to(cd), k[j:j + 1].repeat(N_ARMS, 1, 1),
                                                     v[j:j + 1].repeat(N_ARMS, 1, 1), T)
                act = act.float()
                qwb = (q[b:b + 1].to(cd) @ w).float()[0]
                ad = act[list(PROFILE_ARMS)] - act[SHAM]
                pr = ad * qwb
                z = (act[ZERO] - act[SHAM]).abs().max().item()
                chk["zero_max_abs"] = max(chk["zero_max_abs"], z)
                chk["zero_exact"] &= (z == 0.0)
                chk["act_scale"] = max(chk["act_scale"], act[SHAM].abs().max().item())
                if li == 0:
                    a1 = ad[0].abs().max().item()
                    hd = act[HALF] - act[SHAM]
                    chk["first_layer_ablation_max_abs"] = max(chk["first_layer_ablation_max_abs"], a1)
                    chk["first_layer_half_ratio"].append(float(hd.norm() / ad[0].norm().clamp_min(1e-30)))
                    chk["first_layer_half_differs"] &= bool((hd - ad[0]).abs().max().item() > 0)
                adn = ad.cpu().numpy()
                prn = pr.cpu().numpy()
                raw_sum[:, li] += adn
                prod_sum[:, li] += prn
                if record == "raw":
                    raw[b, :, li] = adn
                    prod[b, :, li] = prn
                    qwn = qwb.cpu().numpy()
                    qw[b, li] = qwn
                    for t in THRESHOLDS:
                        keep = np.abs(qwn) > t * np.abs(qwn).max()
                        masked[t][:, li] += np.where(keep[None], adn, 0.0)
                state[b] = y.float()
            ref = (C["hin"][layer + 1] if layer + 1 < S.L else C["hfin"])[index].float()
            if not bool(torch.isfinite(state).all()):
                raise CheckFailed(f"Nieskończony stan na warstwie {layer}")
            rel = ((state[:, SHAM] - ref).abs().max() / (1 + ref.abs().max())).item()
            chk["kv_max_rel"] = max(chk["kv_max_rel"], rel)
            if rel > tol["kv"]:
                raise CheckFailed(f"Ścieżka sham różni się od bazy na warstwie {layer}: {rel:.3e}")
        margins = torch.stack([margin32(S, state[b], C["du"][i].repeat(N_ARMS, 1)) for b, i in enumerate(neg)])
    margins = margins.double().cpu().numpy()
    base_m = C["margin_base"][index].double().cpu().numpy()
    if not (np.isfinite(margins).all() and np.isfinite(raw_sum).all() and np.isfinite(prod_sum).all()):
        raise CheckFailed("Nieskończone marginesy lub profile")
    # --- kontrole twarde
    parity = np.abs(margins[:, SHAM] - base_m)
    chk["margin_parity_max_abs"] = float(parity.max())
    if np.any(parity > tol["margin_abs"] + tol["margin_rel"] * np.abs(base_m)):
        raise CheckFailed(f"Margines sham != baza: {parity.max():.3e}")
    chk["zero_margin_max_abs"] = float(np.abs(margins[:, ZERO] - margins[:, SHAM]).max())
    zlim = tol["zero"] * (1 + chk["act_scale"])
    if chk["zero_max_abs"] > zlim or chk["zero_margin_max_abs"] > tol["margin_abs"]:
        raise CheckFailed(f"Zerowa interwencja daje niezerową odpowiedź: {chk['zero_max_abs']:.3e}")
    chk["ablation_margin_max_abs_change"] = float(np.abs(margins[:, ABL] - margins[:, SHAM]).max())
    # czułość: odpowiedź na ablację ponad szum numeryczny zmierzony ramieniem zerowej interwencji
    nonzero = (chk["first_layer_ablation_max_abs"] > max(1e-12, 10 * chk["zero_max_abs"])
               and chk["ablation_margin_max_abs_change"] > 10 * chk["zero_margin_max_abs"]
               and chk["first_layer_half_differs"])
    chk["nonzero_response"] = bool(nonzero)
    if not nonzero and require_nonzero:
        raise CheckFailed("Brak niezerowej odpowiedzi na ablację (kontrola czułości)")
    chk["first_layer_half_ratio_median"] = float(np.median(chk["first_layer_half_ratio"]))
    chk["first_layer_half_ratio"] = [float(x) for x in chk["first_layer_half_ratio"]]
    out.update(direct=direct, margins=margins, base_margin=base_m, raw_sum=raw_sum, prod_sum=prod_sum,
               blocks=np.array([rows[i]["block"] for i in neg]), layers=np.array(layers))
    if record == "raw":
        out.update(raw=raw, prod=prod, qw=qw, **{f"masked_{t:g}": masked[t] for t in THRESHOLDS})
    return out, chk


def ghosts_new(q, delta, key, AN):
    """Pięć zaburzeń dopasowanych w normie i zapisie bezpośrednim (archiwalna konstrukcja NM), audyt geometrii."""
    AR = arch()[0]
    q, delta = q.cpu().float(), delta.cpu().float()
    g = AR.nm_module().make_norm_a_matched_deltas((delta * q).sum(1), delta.norm(dim=1), q, key, n_draws=5)
    audit = [0, 0.0, 0.0]
    gs = np.stack([x.numpy() for x in g])
    for i in range(q.shape[0]):
        AN.update_geometry(audit, delta[i].numpy(), gs[:, i], q[i].numpy())
    return g, dict(count=audit[0], max_abs_norm_error=audit[1], max_abs_direct_error=audit[2])


# ------------------------------------------------------------------ dane wejściowe
def model_dirs(args):
    root = Path(args.models_root)
    return {r: root / m for r, m in ROLE_MODEL.items()}


def rows_key(rows):
    return sha_obj([(r["text"], r["ids"], r["pos_id"], r["neg_id"], r["cls"], r["block"]) for r in rows])


def chunks_of(rows, n_chunks):
    if len(rows) != n_chunks * CHUNK_ROWS:
        raise CheckFailed(f"Panel: oczekiwano {n_chunks * CHUNK_ROWS} wierszy, jest {len(rows)}")
    out = [rows[c * CHUNK_ROWS:(c + 1) * CHUNK_ROWS] for c in range(n_chunks)]
    for ch in out:
        if [r["cls"] for r in ch] != ["pos", "neg"] * (CHUNK_ROWS // 2) or any(
                a["block"] != b["block"] for a, b in zip(ch[::2], ch[1::2])):
            raise CheckFailed("Zły układ par pos/neg w partii")
    return out


def check_tokenization(tok_dir, rows):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    for r in rows:
        if tok(r["text"], add_special_tokens=False)["input_ids"] != r["ids"]:
            raise CheckFailed(f"Tokenizacja różni się od zamrożonej: {r['text']}")


def ref_dir(args):
    return Path(args.ref) if args.ref else HERE / "archive_ref"


def verified_models(args):
    f = Path(args.out) / "models_verified.json"
    if not f.exists():
        raise CheckFailed("Brak models_verified.json: najpierw --verify-models")
    rec = jload(f)
    if rec.get("status") != "PASS":
        raise CheckFailed("Weryfikacja modeli nie przeszła")
    for role, d in model_dirs(args).items():
        for name, info in rec["models"][ROLE_MODEL[role]]["files"].items():
            st = (d / name).stat()
            if st.st_size != info["size"] or st.st_mtime_ns != info["mtime_ns"]:
                raise CheckFailed(f"Plik modelu zmieniony po weryfikacji: {d / name}")
    return rec


def require_pass(path, what):
    if not Path(path).exists() or jload(path).get("status") != "PASS":
        raise CheckFailed(f"Wymagany PASS: {what} ({path})")


# ------------------------------------------------------------------ --env-check / --verify-models
def stage_env(args):
    device = torch_setup(args.device, args.threads)
    rec = env_record(device, args.dtype)
    print(json.dumps(rec, indent=1))
    jdump(Path(args.out) / "env.json", rec)


def stage_verify_models(args):
    log = Log(args.out)
    manifest = jload(ref_dir(args) / "external_models.json")
    out = dict(time=now(), revisions=REVISIONS, hf_repo=HF_REPO, models={})
    ok = True
    for role, d in model_dirs(args).items():
        m = ROLE_MODEL[role]
        files = {}
        present = {p.name for p in d.iterdir() if p.is_file()}
        extra = sorted(present - set(manifest[m]))
        for name, want in manifest[m].items():
            p = d / name
            if not p.exists():
                ok = False
                files[name] = dict(missing=True)
                log(f"BRAK {m}/{name}")
                continue
            got = sha_file(p)
            st = p.stat()
            files[name] = dict(sha256=got, ok=got == want, size=st.st_size, mtime_ns=st.st_mtime_ns)
            ok &= got == want
            log(f"{m}/{name}: {'OK' if got == want else 'NIEZGODNE'}")
        if any(x.endswith(".safetensors") for x in extra):
            ok = False
        out["models"][m] = dict(dir=str(d), files=files, extra_files=extra)
    out["status"] = "PASS" if ok else "FAIL"
    jdump(Path(args.out) / "models_verified.json", out)
    log("weryfikacja modeli:", out["status"])
    if not ok:
        raise CheckFailed("Pliki modeli niezgodne z manifestem archiwum")


# ------------------------------------------------------------------ --build-ref (lokalnie, bez modelu)
def stage_build_ref(args):
    """Kompaktowa referencja z archiwum P4 (tylko odczyt plików; bez modelu). Wiąże każdy odczytany plik SHA-256."""
    dst = ref_dir(args)
    dst.mkdir(parents=True, exist_ok=True)
    read = {}

    def rd(p):
        read[str(Path(p).relative_to(LAB)).replace("\\", "/")] = sha_file(p)
        return p

    def lj(p):
        return jload(rd(p))

    fixed = lj(P4DIR / "fixed_interventions.json")
    cells = {c["source"]: c for c in fixed["cells"]}
    # pilot: jednostka FIT L24N2454 (8 bloków historycznego FIT) w obu rolach
    pil = {}
    for role in ("parent", "child"):
        u = P4DIR / "cost_fit_eight" / role / PILOT_SOURCE
        ident = lj(P4DIR / "cost_fit_eight" / role / "identity.json")
        res = lj(u / "result.json")
        with np.load(rd(u / "source.npz"), allow_pickle=False) as z:
            src = {k: z[k] for k in ("q", "delta", "ghosts", "blocks")}
        l0 = cells[PILOT_SOURCE][role + "_layer"]
        L = 32 if role == "parent" else 48
        prof = []
        for layer in range(l0 + 1, L):
            with np.load(rd(u / f"L{layer}.npz"), allow_pickle=False) as z:
                prof.append(np.stack([z[f"b{i}_source_profile"] for i in range(8)]))
        bm = lj(P4DIR / ("strong_fit_all_arms_v2" if role == "parent" else "child_fit_one_block") / "result.json")
        pil[role] = dict(rows=ident["rows"], margins=res["margins"], blocks=res["blocks"],
                         bookmobile_margins=bm["margins"], bookmobile_arm_order=bm["arm_order"])
        np.savez(dst / f"pilot_{role}.npz", prod=np.stack(prof, axis=2), **src)   # prod: (8, 6, nL, ff)
    jdump(dst / "pilot_ref.json", dict(source=PILOT_SOURCE, cell=cells[PILOT_SOURCE], roles=pil))
    # 12 źródeł: wejścia jednostek (q, delta, ghosts) per partia, sumy profilu ważonego, zapis bezpośredni, marginesy
    pro = P4DIR / "prospective"
    result = lj(pro / "result.json")
    order = result["source_order"]
    rows = {r: lj(pro / r / "identity.json")["rows"] for r in ("parent", "child")}
    for role in ("parent", "child"):
        shift = 0 if role == "parent" else SHIFT
        for s in order:
            cell = cells[s]
            q, de, gh, bl, margins, sums = [], [], [], [], [], None
            layers = list(range(cell["parent_layer"] + 1, 32))
            for chunk in range(N_CHUNKS):
                f = pro / role / f"chunk_{chunk}" / s
                res = lj(f / "result.json")
                with np.load(rd(f / "source.npz"), allow_pickle=False) as z:
                    q.append(z["q"]); de.append(z["delta"]); gh.append(z["ghosts"]); bl.extend(z["blocks"].tolist())
                    if z["blocks"].tolist() != res["blocks"]:
                        raise CheckFailed("Bloki archiwum niespójne")
                margins.extend(res["margins"])
                per = []
                for l in layers:
                    with np.load(rd(f / f"L{l + shift}.npz"), allow_pickle=False) as z:
                        per.append(np.stack([z[f"b{i}_source_profile"] for i in range(8)]).sum(0, dtype=np.float64))
                cs = np.concatenate(per, axis=1)
                sums = cs if sums is None else sums + cs
            q, de, gh = np.stack(q), np.stack(de), np.stack(gh)
            dire = np.concatenate([np.column_stack(((qq * dd).sum(1), (qq[None] * gg).sum(2).T))
                                   for qq, dd, gg in zip(q, de, gh)]).astype(np.float64)
            np.savez(dst / f"repro_{role}_{s}.npz", q=q, delta=de, ghosts=gh, blocks=np.array(bl), sums=sums,
                     direct=dire, margins=np.asarray(margins, np.float64))
        print(role, "gotowe", flush=True)
    rawp = lj(HERE / "raw_profiles_result.json")
    jdump(dst / "repro_ref.json", dict(source_order=order, cells=[cells[s] for s in order], rows=rows,
                                         identification=result["identification"],
                                         five_geometry_controls=result["five_geometry_controls"],
                                         raw_profiles_variants=rawp["variants"]))
    # pliki pomocnicze dla poda (małe)
    for name, src in (("external_models.json", P4DIR / "admission_v1" / "external_models.json"),
                      ("fit_rows.json", P4DIR / "parent_screen" / "identity.json"),
                      ("units_P4.json", MEDDIR / "units_P4.json")):
        (dst / name).write_bytes(Path(rd(src)).read_bytes())
    files = {p.name: sha_file(p) for p in sorted(dst.iterdir()) if p.is_file() and p.name != "REF_MANIFEST.json"}
    jdump(dst / "REF_MANIFEST.json", dict(time=now(), code=CODE_VERSION, inputs_read=read, outputs=files,
                                          note="Referencja z archiwum P4 bez przebiegu modelu; panel 12 źródeł już "
                                               "obejrzany, służy wyłącznie walidacji pomiaru."))
    print("archive_ref:", len(read), "plików wejściowych,", len(files), "plików wyjściowych", flush=True)


def check_ref(args):
    d = ref_dir(args)
    man = jload(d / "REF_MANIFEST.json")
    for name, want in man["outputs"].items():
        if sha_file(d / name) != want:
            raise CheckFailed(f"Referencja zmieniona: {name}")
    return man


# ------------------------------------------------------------------ wspólny przebieg jednostek
def run_role_units(S, role, chunks, units, arms_fn, record, unit_root, base_root, tlayers, base_key_extra, tol, log,
                   progress, stop_dir, stop_after=None, counter=None, deadline=None, require_nonzero=True):
    """units: lista (name, src_layer, neuron). arms_fn(name, chunk, q, delta) -> (q_used, delta_used, ghosts, info).
    Jednostka = (rola, źródło, partia): zapis atomowy po zakończeniu, wznowienie po kluczu, log i/N."""
    import torch
    timings = dict(base=[], unit=[])
    for c, rows in enumerate(chunks):
        bkey = base_key(rows, tlayers, base_key_extra)
        C, bs = get_base(S, rows, tlayers, Path(base_root) / f"{role}_chunk{c}.pt", bkey, log)
        timings["base"].append(float(C.get("seconds", bs)))      # zapisany czas obliczenia także przy wznowieniu
        neg = [i for i, r in enumerate(rows) if r["cls"] == "neg"]
        index = torch.tensor(neg, device=S.dev)
        q = readout_q(S, C, index)
        for name, src_layer, neuron in units:
            f = Path(unit_root) / role / name / f"chunk{c}.npz"
            col = S.down_col(src_layer, neuron).to(S.dev)
            delta = -C["act"][src_layer][index, neuron, None].float() * col[None]
            q_used, d_used, ghosts, info = arms_fn(name, c, q, delta)
            ukey = sha_obj(dict(base=bkey, name=name, layer=src_layer, neuron=neuron, record=record, code_id=code_id(),
                                q=hashlib.sha256(q_used.cpu().numpy().tobytes()).hexdigest(),
                                d=hashlib.sha256(d_used.cpu().numpy().tobytes()).hexdigest(),
                                g=hashlib.sha256(np.stack([g.cpu().numpy() for g in ghosts]).tobytes()).hexdigest()))
            if f.exists():
                if read_meta(f).get("key") != ukey:
                    raise CheckFailed(f"Nieaktualna jednostka (inne wejścia/kod): {f}")
                progress.tick(f"{role} {name} partia {c}")
                continue
            if (Path(stop_dir) / "STOP").exists():
                raise StopRun("plik STOP")
            if deadline is not None and time.monotonic() > deadline:
                raise StopRun("przekroczony limit czasu etapu (--max-hours)")
            if stop_after is not None and counter is not None and counter[0] >= stop_after:
                raise StopRun(f"stop_after={stop_after} (test wznowienia)")
            t = time.monotonic()
            arrays, chk = measure_unit(S, C, rows, src_layer, q_used, d_used, ghosts, record, tol, require_nonzero)
            sec = time.monotonic() - t
            meta = dict(key=ukey, code=CODE_VERSION, role=role, name=name, layer=src_layer, neuron=neuron, chunk=c,
                        record=record, checks=chk, info=info, seconds=sec, dtype=str(S.cdtype), device=str(S.dev),
                        time=now())
            savez_atomic(f, meta, q=q_used.cpu().numpy(), delta=d_used.cpu().numpy(),
                         ghosts=np.stack([g.cpu().numpy() for g in ghosts]), **arrays)
            timings["unit"].append(sec)
            if counter is not None:
                counter[0] += 1
            progress.tick(f"{role} {name} partia {c} kv={chk['kv_max_rel']:.1e} zero={chk['zero_max_abs']:.1e}", sec)
    return timings


def load_units(unit_root, role, name, n_chunks):
    recs = []
    for c in range(n_chunks):
        f = Path(unit_root) / role / name / f"chunk{c}.npz"
        with np.load(f, allow_pickle=False) as z:
            recs.append({k: z[k] for k in z.files})
    meta = [json.loads(str(r["meta"])) for r in recs]
    agg = dict(raw_sum=sum(r["raw_sum"] for r in recs), prod_sum=sum(r["prod_sum"] for r in recs),
               direct=np.concatenate([r["direct"] for r in recs]), margins=np.concatenate([r["margins"] for r in recs]),
               base_margin=np.concatenate([r["base_margin"] for r in recs]),
               blocks=np.concatenate([r["blocks"] for r in recs]).tolist(), meta=meta)
    for t in THRESHOLDS:
        k = f"masked_{t:g}"
        if k in recs[0]:
            agg[k] = sum(r[k] for r in recs)
    return agg


def as_profile(agg, kind):
    """Słownik zgodny z archiwalnym p4_panel_analysis.matrix: sums (6, F), direct (n, 6)."""
    s = agg[kind]
    return dict(sums=s.reshape(6, -1), direct=agg["direct"][:, list(PROFILE_ARMS)])


def unoriented(p):
    return dict(sums=p["sums"], direct=np.ones_like(p["direct"]))


# ------------------------------------------------------------------ --pilot
def stage_pilot(args):
    import torch
    log = Log(Path(args.out) / "pilot")
    device = torch_setup(args.device, args.threads)
    tol = TOLS[args.dtype]
    if args.dtype != "fp32":
        raise CheckFailed("Pilot porównuje z archiwum FP32: wymagane --dtype fp32")
    verified_models(args)
    check_ref(args)
    ref = jload(ref_dir(args) / "pilot_ref.json")
    cell = ref["cell"]
    out = Path(args.out) / "pilot"
    result = dict(time=now(), env=env_record(device, args.dtype), source=PILOT_SOURCE, revisions=REVISIONS,
                  checks={}, timings={}, comparisons={}, tolerances=tol)
    hard = []
    _, _, _, AN, _ = arch()
    for role in ("parent", "child"):
        d = model_dirs(args)[role]
        rows = ref["roles"][role]["rows"]
        check_tokenization(d, rows)
        shift = 0 if role == "parent" else SHIFT
        l0 = cell[role + "_layer"]
        S = make_stream(d, device, args.dtype, cache_from=l0 + 1)
        z = np.load(ref_dir(args) / f"pilot_{role}.npz", allow_pickle=False)
        aq, ad, ag = (torch.from_numpy(z[k]) for k in ("q", "delta", "ghosts"))
        rec = {}

        def arms_fn(name, c, q, delta):
            rec["q_rel"] = float((q.cpu() - aq).abs().max() / aq.abs().max())
            rec["delta_rel"] = float((delta.cpu() - ad).abs().max() / ad.abs().max())
            return aq, ad, [ag[j] for j in range(5)], dict(arms="archiwalne (cost_fit_eight/source.npz)")

        prog = Progress(log, 1, f"pilot {role}")
        tl = [x + shift for x in DEPTHS]
        tm = run_role_units(S, role, [rows], [(PILOT_SOURCE, l0, cell["neuron"])], arms_fn, "raw", out / "units",
                            out / "cache", tl, dict(model=ROLE_MODEL[role], dtype=args.dtype, device=device), tol, log,
                            prog, out)
        u = np.load(out / "units" / role / PILOT_SOURCE / "chunk0.npz", allow_pickle=False)
        meta = json.loads(str(u["meta"]))
        # determinizm: ta sama jednostka drugi raz w świeżym katalogu, porównanie bitowe
        t = time.monotonic()
        C2, _ = get_base(S, rows, tl, out / "cache" / f"{role}_chunk0.pt",
                         base_key(rows, tl, dict(model=ROLE_MODEL[role], dtype=args.dtype, device=device)), log)
        again, _ = measure_unit(S, C2, rows, l0, aq, ad, [ag[j] for j in range(5)], "raw", tol)
        rec["repeat_seconds"] = time.monotonic() - t
        rec["deterministic_bitwise"] = bool(all(np.array_equal(again[k], u[k]) for k in ("raw", "prod", "qw", "margins")))
        rec["repeat_max_abs"] = float(max(np.abs(again[k] - u[k]).max() for k in ("raw", "prod", "qw", "margins")))
        # porównania z archiwum
        aprod = z["prod"]
        rec["prod_rel_max"] = float(np.abs(u["prod"] - aprod).max() / np.abs(aprod).max())
        cos = [float(np.dot(u["prod"][:, a].ravel(), aprod[:, a].ravel()) /
                     (np.linalg.norm(u["prod"][:, a]) * np.linalg.norm(aprod[:, a]))) for a in range(6)]
        rec["prod_cosine_by_arm"] = cos
        rec["product_identity_max_abs"] = float(np.abs(u["prod"] - u["raw"] * u["qw"][:, None]).max())
        am = np.asarray(ref["roles"][role]["margins"])[:, ARCH_MARGIN_COLS[role]]
        mm = u["margins"][:, :7]
        rec["margin_vs_archive_max_abs"] = float(np.abs(mm - am).max())
        bm = np.asarray(ref["roles"][role]["bookmobile_margins"])[[0, 1, 16, 17, 18, 19, 20]]
        rec["bookmobile_margin_vs_independent_max_abs"] = float(np.abs(mm[0] - bm).max())
        rec["blocks_match"] = u["blocks"].tolist() == ref["roles"][role]["blocks"]
        rec["unit_checks"] = meta["checks"]
        rec["unit_seconds"] = meta["seconds"]
        rec["base_seconds"] = tm["base"][0] if tm["base"] else None
        rec["n_layers"] = int(len(u["layers"]))
        rec["reachability"] = dict(source_layer=l0, profile_layers=[int(x) for x in u["layers"]],
                                   note="zapis źródła na wyjściu warstwy l0 (ostatni token) wchodzi do MLP warstw l0+1..L-1")
        if device.startswith("cuda"):
            rec["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        lim_m = tol["arch_margin_abs"] + tol["arch_margin_rel"] * np.abs(am).max()
        tests = {"inputs_q_match": rec["q_rel"] <= tol["arch_input_rel"],
                 "inputs_delta_match": rec["delta_rel"] <= tol["arch_input_rel"],
                 "product_matches_archive": rec["prod_rel_max"] <= tol["arch_prod_rel"],
                 "product_is_raw_times_qW": rec["product_identity_max_abs"] <= 1e-6 * max(1.0, np.abs(u["prod"]).max()),
                 "margins_match_archive": rec["margin_vs_archive_max_abs"] <= lim_m,
                 "bookmobile_matches_independent_run": rec["bookmobile_margin_vs_independent_max_abs"] <= lim_m,
                 "blocks_match": rec["blocks_match"],
                 "deterministic": rec["repeat_max_abs"] <= 1e-6 * max(1.0, np.abs(u["prod"]).max()),
                 "zero_intervention": meta["checks"]["zero_max_abs"] <= tol["zero"] * (1 + meta["checks"]["act_scale"]),
                 "nonzero_response": meta["checks"]["nonzero_response"]}
        rec["hard"] = tests
        hard += [f"{role}:{k}" for k, v in tests.items() if not v]
        result["comparisons"][role] = rec
        log(role, json.dumps({k: v for k, v in rec.items() if k not in ("unit_checks", "prod_cosine_by_arm")}, default=_jdef))
        del S, C2
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    result["failed"] = hard
    result["status"] = "PASS" if not hard else "FAIL"
    result["cost_model"] = {r: dict(unit_seconds_8_blocks=result["comparisons"][r]["unit_seconds"],
                                    base_seconds_16_rows=result["comparisons"][r]["base_seconds"],
                                    n_layers=result["comparisons"][r]["n_layers"]) for r in ("parent", "child")}
    jdump(out / "PILOT_RESULT.json", result)
    log("PILOT:", result["status"], hard)
    if hard:
        raise CheckFailed(f"Pilot FAIL: {hard}")


# ------------------------------------------------------------------ --reproduce12
def stage_reproduce12(args):
    import torch
    out = Path(args.out) / "reproduce12"
    log = Log(out)
    require_pass(Path(args.out) / "pilot" / "PILOT_RESULT.json", "pilot")
    if args.dtype != "fp32":
        raise CheckFailed("Odtworzenie 12 źródeł wymaga --dtype fp32")
    device = torch_setup(args.device, args.threads)
    tol = TOLS[args.dtype]
    verified_models(args)
    check_ref(args)
    ref = jload(ref_dir(args) / "repro_ref.json")
    order = ref["source_order"]
    cells = {c["source"]: c for c in ref["cells"]}
    deadline = time.monotonic() + args.max_hours * 3600 if args.max_hours else None
    total = 2 * N_CHUNKS * len(order)
    prog = Progress(log, total, "reproduce12")
    timings = {}
    for role in ("parent", "child"):
        d = model_dirs(args)[role]
        rows = ref["rows"][role]
        check_tokenization(d, rows)
        shift = 0 if role == "parent" else SHIFT
        S = make_stream(d, device, args.dtype, cache_from=min(DEPTHS) + shift + 1)
        refs = {s: np.load(ref_dir(args) / f"repro_{role}_{s}.npz", allow_pickle=False) for s in order}
        diffs = {}

        def arms_fn(name, c, q, delta):
            z = refs[name]
            aq, ad, ag = (torch.from_numpy(z[k][c]) for k in ("q", "delta", "ghosts"))
            diffs[(name, c)] = (float((q.cpu() - aq).abs().max() / aq.abs().max()),
                                float((delta.cpu() - ad).abs().max() / ad.abs().max()))
            return aq, ad, [ag[j] for j in range(5)], dict(arms="archiwalne (prospective/source.npz)",
                                                         q_rel=diffs[(name, c)][0], delta_rel=diffs[(name, c)][1])

        units = [(s, cells[s][role + "_layer"], cells[s]["neuron"]) for s in order]
        timings[role] = run_role_units(S, role, chunks_of(rows, N_CHUNKS), units, arms_fn, "raw", out / "units",
                                       out / "cache", [x + shift for x in DEPTHS],
                                       dict(model=ROLE_MODEL[role], dtype=args.dtype, device=device), tol, log, prog,
                                       out, deadline=deadline)
        del S
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    res = analyze_reproduce(out / "units", ref, tol, ref_dir(args))
    res.update(time=now(), env=env_record(device, args.dtype), timings=timings,
               label="WALIDACJA POMIARU (panel już obejrzany; bez wnioskowania o przewadze nad kontrolami)")
    jdump(out / "REPRODUCE_RESULT.json", res)
    log("REPRODUCE12:", res["status"], "| ważony:", res["weighted"]["correct"], "/12 | RAW orient.:",
        res["raw_oriented"]["correct"], "| RAW bez orient.:", res["raw_unoriented"]["correct"])


def analyze_reproduce(unit_root, ref, tol, refd):
    _, _, _, AN, RK = arch()
    order = ref["source_order"]
    cells = {c["source"]: c for c in ref["cells"]}
    data = {r: {s: load_units(unit_root, r, s, N_CHUNKS) for s in order} for r in ("parent", "child")}
    comp = {}
    worst = 0.0
    for r in ("parent", "child"):
        for s in order:
            z = np.load(Path(refd) / f"repro_{r}_{s}.npz", allow_pickle=False)
            mine = data[r][s]["prod_sum"].reshape(6, -1)
            rel = float(np.abs(mine - z["sums"]).max() / np.abs(z["sums"]).max())
            am = z["margins"][:, ARCH_MARGIN_COLS[r]]
            comp[f"{r}:{s}"] = dict(prod_sum_rel=rel, margin_max_abs=float(np.abs(data[r][s]["margins"][:, :7] - am).max()),
                                    direct_max_abs=float(np.abs(data[r][s]["direct"][:, list(PROFILE_ARMS)] - z["direct"]).max()),
                                    blocks_match=data[r][s]["blocks"] == z["blocks"].tolist())
            worst = max(worst, rel)

    def summ(kind, arm, orient=True):
        mats = {}
        for layer in DEPTHS:
            ids = [s for s in order if cells[s]["parent_layer"] == layer]
            P = [as_profile(data["parent"][s], kind) for s in ids]
            Cc = [as_profile(data["child"][s], kind) for s in ids]
            if not orient:
                P, Cc = [unoriented(p) for p in P], [unoriented(c) for c in Cc]
            mats[layer] = AN.matrix(P, Cc, arm)
        return RK.summarize(mats)

    res = dict(product_comparison=comp, worst_prod_sum_rel=worst)
    res["weighted"] = summ("prod_sum", 0)
    res["weighted_controls"] = [summ("prod_sum", k) for k in range(1, 6)]
    res["raw_oriented"] = summ("raw_sum", 0)
    res["raw_oriented_controls"] = [summ("raw_sum", k) for k in range(1, 6)]
    res["raw_unoriented"] = summ("raw_sum", 0, orient=False)
    res["raw_unoriented_controls"] = [summ("raw_sum", k, orient=False) for k in range(1, 6)]
    res["raw_masked"] = {}
    for t in THRESHOLDS:
        k = f"masked_{t:g}"
        res["raw_masked"][f"{t:g}"] = dict(oriented=summ(k, 0), oriented_controls=[summ(k, a) for a in range(1, 6)],
                                           archive_reconstruction=ref["raw_profiles_variants"][str(t)])
    sim_err = 0.0
    for mine, arch_ in zip([res["weighted"], *res["weighted_controls"]],
                           [ref["identification"], *ref["five_geometry_controls"]]):
        for a, b in zip(mine["per_layer"], arch_["per_layer"]):
            x = np.array(a["similarity"], dtype=float)
            y = np.array(b["similarity"], dtype=float)
            sim_err = max(sim_err, float(np.nanmax(np.abs(x - y))))
    res["weighted_similarity_vs_archive_max_abs"] = sim_err
    res["weighted_hits_vs_archive"] = dict(mine=[res["weighted"]["correct"]] + [c["correct"] for c in res["weighted_controls"]],
                                           archive=[ref["identification"]["correct"]] + [c["correct"] for c in ref["five_geometry_controls"]])
    worst_margin = max(v["margin_max_abs"] for v in comp.values())
    q_d = [(m["info"].get("q_rel", 0.0), m["info"].get("delta_rel", 0.0)) for r in data.values() for a in r.values() for m in a["meta"]]
    res["worst_margin_vs_archive_abs"] = worst_margin
    res["worst_input_rel"] = dict(q=max(x[0] for x in q_d), delta=max(x[1] for x in q_d))
    ok_inputs = max(max(x) for x in q_d) <= tol["arch_input_rel"]
    ok_margin = worst_margin <= tol["arch_margin_abs"] + tol["arch_margin_rel"] * max(
        float(np.abs(np.load(Path(refd) / f"repro_{r}_{s}.npz")["margins"]).max()) for r in ("parent", "child") for s in order)
    res["status_components"] = dict(products=worst <= tol["arch_prod_rel"], similarity=sim_err <= tol["sim_abs"],
                                    margins=ok_margin, inputs=ok_inputs)
    ok = (worst <= tol["arch_prod_rel"] and sim_err <= tol["sim_abs"] and ok_margin and ok_inputs
          and res["weighted_hits_vs_archive"]["mine"] == res["weighted_hits_vs_archive"]["archive"]
          and all(v["blocks_match"] for v in comp.values()))
    res["status"] = "REPRODUCED" if ok else "MISMATCH"
    return res


# ------------------------------------------------------------------ --fit-pools
def historical_exclusions(refd):
    """Neurony już obejrzane: 12 źródeł, ich cele i dawcy (fixed_interventions), jednostki P4/E3b."""
    ex = {}
    rr = jload(refd / "repro_ref.json")
    for c in rr["cells"]:
        ex.setdefault(c["parent_layer"], set()).add(c["neuron"])
        for t in c["targets"]:
            ex.setdefault(t["parent_layer"], set()).add(t["neuron"])
        for arm in c["control_arms"]:
            for x in arm:
                ex.setdefault(x["parent_layer"], set()).add(x["neuron"])
    for c in jload(refd / "units_P4.json")["cells"]:
        ex.setdefault(c["l"], set()).add(c["n"])
    return {l: sorted(v) for l, v in ex.items()}


def build_pools(med_p, med_c, exclude, zero_q, tau, K, P):
    """Deterministyczne pule: kandydaci poza strefą zapisu bliskiego zera (kwantyl |mediany| w każdej roli),
    zgodny znak mediany zapisu w obu rolach, odległość = max(|Δlog|zapis| rodzic|, |Δlog|zapis| dziecko|) <= tau
    dla KAŻDEJ pary w puli. Kotwice w kolejności malejącego |zapisu| rodzica (remis: niższy indeks)."""
    med_p, med_c = np.asarray(med_p, float), np.asarray(med_c, float)
    ap, ac = np.abs(med_p), np.abs(med_c)
    thr_p, thr_c = float(np.quantile(ap, zero_q)), float(np.quantile(ac, zero_q))
    exc = set(exclude)
    cand = [n for n in range(len(ap)) if n not in exc and ap[n] >= thr_p and ac[n] >= thr_c and ap[n] > 0 and ac[n] > 0]
    order = sorted(cand, key=lambda n: (-ap[n], n))
    lp, lc = np.log(np.maximum(ap, 1e-300)), np.log(np.maximum(ac, 1e-300))
    sp, sc = np.sign(med_p), np.sign(med_c)

    def dist(a, b):
        return max(abs(lp[a] - lp[b]), abs(lc[a] - lc[b]))

    assigned, pools = set(), []
    for a in order:
        if len(pools) >= P:
            break
        if a in assigned:
            continue
        others = sorted((j for j in order if j not in assigned and j != a and sp[j] == sp[a] and sc[j] == sc[a]),
                        key=lambda j: (dist(a, j), j))
        pool = [a]
        for j in others:
            if len(pool) == K:
                break
            if all(dist(j, m) <= tau for m in pool):
                pool.append(j)
        if len(pool) == K:
            pools.append(sorted(pool))
            assigned.update(pool)
    stats = []
    for pool in pools:
        stats.append(dict(max_rel_diff_parent=float(np.exp(max(abs(lp[a] - lp[b]) for a in pool for b in pool)) - 1),
                          max_rel_diff_child=float(np.exp(max(abs(lc[a] - lc[b]) for a in pool for b in pool)) - 1),
                          sign_parent=int(sp[pool[0]]), sign_child=int(sc[pool[0]])))
    return dict(pools=pools, stats=stats, n_candidates=len(cand), thr_parent=thr_p, thr_child=thr_c,
                n_excluded_near_zero=int(sum(1 for n in range(len(ap)) if n not in exc and not (ap[n] >= thr_p and ac[n] >= thr_c))),
                n_excluded_historical=len(exc))


def power_sim(n_pools, K, r_real, r_pert, sims=2000, seed=20261203):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        real = rng.binomial(K, r_real, n_pools) / K
        pert = rng.binomial(K, r_pert, (n_pools, 5)).mean(1) / K
        d = real - pert
        se = d.std(ddof=1) / math.sqrt(n_pools) if n_pools > 1 else float("inf")
        hits += d.mean() - 1.96 * se > 0
    return hits / sims


def stage_fit_pools(args):
    import torch
    out = Path(args.out) / "fit_pools"
    log = Log(out)
    require_pass(Path(args.out) / "pilot" / "PILOT_RESULT.json", "pilot")
    device = torch_setup(args.device, args.threads)
    verified_models(args)
    check_ref(args)
    refd = ref_dir(args)
    rows = jload(refd / "fit_rows.json")["rows"]
    neg = [i for i, r in enumerate(rows) if r["cls"] == "neg"]
    arrays = {}
    for role in ("parent", "child"):
        d = model_dirs(args)[role]
        check_tokenization(d, rows)
        shift = 0 if role == "parent" else SHIFT
        S = make_stream(d, device, args.dtype)
        tl = [x + shift for x in DEPTHS]
        C, bs = get_base(S, rows, tl, out / "cache" / f"{role}_fit.pt",
                         sha_obj(dict(rows=rows_key(rows), tlayers=tl, model=ROLE_MODEL[role], dtype=args.dtype,
                                      code=CODE_VERSION)), log)
        index = torch.tensor(neg, device=S.dev)
        q = readout_q(S, C, index)
        for depth in DEPTHS:
            l = depth + shift
            W = S.W.get(f"model.layers.{l}.mlp.down_proj.weight").to(S.dev)
            dw = -(C["act"][l][index].float() * (q @ W))
            arrays[f"{role}_L{depth}"] = dw.double().cpu().numpy()      # (n_neg, ff)
            del W
            log(f"FIT zapis bezpośredni {role} L{l}: mediana |zapisu| {np.median(np.abs(arrays[f'{role}_L{depth}'])):.3e}")
        del S
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    fz = out / "fit_direct_write.npz"
    tmp = fz.with_name(fz.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, fz)
    exc = historical_exclusions(refd)
    pilot = jload(Path(args.out) / "pilot" / "PILOT_RESULT.json")["cost_model"]
    grid = []
    for zq in (0.90, 0.95, 0.99):
        for tau in (math.log(1.1), math.log(1.25), math.log(1.5)):
            for K in (4, 6, 8):
                per_layer = {}
                for depth in DEPTHS:
                    mp = np.median(arrays[f"parent_L{depth}"], axis=0)
                    mc = np.median(arrays[f"child_L{depth}"], axis=0)
                    b = build_pools(mp, mc, exc.get(depth, []), zq, tau, K, args.max_pools_per_layer)
                    per_layer[str(depth)] = dict(n_pools=len(b["pools"]), n_candidates=b["n_candidates"],
                                                 n_excluded_near_zero=b["n_excluded_near_zero"],
                                                 n_excluded_historical=b["n_excluded_historical"],
                                                 max_rel_diff_parent=max([s["max_rel_diff_parent"] for s in b["stats"]], default=None),
                                                 max_rel_diff_child=max([s["max_rel_diff_child"] for s in b["stats"]], default=None))
                n_pools = sum(v["n_pools"] for v in per_layer.values())
                neurons = n_pools * K
                hours = sum(neurons * N_CHUNKS * pilot[r]["unit_seconds_8_blocks"] + N_CHUNKS * pilot[r]["base_seconds_16_rows"]
                            for r in ("parent", "child")) / 3600
                grid.append(dict(zero_quantile=zq, tau=tau, tau_rel=math.exp(tau) - 1, K=K, per_layer=per_layer,
                                 n_pools=n_pools, n_neurons=neurons, est_compute_hours=hours,
                                 power_real0p8_pert0p45=power_sim(n_pools, K, 0.8, 0.45) if n_pools > 1 else None,
                                 power_real0p65_pert0p45=power_sim(n_pools, K, 0.65, 0.45) if n_pools > 1 else None))
    fit_stats = {}
    for depth in DEPTHS:
        mp = np.median(arrays[f"parent_L{depth}"], axis=0)
        mc = np.median(arrays[f"child_L{depth}"], axis=0)
        fit_stats[str(depth)] = dict(sign_agreement=float(np.mean(np.sign(mp) == np.sign(mc))),
                                     corr_log_abs=float(np.corrcoef(np.log(np.abs(mp) + 1e-30), np.log(np.abs(mc) + 1e-30))[0, 1]),
                                     quantiles_abs_parent=np.quantile(np.abs(mp), [.5, .9, .95, .99]).tolist(),
                                     quantiles_abs_child=np.quantile(np.abs(mc), [.5, .9, .95, .99]).tolist())
    res = dict(status="PASS", time=now(), env=env_record(device, args.dtype), fit_rows=len(rows), n_neg=len(neg),
               fit_direct_write_sha256=sha_file(fz), historical_exclusions={str(k): len(v) for k, v in exc.items()},
               fit_stats=fit_stats, grid=grid, pilot_cost_model=pilot,
               note="STOP: decyzja C o progach, liczbie pul, rozmiarze puli i budżecie; potem --freeze-pools, commit+tag, --test.")
    jdump(out / "FIT_RESULT.json", res)
    log("FIT-POOLS gotowe; propozycje w FIT_RESULT.json (grid). Punkt zatrzymania przed TEST.")


# ------------------------------------------------------------------ --freeze-pools
def stage_freeze_pools(args):
    out = Path(args.out)
    if args.main_metric not in MAIN_METRICS:
        raise CheckFailed(f"Nieznana miara główna: {args.main_metric}; dozwolone {MAIN_METRICS}")
    if not args.decision_note:
        raise CheckFailed("Wymagane --decision-note (kto i kiedy zatwierdził progi/budżet po pilocie FIT)")
    fit = out / "fit_pools" / "FIT_RESULT.json"
    require_pass(fit, "FIT pilot (--fit-pools)")
    fz = out / "fit_pools" / "fit_direct_write.npz"
    if sha_file(fz) != jload(fit)["fit_direct_write_sha256"]:
        raise CheckFailed("fit_direct_write.npz niezgodny z FIT_RESULT.json")
    panels = HERE / "test_panels_fresh.json"
    if not panels.exists():
        raise CheckFailed("Brak test_panels_fresh.json (--check-prompts)")
    arrays = np.load(fz, allow_pickle=False)
    grid = jload(fit)["grid"]
    row = next((g for g in grid if g["zero_quantile"] == args.zero_quantile and abs(g["tau"] - args.tau) < 1e-3
                and g["K"] == args.pool_size), None)
    if row is None:
        raise CheckFailed("Wybrane progi nie odpowiadają żadnemu wierszowi siatki FIT_RESULT (zero_quantile, tau±1e-3, K)")
    args.tau = row["tau"]                          # dokładna wartość tau z siatki
    exc = historical_exclusions(ref_dir(args))
    pools, meta = {}, {}
    for depth in DEPTHS:
        mp = np.median(arrays[f"parent_L{depth}"], axis=0)
        mc = np.median(arrays[f"child_L{depth}"], axis=0)
        b = build_pools(mp, mc, exc.get(depth, []), args.zero_quantile, args.tau, args.pool_size, args.pools_per_layer)
        pools[str(depth)] = b["pools"]
        meta[str(depth)] = {k: v for k, v in b.items() if k != "pools"}
        meta[str(depth)]["fit_median_parent"] = {str(n): float(mp[n]) for p in b["pools"] for n in p}
        meta[str(depth)]["fit_median_child"] = {str(n): float(mc[n]) for p in b["pools"] for n in p}
    n_pools = sum(len(v) for v in pools.values())
    if n_pools < 2:
        raise CheckFailed("Za mało pul do testu")
    frozen = dict(
        frozen=True, time=now(), code=CODE_VERSION, label="TEST (prerejestracja przed odczytem TEST)",
        fit_result_sha256=sha_file(fit), fit_direct_write_sha256=sha_file(fz), test_panels_sha256=sha_file(panels),
        pilot_result_sha256=sha_file(out / "pilot" / "PILOT_RESULT.json"),
        reproduce_result_sha256=sha_file(out / "reproduce12" / "REPRODUCE_RESULT.json"),
        reproduce_status=jload(out / "reproduce12" / "REPRODUCE_RESULT.json")["status"],
        chosen_grid_row=row,
        chosen_grid_row_note="wiersz siatki liczony z limitem --max-pools-per-layer; liczby faktycznie zamrożone niżej",
        frozen_n_neurons=sum(len(p) for v in pools.values() for p in v),
        frozen_est_compute_hours=sum(sum(len(p) for v in pools.values() for p in v) * N_CHUNKS *
                                     jload(fit)["pilot_cost_model"][r]["unit_seconds_8_blocks"] + N_CHUNKS *
                                     jload(fit)["pilot_cost_model"][r]["base_seconds_16_rows"] for r in ("parent", "child")) / 3600,
        fit_sample_note="mediany zapisu z 10 ujemnych wierszy FIT (10 bloków); 'blisko zera' = poniżej kwantyla "
                        "zero_quantile |mediany| w każdej roli (zostaje górne 1-zero_quantile neuronów)",
        params=dict(zero_quantile=args.zero_quantile, tau=args.tau, tau_rel=math.exp(args.tau) - 1,
                    pool_size=args.pool_size, pools_per_layer=args.pools_per_layer),
        pools=pools, pool_stats=meta, historical_exclusions={k: len(v) for k, v in exc.items()},
        perturbation_linkage=args.linkage, perturbation_key="YI_FOLLOWUP_V1|{parent_layer}" + (
            "|N{neuron}|{role}" if args.linkage == "independent" else ""),
        perturbation_linkage_note=("layer_shared (jak archiwum): jeden losowy kierunek na warstwę, wspólny dla ról i "
                                   "neuronów; zaburzenia neuronów puli różnią się tylko skalarami (zapis bezpośredni, "
                                   "norma) — null geometrii skalarnej; pule tej samej warstwy dzielą kierunki "
                                   "(niepełna niezależność). independent: osobny kierunek na neuron i rolę."),
        tie_rule="trafienie top-1 tylko przy jednoznacznym maksimum w wierszu; remis = brak trafienia; ranga kopii "
                 "pesymistyczna (1 + liczba kandydatów z wynikiem >= wynik kopii, bez samej kopii)",
        main_metric=args.main_metric,
        metrics=["top1_rate", "copy_rank", "paired_top1_diff (ablacja - średnia z 5 zaburzeń, per pula)",
                 "paired_rank_diff", "per warstwa", "RAW orientowany / bez orientacji", "signed direct write"],
        inference="jednostka = niezależna pula (pule rozłączne); bootstrap pul (5000, ziarno 20261203) stratyfikowany "
                  "warstwą, przedział 95%; przy < 10 pul wnioski o przewadze tylko opisowe",
        dtype=args.dtype, chunks=N_CHUNKS, budget=dict(max_usd=args.max_usd, max_hours=args.max_hours),
        decision_note=args.decision_note,
    )
    dst = HERE / "POOLS_FROZEN.json"
    if dst.exists():
        raise CheckFailed("POOLS_FROZEN.json już istnieje (zamrożenie jest jednorazowe; zmiana = jawny aneks)")
    jdump(dst, frozen)
    (HERE / "POOLS_FROZEN.sha256").write_text(sha_file(dst) + "  POOLS_FROZEN.json\n", encoding="utf-8")
    print(f"POOLS_FROZEN.json: {n_pools} pul; teraz commit + tag freeze/lineage_yi_test/<RRRRMMDD>; hash commita "
          "zapisać w osobnym POOLS_FROZEN.commit (zmiana POOLS_FROZEN.json zablokuje --test)",
          flush=True)


def frozen_pools_gate(args):
    dst = Path(args.frozen) if args.frozen else HERE / "POOLS_FROZEN.json"
    shaf = dst.with_suffix(".sha256")
    if not dst.exists() or not shaf.exists():
        raise CheckFailed("--test zablokowany: brak zamrożonego POOLS_FROZEN.json (+ .sha256) po pilocie FIT")
    if shaf.read_text(encoding="utf-8").split()[0] != sha_file(dst):
        raise CheckFailed("--test zablokowany: POOLS_FROZEN.json niezgodny z POOLS_FROZEN.sha256")
    fr = jload(dst)
    if fr.get("frozen") is not True:
        raise CheckFailed("--test zablokowany: plik nie jest oznaczony jako zamrożony")
    out = Path(args.out)
    require_pass(out / "pilot" / "PILOT_RESULT.json", "pilot")
    for key, path in (("fit_result_sha256", out / "fit_pools" / "FIT_RESULT.json"),
                      ("reproduce_result_sha256", out / "reproduce12" / "REPRODUCE_RESULT.json"),
                      ("test_panels_sha256", HERE / "test_panels_fresh.json"),
                      ("pilot_result_sha256", out / "pilot" / "PILOT_RESULT.json")):
        if not path.exists() or sha_file(path) != fr[key]:
            raise CheckFailed(f"--test zablokowany: {path.name} niezgodny z zamrożeniem")
    return fr


# ------------------------------------------------------------------ --test
MAIN_METRICS = ("paired_top1_diff_weighted", "paired_rank_diff_weighted", "paired_top1_diff_raw_oriented",
                "paired_top1_diff_raw_unoriented", "paired_rank_diff_raw_oriented")


def pert_key(fr, layer, neuron, role):
    return fr["perturbation_key"].format(parent_layer=layer, neuron=neuron, role=role)


def stage_test(args):
    import torch
    fr = frozen_pools_gate(args)
    out = Path(args.out) / "test"
    log = Log(out)
    if args.dtype != fr["dtype"]:
        raise CheckFailed("dtype niezgodny z zamrożeniem")
    device = torch_setup(args.device, args.threads)
    tol = TOLS[args.dtype]
    verified_models(args)
    check_ref(args)
    panels = jload(HERE / "test_panels_fresh.json")
    _, _, _, AN, _ = arch()
    neurons = sorted({(int(l), n) for l, ps in fr["pools"].items() for p in ps for n in p})
    deadline = time.monotonic() + args.max_hours * 3600 if args.max_hours else None
    prog = Progress(log, 2 * N_CHUNKS * len(neurons), "test")
    timings = {}
    for role in ("parent", "child"):
        d = model_dirs(args)[role]
        rows = panels[role]["rows"]
        check_tokenization(d, rows)
        shift = 0 if role == "parent" else SHIFT
        S = make_stream(d, device, args.dtype, cache_from=min(DEPTHS) + shift + 1)

        def arms_fn(name, c, q, delta, role=role):
            l, n = parse_addr(name)
            g, audit = ghosts_new(q, delta, pert_key(fr, l, n, role), AN)
            return q, delta, g, dict(geometry=audit, key=pert_key(fr, l, n, role))

        units = [(f"L{l}N{n}", l + shift, n) for l, n in neurons]
        # w TEST brak odpowiedzi pojedynczej jednostki jest zapisywany i raportowany, nie przerywa biegu
        timings[role] = run_role_units(S, role, chunks_of(rows, N_CHUNKS), units, arms_fn, "sums", out / "units",
                                       out / "cache", [x + shift for x in DEPTHS],
                                       dict(model=ROLE_MODEL[role], dtype=args.dtype, device=device), tol, log, prog,
                                       out, deadline=deadline, require_nonzero=False)
        del S
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    res = analyze_test(out / "units", fr)
    res.update(time=now(), env=env_record(device, args.dtype), timings=timings, revisions=REVISIONS,
               models_verified_sha256=sha_file(Path(args.out) / "models_verified.json"),
               frozen_sha256=sha_file(Path(args.frozen) if args.frozen else HERE / "POOLS_FROZEN.json"))
    jdump(out / "TEST_RESULT.json", res)
    # profile zagregowane (do pobrania): sumy po 32 blokach per neuron i rola
    for role in ("parent", "child"):
        agg = {}
        for l, n in neurons:
            a = load_units(out / "units", role, f"L{l}N{n}", N_CHUNKS)
            agg[f"L{l}N{n}_prod"] = a["prod_sum"].astype(np.float32)
            agg[f"L{l}N{n}_raw"] = a["raw_sum"].astype(np.float32)
            agg[f"L{l}N{n}_direct"] = a["direct"]
            agg[f"L{l}N{n}_margins"] = a["margins"]
        np.savez(out / f"profiles_total_{role}.npz", **agg)
    log("TEST gotowe:", json.dumps(res["summary"], default=_jdef))


def copy_stats(M):
    """M (K,K): wiersz = rodzic i, kolumna = dziecko j. Trafienie: jednoznaczne maksimum na przekątnej."""
    K = M.shape[0]
    valid = np.isfinite(M)
    top = valid & (M == np.where(valid, M, -np.inf).max(axis=1, keepdims=True))
    top &= (top.sum(axis=1) == 1)[:, None]
    hits = np.diag(top).astype(float)
    ranks = np.array([1 + int(np.sum(np.delete(M[i], i) >= M[i, i])) if np.isfinite(M[i, i]) else K for i in range(K)],
                     float)
    return hits, ranks


def cos_matrix(P, C):
    def vec(s, a):
        nrm = np.linalg.norm(s)
        if a == 0 or nrm == 0 or not np.isfinite(a) or not np.isfinite(nrm):
            return None
        return -np.sign(a) * s / nrm
    pv = [vec(*x) for x in P]
    cv = [vec(*x) for x in C]
    return np.array([[float(x @ y) if x is not None and y is not None else -np.inf for y in cv] for x in pv])


def analyze_test(unit_root, fr, n_boot=5000, seed=20261203):
    data = {}
    for l, ps in fr["pools"].items():
        for p in ps:
            for n in p:
                for r in ("parent", "child"):
                    data[(r, int(l), n)] = load_units(unit_root, r, f"L{int(l)}N{n}", fr["chunks"])
    variants = {}

    def prof(r, l, n, kind, arm, orient=True):
        a = data[(r, l, n)]
        s = a[kind][arm].ravel()
        d = a["direct"][:, PROFILE_ARMS[arm]].sum() if orient else 1.0
        return s, d

    def dw_matrix(l, pool):
        ap = [data[("parent", l, n)]["direct"][:, ABL].mean() for n in pool]
        ac = [data[("child", l, n)]["direct"][:, ABL].mean() for n in pool]
        M = np.array([[-abs(math.log(abs(x) + 1e-300) - math.log(abs(y) + 1e-300)) - (0 if np.sign(x) == np.sign(y) else 1e6)
                       for y in ac] for x in ap])
        return M

    names = (["weighted", "raw_oriented", "raw_unoriented", "signed_direct_write"]
             + [f"pert{k}_weighted" for k in range(5)] + [f"pert{k}_raw_oriented" for k in range(5)]
             + [f"pert{k}_raw_unoriented" for k in range(5)])
    per_pool = []
    for l, ps in fr["pools"].items():
        l = int(l)
        for pi, pool in enumerate(ps):
            row = dict(layer=l, pool=pi, neurons=pool, K=len(pool), variants={})
            for v in names:
                if v == "signed_direct_write":
                    M = dw_matrix(l, pool)
                else:
                    base, _, rest = v.partition("_")
                    arm = 0 if not base.startswith("pert") else 1 + int(base[4:])
                    kind_s = v if arm == 0 else rest
                    kind = "prod_sum" if kind_s == "weighted" else "raw_sum"
                    orient = not kind_s.endswith("unoriented")
                    M = cos_matrix([prof("parent", l, n, kind, arm, orient) for n in pool],
                                   [prof("child", l, n, kind, arm, orient) for n in pool])
                h, rk = copy_stats(M)
                row["variants"][v] = dict(top1_rate=float(h.mean()), mean_rank=float(rk.mean()),
                                          similarity=np.where(np.isfinite(M), M, None).tolist() if v != "signed_direct_write" else None)
            for kind in ("weighted", "raw_oriented", "raw_unoriented"):
                pt = np.mean([row["variants"][f"pert{k}_{kind}"]["top1_rate"] for k in range(5)])
                pr = np.mean([row["variants"][f"pert{k}_{kind}"]["mean_rank"] for k in range(5)])
                row[f"paired_top1_diff_{kind}"] = row["variants"][kind]["top1_rate"] - pt
                row[f"paired_rank_diff_{kind}"] = pr - row["variants"][kind]["mean_rank"]   # > 0: ablacja lepsza
            per_pool.append(row)
    rng = np.random.default_rng(seed)

    def boot(vals_by_layer):
        layers = sorted(vals_by_layer)
        allv = np.concatenate([np.asarray(vals_by_layer[l], float) for l in layers])
        reps = []
        for _ in range(n_boot):
            rs = [rng.choice(np.asarray(vals_by_layer[l], float), len(vals_by_layer[l])) for l in layers]
            reps.append(np.concatenate(rs).mean())
        lo, hi = np.quantile(reps, [.025, .975])
        return dict(mean=float(allv.mean()), ci95=[float(lo), float(hi)], n_pools=int(len(allv)))

    summary = {}
    for metric in ["paired_top1_diff_weighted", "paired_rank_diff_weighted", "paired_top1_diff_raw_oriented",
                   "paired_top1_diff_raw_unoriented", "paired_rank_diff_raw_oriented"]:
        byl = {}
        for r in per_pool:
            byl.setdefault(r["layer"], []).append(r[metric])
        summary[metric] = dict(overall=boot(byl), per_layer={str(l): dict(mean=float(np.mean(v)), n_pools=len(v))
                                                             for l, v in sorted(byl.items())})
    for v in names:
        byl = {}
        for r in per_pool:
            byl.setdefault(r["layer"], []).append(r["variants"][v]["top1_rate"])
        summary[f"top1_{v}"] = dict(overall=boot(byl), per_layer={str(l): float(np.mean(x)) for l, x in sorted(byl.items())})
    chance = float(np.mean([1 / r["K"] for r in per_pool]))
    # zgodność efektów ablacji rodzica i dziecka (osobno od rozpoznania)
    eff = {}
    for (r, l, n), a in data.items():
        eff.setdefault((l, n), {})[r] = float(np.mean(a["margins"][:, ABL] - a["margins"][:, SHAM]))
    xs = [(l, v["parent"], v["child"]) for (l, n), v in sorted(eff.items())]
    agreement = {}
    for l in sorted({x[0] for x in xs}) + ["all"]:
        sel = [x for x in xs if l == "all" or x[0] == l]
        p = np.array([x[1] for x in sel])
        c = np.array([x[2] for x in sel])
        agreement[str(l)] = dict(n=len(sel), pearson=float(np.corrcoef(p, c)[0, 1]) if len(sel) > 2 else None,
                                 spearman=float(np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(c)))[0, 1]) if len(sel) > 2 else None,
                                 sign_agreement=float(np.mean(np.sign(p) == np.sign(c))))
    n_pools = len(per_pool)
    nonresp = sorted({f"{r}:L{l}N{n}" for (r, l, n), a in data.items() if not all(m["checks"]["nonzero_response"] for m in a["meta"])})
    main = summary[fr["main_metric"]]["overall"]
    verdict = ("NIEROZSTRZYGNIĘTE" if main["ci95"][0] <= 0 <= main["ci95"][1] else
               ("WSPARTE" if main["ci95"][0] > 0 else "OBALONE"))
    if n_pools < 10:
        verdict = f"EKSPLORACYJNE (opisowo, {n_pools} pul < 10; kierunek CI: {verdict})"
    elif n_pools < 30 and verdict == "WSPARTE":
        verdict = f"WSPARTE (małe n: {n_pools} pul)"
    return dict(label="TEST", main_metric=fr["main_metric"], verdict=verdict, nonresponsive_units=nonresp,
                descriptive_only=n_pools < 10, chance_top1=chance, summary={k: v["overall"] for k, v in summary.items()},
                summary_full=summary, per_pool=per_pool, ablation_effect_agreement=agreement, n_pools=n_pools,
                n_neurons=len(eff), scope="para Yi-6B -> Yi-9B; trzy głębokości 24/25/26 (dziecko +16)",
                baseline_accuracy_neg={r: float(np.mean([np.mean(a["base_margin"] > 0) for (rr, _, _), a in data.items() if rr == r]))
                                       for r in ("parent", "child")},
                notes=["bootstrap percentylowy stratyfikowany warstwą przy małej liczbie pul na warstwę jest "
                       "antykonserwatywny — przedziały opisowe",
                       "zgodność efektów ablacji liczona na neuronach (nie pulach) — opisowo"])


# ------------------------------------------------------------------ --check-prompts (lokalnie, tylko tokenizery)
FRESH_BLOCKS = """bicycle workshop;violin maker;kite festival;model railway club;stained glass studio;letterpress shop;
boat builder;rope works;salt mine;copper foundry;fossil gallery;mineral museum;toy museum;map library;poetry cafe;
jazz cellar;folk festival;organ recital;choir rehearsal;comedy club;magic show;circus school;juggling workshop;
fencing club;rowing club;curling rink;bowling alley;mini golf course;go kart track;zip line park;hot spring;mud baths;
salt cave;sauna village;herb garden;rose garden;orchid house;cactus nursery;mushroom farm;goat dairy;alpaca farm;
duck pond;heron colony;seal colony;owl sanctuary;bee museum;insect zoo;reptile house;bonsai exhibit;sculpture park;
mosaic workshop;tapestry museum;lace museum;textile mill;silk farm;candle factory;soap workshop;perfume atelier;
glove maker;hat shop;umbrella shop;button museum;stamp fair;coin fair;antique market;book fair;comic shop;game cafe;
chess club;bridge club;quiz night;karaoke bar;noodle bar;dumpling house;pancake house;waffle stand;cider mill;
brewery tour;tofu workshop;pickle shop;smokehouse;sugar refinery;flour mill;rice terrace;tulip field;lavender farm;
sunflower maze;corn maze;pumpkin patch;berry farm;fishing pier;boat show;kayak rental;surf school;sand dunes;tide pools"""


def stage_check_prompts(args):
    import e3_tasks
    from transformers import AutoTokenizer
    names = [x.strip() for x in FRESH_BLOCKS.replace("\n", "").split(";") if x.strip()]
    if len(names) != len({norm_block(x) for x in names}):
        raise CheckFailed("Powtórzone nazwy bloków")
    excluded = set()
    excluded.update(norm_block(r["block"]) for r in jload(P4DIR / "parent_screen" / "identity.json")["rows"])
    excluded.update(norm_block(b) for b in jload(KB / "P4_FIT_REVISED_READOUT" / "pilot.json")["parent"]["blocks"])
    excluded.update(norm_block(r["block"]) for r in e3_tasks.generate_all() if r["task"] == "sentiment")
    draft = jload(KB / "P4_prompty_propozycja.json")
    for role in ("parent_pred", "child_test"):
        excluded.update(norm_block(r["block"]) for r in draft[role])
    hist = draft.get("historical_sentiment_blocks", [])        # w tym pliku: liczba (24), nie lista
    if isinstance(hist, list):
        excluded.update(norm_block(b if isinstance(b, str) else b.get("block", "")) for b in hist)
    for f in ("parent_pred.json", "child_test.json"):
        excluded.update(norm_block(r["block"]) for r in jload(P4DIR / f))
    keep = [x for x in names if norm_block(x) not in excluded]
    dropped = [x for x in names if norm_block(x) in excluded]
    if len(keep) < 64:
        raise CheckFailed(f"Za mało świeżych bloków po wykluczeniach: {len(keep)}")
    random.Random(20261203).shuffle(keep)
    keep = keep[:64]
    toks = [AutoTokenizer.from_pretrained(Path(args.models_root) / m, local_files_only=True) for m in (PARENT, CHILD)]
    labels = {"pos": ("excellent and enjoyable", " positive", " negative"),
              "neg": ("awful and deeply disappointing", " negative", " positive")}

    def one(tok, word):
        ids = tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise CheckFailed(f"Odpowiedź nie jest jednym tokenem: {word}")
        return ids[0]

    panels = {}
    for role, blocks in (("parent", keep[:32]), ("child", keep[32:])):
        rows = []
        for block in blocks:
            for cls, (desc, correct, wrong) in labels.items():
                text = f"The visit to the {block} was {desc}. The overall sentiment was"
                ids = [t.encode(text, add_special_tokens=False) for t in toks]
                outs = [[one(t, w) for w in (correct, wrong)] for t in toks]
                if ids[0] != ids[1] or outs[0] != outs[1] or outs[0][0] == outs[0][1]:
                    raise CheckFailed(f"Tokenizery różnią się: {text}")
                rows.append(dict(block=block, cls=cls, text=text, correct=correct, wrong=wrong, ids=ids[0],
                                 pos_id=outs[0][0], neg_id=outs[0][1]))
        panels[role] = dict(blocks=blocks, rows=rows)
    tok_sha = {m: sha_file(Path(args.models_root) / m / "tokenizer.json") for m in (PARENT, CHILD)}
    out = dict(label="świeże prompty TEST (zamrożone przed jakimkolwiek przebiegiem modelu)", time=now(),
               seed=20261203, template="The visit to the {block} was {desc}. The overall sentiment was",
               dropped_as_seen=dropped, n_excluded_reference=len(excluded), tokenizer_json_sha256=tok_sha, **panels)
    dst = HERE / "test_panels_fresh.json"
    if dst.exists() and jload(dst)["parent"] != panels["parent"]:
        raise CheckFailed("test_panels_fresh.json już istnieje i różni się")
    jdump(dst, out)
    print(f"test_panels_fresh.json: 64 bloki (32 rodzic / 32 dziecko), odrzucone jako widziane: {dropped}", flush=True)


# ------------------------------------------------------------------ --compare-archive (lokalnie, po pobraniu)
def stage_compare_archive(args):
    """RAW zapisany bezpośrednio vs rekonstrukcja archiwalna (iloczyn archiwum / q@W) na tych samych
    niemaskowanych współrzędnych; per blok, warstwa i ramię. Bez modelu; czyta archiwum P4 na miejscu."""
    src = Path(args.units) if args.units else Path(args.out) / "reproduce12" / "units"
    ref = jload(ref_dir(args) / "repro_ref.json")
    cells = {c["source"]: c for c in ref["cells"]}
    res = {}
    for role in ("parent", "child"):
        shift = 0 if role == "parent" else SHIFT
        for s in ref["source_order"]:
            acc = {f"{t:g}": [0.0, 0.0, 0] for t in THRESHOLDS}
            prod_err = 0.0
            for c in range(N_CHUNKS):
                with np.load(src / role / s / f"chunk{c}.npz", allow_pickle=False) as z:
                    raw, qw, layers = z["raw"], z["qw"], z["layers"]
                for li, layer in enumerate(layers):
                    with np.load(P4DIR / "prospective" / role / f"chunk_{c}" / s / f"L{layer}.npz", allow_pickle=False) as a:
                        wt = np.stack([a[f"b{i}_source_profile"] for i in range(raw.shape[0])])   # (8, 6, ff)
                    prod_err = max(prod_err, float(np.abs(raw[:, :, li] * qw[:, None, li] - wt).max() / max(np.abs(wt).max(), 1e-30)))
                    for t in THRESHOLDS:
                        keep = np.abs(qw[:, li]) > t * np.abs(qw[:, li]).max(axis=1, keepdims=True)    # (8, ff)
                        rec = np.divide(wt, qw[:, None, li], out=np.zeros_like(wt, dtype=np.float64), where=keep[:, None])
                        diff = np.where(keep[:, None], raw[:, :, li] - rec, 0.0)
                        k = acc[f"{t:g}"]
                        k[0] = max(k[0], float(np.abs(diff).max()))
                        k[1] = max(k[1], float(np.abs(np.where(keep[:, None], raw[:, :, li], 0)).max()))
                        k[2] += int(keep.sum())
            res[f"{role}:{s}"] = dict(prod_vs_archive_rel=prod_err, layer_shift=shift, cell_layer=cells[s][role + "_layer"],
                                      unmasked={t: dict(max_abs_diff=v[0], max_abs_raw=v[1], rel=v[0] / max(v[1], 1e-30),
                                                        n_kept=v[2]) for t, v in acc.items()})
    dst = Path(args.out) / "reproduce12" / "COMPARE_ARCHIVE.json"
    jdump(dst, dict(time=now(), label="WALIDACJA: RAW bezpośredni vs rekonstrukcja z archiwum", results=res))
    print("zapisano", dst, flush=True)


# ------------------------------------------------------------------ --make-bundle (lokalnie)
BUNDLE_CODE = [
    "analysis/lineage_yi_pool_test/yi_followup.py",
    "analysis/lineage_yi_pool_test/test_yi_followup.py",
    "analysis/kolejne_B_LINEAGE_20261202/P4_mediatory_yi/run_p4.py",
    "analysis/kolejne_B_LINEAGE_20261202/P4_SENTIMENT_DIRECT_V1/p4_panel_analysis.py",
    "analysis/kolejne_B_LINEAGE_20261202/p4_replikacja_rank.py",
    "analysis/lineage_v5_20261121/synth_writedir_a3/run_synth_normmatched_shared.py",
    "analysis/lineage_v5_20261121/synth_writedir_a3/run_synth_writedir_a3.py",
    "atlas/__init__.py", "atlas/decomp_pron.py", "atlas/decomp_pron_llama.py", "atlas/paper_gen.py",
    "atlas/stream_atlas.py", "atlas/stream_atlas_llama.py", "atlas/stream_redundancy.py", "atlas/tasks.py",
]


def stage_make_bundle(args):
    """Paczka dla poda: tylko wymienione pliki kodu (ścieżki względem laboratorium), zamrożone prompty TEST,
    archive_ref (sprawdzony wobec REF_MANIFEST) i — jeśli istnieje — POOLS_FROZEN. Bez modeli i poświadczeń."""
    import subprocess
    import tarfile
    check_ref(args)
    files = list(BUNDLE_CODE) + ["analysis/lineage_yi_pool_test/test_panels_fresh.json"]
    refd = ref_dir(args)
    files += [str((refd / n).relative_to(LAB)).replace("\\", "/") for n in
              list(jload(refd / "REF_MANIFEST.json")["outputs"]) + ["REF_MANIFEST.json"]]
    for extra in ("POOLS_FROZEN.json", "POOLS_FROZEN.sha256"):
        if (HERE / extra).exists():
            files.append(f"analysis/lineage_yi_pool_test/{extra}")
    try:
        commit = subprocess.run(["git", "-C", str(LAB), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        tracked = list(BUNDLE_CODE) + ["analysis/lineage_yi_pool_test/test_panels_fresh.json",
                                       "analysis/lineage_yi_pool_test/archive_ref/REF_MANIFEST.json"]
        dirty = subprocess.run(["git", "-C", str(LAB), "status", "--porcelain", "--"] + tracked,
                               capture_output=True, text=True).stdout.strip()
    except OSError:
        commit, dirty = None, "git niedostępny"
    if dirty:
        raise CheckFailed(f"Kod/wejścia paczki mają niezacommitowane zmiany: {dirty}")
    man = dict(time=now(), code=CODE_VERSION, git_commit=commit, files={f: sha_file(LAB / f) for f in files})
    dst = Path(args.out) / "yi_runpod_bundle.tar.gz"
    jdump(Path(args.out) / "BUNDLE_MANIFEST.json", man)
    with tarfile.open(dst, "w:gz") as tar:
        for f in files:
            tar.add(LAB / f, arcname=f"lab/{f}")
        tar.add(Path(args.out) / "BUNDLE_MANIFEST.json", arcname="lab/BUNDLE_MANIFEST.json")
    print(f"{dst} ({dst.stat().st_size / 2**20:.1f} MiB), {len(files)} plików, commit {commit}", flush=True)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ("env-check", "check-prompts", "build-ref", "verify-models", "pilot", "reproduce12", "fit-pools",
              "freeze-pools", "test", "compare-archive", "make-bundle"):
        g.add_argument(f"--{m}", action="store_true")
    ap.add_argument("--out", default=str(HERE / "yi_runs"))
    ap.add_argument("--ref", default=None, help="katalog archive_ref (domyślnie obok skryptu)")
    ap.add_argument("--models-root", default=str(LAB / "models"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max-hours", type=float, default=None, help="limit czasu etapu (łagodne zatrzymanie)")
    ap.add_argument("--max-pools-per-layer", type=int, default=16)
    ap.add_argument("--zero-quantile", type=float, default=0.95)
    ap.add_argument("--tau", type=float, default=math.log(1.25))
    ap.add_argument("--pool-size", type=int, default=6)
    ap.add_argument("--pools-per-layer", type=int, default=8)
    # neuron_linked usunięte po recenzji: wspólny losowy kierunek rodzica i dziecka zawyżałby trafienia zaburzeń
    ap.add_argument("--linkage", default="layer_shared", choices=("layer_shared", "independent"))
    ap.add_argument("--main-metric", default="paired_top1_diff_weighted")
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--decision-note", default="")
    ap.add_argument("--frozen", default=None)
    ap.add_argument("--units", default=None)
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    fn = {"env_check": stage_env, "check_prompts": stage_check_prompts, "build_ref": stage_build_ref,
          "verify_models": stage_verify_models, "pilot": stage_pilot, "reproduce12": stage_reproduce12,
          "fit_pools": stage_fit_pools, "freeze_pools": stage_freeze_pools, "test": stage_test,
          "compare_archive": stage_compare_archive, "make_bundle": stage_make_bundle}
    mode = next(k for k in fn if getattr(args, k))
    try:
        fn[mode](args)
    except StopRun as e:
        print(f"ZATRZYMANO: {e} (wznowienie tą samą komendą)", flush=True)
        return 3
    except CheckFailed as e:
        print(f"KONTROLA NIE PRZESZŁA: {e}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
