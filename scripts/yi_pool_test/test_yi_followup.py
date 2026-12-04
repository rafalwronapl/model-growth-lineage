"""Testy syntetyczne yi_followup.py bez Yi: maleńka para Llama (rodzic 8 warstw, dziecko DUS 12 warstw,
przesunięcie 4 jak Yi 16) z archiwalnego run_p4._tiny_models. Sprawdzają: zgodność bazy z archiwalnym
atlas.decomp_pron.base_pass, osiągalność i wartości zapisu RAW wobec niezależnych hooków HF, tożsamość iloczynu,
zerową interwencję i kontrolę czułości, wznawianie po przerwaniu (bitowo), determinizm, kolejność kandydatów,
dobór pul, blokadę --test, ścieżkę bf16. Urządzenie: YI_TEST_DEVICE (domyślnie cpu; na podzie: cuda).
Uruchomienie: python -m pytest -q test_yi_followup.py"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yi_followup as Y  # noqa: E402

DEV = os.environ.get("YI_TEST_DEVICE", "cpu")
TSHIFT = 4
TDEPTHS = (4, 5)
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    AR = Y.arch()[0]
    td = tmp_path_factory.mktemp("tiny")
    _, _, pd, cd = AR._tiny_models(td)
    return dict(parent=pd, child=cd)


def tiny_rows(n_chunks=2, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_chunks * 8):
        T = int(rng.integers(5, 9))
        for cls in ("pos", "neg"):
            ids = [int(x) for x in rng.integers(10, 97, T)]
            rows.append(dict(text=f"b{b}{cls}", ids=ids, block=f"b{b}", cls=cls,
                             pos_id=5 if cls == "pos" else 9, neg_id=9 if cls == "pos" else 5))
    return rows


def tol():
    return Y.TOLS["fp32"]


def log(*a):
    pass


def test_base_pass_matches_archive(tiny, tmp_path):
    Y.torch_setup(DEV)
    _, DP, DL, _, _ = Y.arch()
    rows = tiny_rows(1)
    tl = [4, 5]
    Sa = DL.StreamL(tiny["parent"])
    Ca = DP.base_pass(Sa, rows, tl, {l: [] for l in tl}, dict(_key="k", _model="tiny", n_ctrl=0), tmp_path / "a.pt")
    S = Y.make_stream(tiny["parent"], DEV, "fp32", cache_from=5)
    C = Y.base_pass_dev(S, rows, tl)
    sc = float(Ca["hfin"].abs().max())
    for l in Ca["hin"]:
        assert torch.allclose(C["hin"][l].cpu(), Ca["hin"][l], atol=1e-5 * sc)
    for l in Ca["act"]:
        assert torch.allclose(C["act"][l].cpu(), Ca["act"][l], atol=1e-5 * float(Ca["act"][l].abs().max()))
    for l in Ca["kv"]:
        for T in Ca["kv"][l]:
            for a, b in zip(C["kv"][l][T], Ca["kv"][l][T]):
                assert torch.allclose(a.cpu(), b, atol=1e-5 * float(b.abs().max()))
    assert torch.allclose(C["margin_base"].cpu(), Ca["margin_base"], atol=1e-4)
    assert C["by"] == Ca["by"]


def unit_inputs(S, C, rows, src_layer, neuron, key="TEST|k"):
    _, _, _, AN, _ = Y.arch()
    neg = [i for i, r in enumerate(rows) if r["cls"] == "neg"]
    index = torch.tensor(neg, device=S.dev)
    q = Y.readout_q(S, C, index)
    delta = -C["act"][src_layer][index, neuron, None].float() * S.down_col(src_layer, neuron).to(S.dev)[None]
    g, audit = Y.ghosts_new(q, delta, key, AN)
    return q, delta, g, audit


@pytest.mark.parametrize("role", ["parent", "child"])
def test_raw_matches_independent_hf_hooks(tiny, role):
    """RAW (act_arm - act_sham na wejściu down_proj) z workera = niezależny przebieg HF z hookami (obie role)."""
    from transformers import LlamaForCausalLM
    Y.torch_setup(DEV)
    rows = tiny_rows(1)
    src = 4 if role == "parent" else 4 + TSHIFT
    L = 8 if role == "parent" else 12
    down = list(range(src + 1, L))
    S = Y.make_stream(tiny[role], DEV, "fp32", cache_from=src + 1)
    C = Y.base_pass_dev(S, rows, [src, src + 1])
    q, delta, g, audit = unit_inputs(S, C, rows, src, 7)
    assert audit["count"] == 5 * 8
    out, chk = Y.measure_unit(S, C, rows, src, q, delta, g, "raw", tol())
    M = LlamaForCausalLM.from_pretrained(tiny[role], torch_dtype=torch.float32, attn_implementation="eager").eval()
    neg = [i for i, r in enumerate(rows) if r["cls"] == "neg"]
    caps = {}

    def pre(l):
        def f(mod, args):
            caps[l] = args[0][0, -1].detach().clone()
        return f

    hs = [M.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre(l)) for l in down]
    add = {}

    def fh(mod, inp, outp):
        if "v" not in add:
            return outp
        o = outp[0] if isinstance(outp, tuple) else outp
        o = o.clone()
        o[0, -1] += add["v"]
        return (o,) + tuple(outp[1:]) if isinstance(outp, tuple) else o

    hs.append(M.model.layers[src].register_forward_hook(fh))
    worst = 0.0
    with torch.no_grad():
        for b in (0, 3, 7):
            ids = torch.tensor([rows[neg[b]]["ids"]])
            add.clear()
            M(ids)
            clean = {l: caps[l].clone() for l in caps}
            for arm, vec in ((0, delta[b].cpu()), (1, g[0][b].cpu())):
                add["v"] = vec
                M(ids)
                for li, l in enumerate(down):
                    hf = (caps[l] - clean[l]).numpy()
                    mine = out["raw"][b, arm, li]
                    worst = max(worst, float(np.abs(hf - mine).max() / max(np.abs(hf).max(), 1e-12)))
    for h in hs:
        h.remove()
    assert worst < 2e-3, worst
    # iloczyn = RAW * qW dokładnie, w tym samym przejściu; qW = q @ W_down warstwy
    assert np.array_equal(out["prod"], out["raw"] * out["qw"][:, None])
    S.load(src + 2)
    w = S.layer.mlp.down_proj.weight
    assert np.allclose(out["qw"][2, 1], (q[2:3] @ w)[0].detach().cpu().numpy(), rtol=0, atol=1e-6 * float(np.abs(out["qw"]).max()))
    assert chk["zero_max_abs"] <= Y.TOLS["fp32"]["zero"] * (1 + chk["act_scale"]) and chk["nonzero_response"]
    assert np.abs(out["margins"][:, Y.ZERO] - out["margins"][:, Y.SHAM]).max() <= 1e-5
    assert list(out["layers"]) == down


def test_zero_delta_fails_sensitivity_check(tiny):
    Y.torch_setup(DEV)
    rows = tiny_rows(1)
    S = Y.make_stream(tiny["parent"], DEV, "fp32")
    C = Y.base_pass_dev(S, rows, [4, 5])
    q, delta, g, _ = unit_inputs(S, C, rows, 4, 7)
    z = torch.zeros_like(delta)
    with pytest.raises(Y.CheckFailed, match="niezerowej"):
        Y.measure_unit(S, C, rows, 4, q, z, [z] * 5, "sums", tol())


def run_units(tiny, out, role, rows, units, stop_after=None, counter=None):
    shift = 0 if role == "parent" else TSHIFT
    S = Y.make_stream(tiny[role], DEV, "fp32", cache_from=min(TDEPTHS) + shift + 1)
    _, _, _, AN, _ = Y.arch()

    def arms_fn(name, c, q, delta):
        l, n = Y.parse_addr(name)
        g, audit = Y.ghosts_new(q, delta, f"TEST|{l}|N{n}", AN)
        return q, delta, g, dict(geometry=audit)

    us = [(f"L{l}N{n}", l + shift, n) for l, n in units]
    prog = Y.Progress(log, 2 * len(us), role)
    return Y.run_role_units(S, role, Y.chunks_of(rows, 2), us, arms_fn, "sums", out / "units", out / "cache",
                            [x + shift for x in TDEPTHS], dict(model=role), tol(), log, prog, out,
                            stop_after=stop_after, counter=counter, require_nonzero=False)


def unit_arrays(root):
    res = {}
    for f in sorted(Path(root).rglob("chunk*.npz")):
        with np.load(f, allow_pickle=False) as z:
            res[str(f.relative_to(root))] = {k: z[k] for k in z.files if k != "meta"}
    return res


def test_resume_bitwise_and_determinism(tiny, tmp_path):
    Y.torch_setup(DEV)
    rows = tiny_rows(2)
    units = [(4, 7), (4, 50), (5, 30)]
    a, b = tmp_path / "a", tmp_path / "b"
    run_units(tiny, a, "parent", rows, units)
    cnt = [0]
    with pytest.raises(Y.StopRun):
        run_units(tiny, b, "parent", rows, units, stop_after=2, counter=cnt)
    first = {str(f): Y.sha_file(f) for f in (b / "units").rglob("*.npz")}
    assert len(first) == 2 and not list((b / "units").rglob("*.tmp"))
    run_units(tiny, b, "parent", rows, units)                      # wznowienie tą samą komendą
    assert all(Y.sha_file(f) == h for f, h in first.items())         # zapisane jednostki nietknięte
    A, B = unit_arrays(a / "units"), unit_arrays(b / "units")
    assert A.keys() == B.keys() and len(A) == 6
    for k in A:
        for name in A[k]:
            assert np.array_equal(A[k][name], B[k][name]), (k, name)   # przerwany+wznowiony = nieprzerwany


def test_stale_unit_detected(tiny, tmp_path):
    Y.torch_setup(DEV)
    rows = tiny_rows(2)
    run_units(tiny, tmp_path, "parent", rows, [(4, 7)])
    rows2 = [dict(r) for r in rows]
    rows2[1] = dict(rows2[1], ids=rows2[1]["ids"][::-1])
    with pytest.raises(Y.CheckFailed):
        run_units(tiny, tmp_path, "parent", rows2, [(4, 7)])


def test_candidate_order_and_identification(tiny, tmp_path):
    """Pule: macierz w zamrożonej kolejności kandydatów; permutacja kolejności permutuje macierz zgodnie."""
    Y.torch_setup(DEV)
    rows = tiny_rows(2)
    pool = [7, 10, 50, 60]
    for role in ("parent", "child"):
        run_units(tiny, tmp_path, role, rows, [(4, n) for n in pool])
    fr = dict(pools={"4": [pool]}, chunks=2, main_metric="paired_top1_diff_weighted")
    r1 = Y.analyze_test(tmp_path / "units", fr, n_boot=200)
    perm = [2, 0, 3, 1]
    fr2 = dict(fr, pools={"4": [[pool[i] for i in perm]]})
    r2 = Y.analyze_test(tmp_path / "units", fr2, n_boot=200)
    M1 = np.array(r1["per_pool"][0]["variants"]["weighted"]["similarity"], float)
    M2 = np.array(r2["per_pool"][0]["variants"]["weighted"]["similarity"], float)
    assert np.allclose(M1[np.ix_(perm, perm)], M2)
    assert r1["per_pool"][0]["variants"]["weighted"]["top1_rate"] == r2["per_pool"][0]["variants"]["weighted"]["top1_rate"]
    assert set(r1["summary"]) >= {"paired_top1_diff_weighted", "top1_raw_unoriented", "top1_signed_direct_write"}
    assert r1["ablation_effect_agreement"]["all"]["n"] == 4


def test_copy_stats_ties_and_ranks():
    M = np.array([[1.0, 1.0, 0.2], [0.1, 0.9, 0.3], [0.5, 0.6, 0.4]])
    h, r = Y.copy_stats(M)
    assert h.tolist() == [0.0, 1.0, 0.0]          # remis w wierszu 0 = brak trafienia
    assert r.tolist() == [2.0, 1.0, 3.0]          # ranga pesymistyczna


def test_build_pools_constraints():
    rng = np.random.default_rng(3)
    mp = rng.normal(0, 1, 500) * np.exp(rng.normal(0, 1, 500))
    mc = mp * np.exp(rng.normal(0, 0.1, 500)) * np.where(rng.random(500) < 0.1, -1, 1)
    a = Y.build_pools(mp, mc, [0, 1, 2], 0.8, np.log(1.25), 4, 6)
    b = Y.build_pools(mp, mc, [0, 1, 2], 0.8, np.log(1.25), 4, 6)
    assert a["pools"] == b["pools"] and len(a["pools"]) > 0
    thr_p, thr_c = np.quantile(np.abs(mp), 0.8), np.quantile(np.abs(mc), 0.8)
    used = [n for p in a["pools"] for n in p]
    assert len(used) == len(set(used)) and not {0, 1, 2} & set(used)
    for p in a["pools"]:
        assert len({np.sign(mp[n]) for n in p}) == 1 and len({np.sign(mc[n]) for n in p}) == 1
        for i in p:
            assert abs(mp[i]) >= thr_p and abs(mc[i]) >= thr_c
            for j in p:
                assert max(abs(np.log(abs(mp[i]) / abs(mp[j]))), abs(np.log(abs(mc[i]) / abs(mc[j])))) <= np.log(1.25) + 1e-12
    for s in a["stats"]:
        assert s["max_rel_diff_parent"] <= 0.25 + 1e-9 and s["max_rel_diff_child"] <= 0.25 + 1e-9


def test_test_mode_blocked_without_freeze(tmp_path):
    args = argparse.Namespace(frozen=str(tmp_path / "POOLS_FROZEN.json"), out=str(tmp_path))
    with pytest.raises(Y.CheckFailed, match="zablokowany"):
        Y.frozen_pools_gate(args)
    f = tmp_path / "POOLS_FROZEN.json"
    f.write_text(json.dumps(dict(frozen=True)), encoding="utf-8")
    (tmp_path / "POOLS_FROZEN.sha256").write_text("0" * 64 + "  POOLS_FROZEN.json\n", encoding="utf-8")
    with pytest.raises(Y.CheckFailed, match="niezgodny"):
        Y.frozen_pools_gate(args)
    f.write_text(json.dumps(dict(frozen=False)), encoding="utf-8")
    (tmp_path / "POOLS_FROZEN.sha256").write_text(Y.sha_file(f) + "  POOLS_FROZEN.json\n", encoding="utf-8")
    with pytest.raises(Y.CheckFailed, match="zamrożony"):
        Y.frozen_pools_gate(args)
    f.write_text(json.dumps(dict(frozen=True, fit_result_sha256="x", test_panels_sha256="x", pilot_result_sha256="x")),
                 encoding="utf-8")
    (tmp_path / "POOLS_FROZEN.sha256").write_text(Y.sha_file(f) + "  POOLS_FROZEN.json\n", encoding="utf-8")
    with pytest.raises(Y.CheckFailed, match="pilot"):           # brak PASS pilota
        Y.frozen_pools_gate(args)
    Y.jdump(tmp_path / "pilot" / "PILOT_RESULT.json", dict(status="PASS"))
    with pytest.raises(Y.CheckFailed, match="FIT_RESULT"):       # brak/niezgodny wynik pilota FIT
        Y.frozen_pools_gate(args)


def test_profile_layout_matches_archive_concatenation():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(6, 3, 5))
    p = Y.as_profile(dict(prod_sum=s, direct=rng.normal(size=(8, Y.N_ARMS))), "prod_sum")
    assert np.array_equal(p["sums"], np.concatenate([s[:, i] for i in range(3)], axis=1))
    assert p["direct"].shape == (8, 6)


def test_bf16_path_runs(tiny):
    Y.torch_setup(DEV)
    rows = tiny_rows(1)
    S = Y.make_stream(tiny["parent"], DEV, "bf16")
    C = Y.base_pass_dev(S, rows, [4, 5])
    q, delta, g, _ = unit_inputs(S, C, rows, 4, 7)
    out, chk = Y.measure_unit(S, C, rows, 4, q, delta, g, "sums", Y.TOLS["bf16"])
    assert np.isfinite(out["prod_sum"]).all() and chk["nonzero_response"]
    assert S.layer.mlp.down_proj.weight.dtype == torch.bfloat16
