"""Odtwarza Tabelę 7 (test pul Yi) i porównanie efektów z artykułu LINEAGE v25, bez modeli.

Wejście (względem tego katalogu): ../yi_runs/test/TEST_RESULT.json (macierze podobieństwa per pula),
../POOLS_FROZEN.json, neuron_effects.npz (z extract_neuron_effects.py).
W repozytorium publicznym ścieżki odpowiadają układowi z DO_PAKIETU.md (argument --root).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
ap.add_argument("--effects", default=None)
a = ap.parse_args()
R = Path(a.root)
tp = R / "TEST_RESULT.json" if (R / "TEST_RESULT.json").exists() else R / "yi_runs/test/TEST_RESULT.json"
test = json.loads(tp.read_text(encoding="utf-8"))
pp = test["per_pool"]


def hits(var):
    h = n = 0
    rates = []
    for r in pp:
        M = np.array(r["variants"][var]["similarity"], float)
        hh = sum(int(M[i, i] > np.delete(M[i], i).max()) for i in range(len(M)))
        h += hh; n += len(M); rates.append(hh / len(M))
    return h, n, np.array(rates)


rng = np.random.default_rng(20261203)
layers = np.array([r["layer"] for r in pp])
print("Profile | copy hits | perturbation mean | paired diff | 95% interval (pools resampled within layers) | L24/L25/L26")
for v in ("weighted", "raw_oriented", "raw_unoriented"):
    h, n, abl = hits(v)
    pert = np.mean([hits(f"pert{k}_{v}")[2] for k in range(5)], axis=0)
    diff = abl - pert
    reps = []
    for _ in range(5000):
        reps.append(np.concatenate([rng.choice(diff[layers == l], (layers == l).sum()) for l in (24, 25, 26)]).mean())
    lo, hi = np.quantile(reps, [.025, .975])
    pl = " / ".join(f"{diff[layers == l].mean():+.3f}" for l in (24, 25, 26))
    print(f"{v} | {h}/{n} | {100 * pert.mean():.1f}% | {diff.mean():+.3f} | [{lo:.3f}, {hi:.3f}] | {pl}")
dw = np.mean([r["variants"]["signed_direct_write"]["top1_rate"] for r in pp])
print(f"signed direct write alone: {100 * dw:.1f}%   chance: 1/6")

eff = Path(a.effects) if a.effects else Path(__file__).resolve().parent / "neuron_effects.npz"
if eff.exists():
    z = np.load(eff)
    ep = (z["margins_parent"][:, :, 1] - z["margins_parent"][:, :, 0]).mean(1)
    ec = (z["margins_child"][:, :, 1] - z["margins_child"][:, :, 0]).mean(1)
    flip = np.sign(ep) != np.sign(ec)
    print(f"ablation effects: same sign {(~flip).sum()}/{len(ep)}, Pearson r = {np.corrcoef(ep, ec)[0, 1]:.3f}; "
          f"opposite-sign subset median |effect| parent {np.median(np.abs(ep[flip])):.5f}, child {np.median(np.abs(ec[flip])):.5f}")
