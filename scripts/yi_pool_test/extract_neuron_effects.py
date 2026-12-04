"""Wyciąga z profiles_total_{parent,child}.npz (po 883 MB) mały plik neuron_effects.npz do pakietu publicznego:
marginesy 9 ramion (32 prompty) i zapisy bezpośrednie (32 x 9) dla 276 neuronów testu pul, bez profili.
Uruchomienie z katalogu laboratorium: python analysis/lineage_yi_pool_test/pakiet/extract_neuron_effects.py
"""
import json
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parent.parent
frz = json.loads((F / "POOLS_FROZEN.json").read_text(encoding="utf-8"))
zp = np.load(F / "yi_runs/test/profiles_total_parent.npz")
zc = np.load(F / "yi_runs/test/profiles_total_child.npz")
layer, neuron, mp, mc, dp, dc = [], [], [], [], [], []
for l, pools in frz["pools"].items():
    for p in pools:
        for n in p:
            k = f"L{l}N{n}"
            layer.append(int(l)); neuron.append(int(n))
            mp.append(zp[k + "_margins"]); mc.append(zc[k + "_margins"])
            dp.append(zp[k + "_direct"]); dc.append(zc[k + "_direct"])
out = F / "pakiet" / "neuron_effects.npz"
np.savez_compressed(out, parent_layer=np.array(layer), neuron=np.array(neuron),
                    margins_parent=np.stack(mp), margins_child=np.stack(mc),
                    direct_parent=np.stack(dp), direct_child=np.stack(dc),
                    arms=np.array(["sham", "ablation", "pert0", "pert1", "pert2", "pert3", "pert4", "zero", "half"]))
print(out, out.stat().st_size, "bytes")
