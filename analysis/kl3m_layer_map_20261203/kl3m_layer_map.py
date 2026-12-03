"""KL3M positive control for the weight scan (paper, Section 2).

Parent: alea-institute/kl3m-006-170m-checkpoint-63000 (30 layers).
Child:  alea-institute/kl3m-007-500m-step0 and kl3m-007-500m-checkpoint-15500 (120 layers).

Statistic of Section 2: for each child layer and each parent layer, take the first 256
gate_proj rows, normalise each row (all 576 hidden coordinates, FP64), and average the 256
row-wise cosines between same-index rows. Report, per child layer, the best parent layer,
the winning cosine and its lead over the runner-up. Also report bitwise equality of
layer tensors (child layer j against parent layer j mod 30).

Reads weights only; no forward pass.
Usage: python kl3m_layer_map.py PARENT.safetensors CHILD_STEP0.safetensors CHILD_TRAINED.safetensors [out.json]
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROWS = 256


def load(path):
    f = safe_open(path, "pt")
    keys = list(f.keys())
    n = 1 + max(int(k.split(".")[2]) for k in keys if k.startswith("model.layers."))
    return f, keys, n


def gate_rows(f, layer):
    w = f.get_tensor(f"model.layers.{layer}.mlp.gate_proj.weight")[:ROWS].to(torch.float64)
    return w / w.norm(dim=1, keepdim=True)


def layer_hashes(f, keys, layer):
    pre = f"model.layers.{layer}."
    out = {}
    for k in sorted(x for x in keys if x.startswith(pre)):
        t = f.get_tensor(k).contiguous()
        out[k[len(pre):]] = hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()
    return out


def scan(parent, child):
    pf, pkeys, pn = parent
    cf, ckeys, cn = child
    P = [gate_rows(pf, i) for i in range(pn)]
    pH = [layer_hashes(pf, pkeys, i) for i in range(pn)]
    rows, n_tensor_equal, n_tensor = [], 0, 0
    whole_equal_any = 0
    for j in range(cn):
        C = gate_rows(cf, j)
        cos = [float((C * P[i]).sum(dim=1).mean()) for i in range(pn)]
        order = sorted(range(pn), key=lambda i: -cos[i])
        best, second = order[0], order[1]
        cH = layer_hashes(cf, ckeys, j)
        mapped = j % pn
        eq = sum(cH[k] == pH[mapped].get(k) for k in cH)
        n_tensor_equal += eq
        n_tensor += len(cH)
        if any(cH == pH[i] for i in range(pn)):
            whole_equal_any += 1
        rows.append(dict(child_layer=j, mapped_parent=mapped, best_parent=best,
                         best_cos=cos[best], lead=cos[best] - cos[second],
                         tensors_equal_to_mapped=eq, tensors=len(cH)))
    return dict(
        n_child_layers=cn, n_parent_layers=pn,
        best_is_mapped=sum(r["best_parent"] == r["mapped_parent"] for r in rows),
        min_best_cos=min(r["best_cos"] for r in rows),
        min_lead=min(r["lead"] for r in rows),
        tensors_bitwise_equal_to_mapped=n_tensor_equal, tensors_total=n_tensor,
        whole_layers_bitwise_equal_to_any_parent=whole_equal_any,
        layers=rows)


def main():
    parent = load(sys.argv[1])
    out = dict(statistic=f"mean cosine of first {ROWS} gate_proj rows, all hidden coordinates, FP64",
               step0=scan(parent, load(sys.argv[2])),
               trained=scan(parent, load(sys.argv[3])))
    dest = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(__file__).resolve().parent / "result.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k in ("step0", "trained"):
        s = out[k]
        print(k, f"{s['best_is_mapped']}/{s['n_child_layers']}", f"min cos {s['min_best_cos']:.4f}",
              f"min lead {s['min_lead']:.4f}",
              f"tensors equal {s['tensors_bitwise_equal_to_mapped']}/{s['tensors_total']}",
              f"whole layers equal {s['whole_layers_bitwise_equal_to_any_parent']}")


if __name__ == "__main__":
    main()
