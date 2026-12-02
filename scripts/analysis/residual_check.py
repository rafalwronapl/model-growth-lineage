"""EKSPLORACYJNE (02.12.2026): czy reszta gamma_neuron - gamma_matched przenosi sie z rodzica na kopie?
Tylko odczyt istniejacego pliku wynikow, bez modeli. Zarzut recenzji Neona do LINEAGE v19 (sekcja 5.1)."""
import json, re, random, math, sys
src = sys.argv[1] if len(sys.argv) > 1 else "results/controls_a3/WYNIK_NORMMATCHED_SHARED.json"  # public package: path as argument (lab original: analysis/lineage_v5_20261121/synth_writedir_a3/normmatched_shared/WYNIK_NORMMATCHED_SHARED.json)
d = json.load(open(src, encoding="utf-8"))
cells = d["cells"]; k = d["n_draws"]
def pear(x, y):
    n = len(x); mx = sum(x)/n; my = sum(y)/n
    sxy = sum((a-mx)*(b-my) for a, b in zip(x, y))
    sxx = sum((a-mx)**2 for a in x); syy = sum((b-my)**2 for b in y)
    return sxy/math.sqrt(sxx*syy) if sxx > 0 and syy > 0 else float("nan")
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v)
    for i, j in enumerate(o): r[j] = i
    return r
def spear(x, y): return pear(rank(x), rank(y))
def neuron(c): return re.search(r"L\d+N\d+", c["cell_id"]).group(0)
def analyse(cs, label):
    pe = [c["g_par_exact"] for c in cs]; ce = [c["g_chi_exact"] for c in cs]
    pc = [c["g_par_ctrl"] for c in cs]; cc = [c["g_chi_ctrl"] for c in cs]
    rp = [a-b for a, b in zip(pe, pc)]; rc = [a-b for a, b in zip(ce, cc)]
    out = {"n_cells": len(cs), "n_neurons": len({neuron(c) for c in cs}),
           "r_exact_copy": pear(pe, ce), "r_ctrl_ctrl": pear(pc, cc),
           "r_within_parent_exact_vs_ctrl": pear(pe, pc), "r_within_child_exact_vs_ctrl": pear(ce, cc),
           "r_residual_parent_vs_child": pear(rp, rc), "rho_residual_parent_vs_child": spear(rp, rc),
           "sd_residual_parent": (sum((x-sum(rp)/len(rp))**2 for x in rp)/(len(rp)-1))**.5,
           "sd_residual_child": (sum((x-sum(rc)/len(rc))**2 for x in rc)/(len(rc)-1))**.5,
           "sd_exact_parent": (sum((x-sum(pe)/len(pe))**2 for x in pe)/(len(pe)-1))**.5,
           "sd_ctrl_parent": (sum((x-sum(pc)/len(pc))**2 for x in pc)/(len(pc)-1))**.5,
           "median_abs_residual_parent": sorted(abs(x) for x in rp)[len(rp)//2],
           "median_abs_residual_diff_parent_child": sorted(abs(a-b) for a, b in zip(rp, rc))[len(rp)//2]}
    # permutacja: losowe przypisanie komorek dziecka do komorek rodzica
    rng = random.Random(0); obs = out["r_residual_parent_vs_child"]; ge = 0; N = 20000
    for _ in range(N):
        s = rc[:]; rng.shuffle(s)
        if pear(rp, s) >= obs: ge += 1
    out["perm_p_one_sided"] = (ge+1)/(N+1)
    # bootstrap klastrowy po neuronach
    groups = {}
    for i, c in enumerate(cs): groups.setdefault(neuron(c), []).append(i)
    keys = list(groups); bs = []
    for _ in range(5000):
        idx = [i for g in (rng.choice(keys) for _ in keys) for i in groups[g]]
        v = pear([rp[i] for i in idx], [rc[i] for i in idx])
        if v == v: bs.append(v)
    bs.sort(); out["residual_r_ci95_cluster_bootstrap"] = [bs[int(.025*len(bs))], bs[int(.975*len(bs))]]
    # kontrola: reszta pojedynczego losowania wzgledem sredniej pozostalych (ten sam u w obu modelach)
    dr = []
    for i in range(k):
        a = [c["g_par_draws"][i] - sum(c["g_par_draws"][j] for j in range(k) if j != i)/(k-1) for c in cs]
        b = [c["g_chi_draws"][i] - sum(c["g_chi_draws"][j] for j in range(k) if j != i)/(k-1) for c in cs]
        dr.append(pear(a, b))
    out["r_residual_of_single_shared_random_draw_parent_vs_child"] = dr
    out["median_abs_single_draw_residual_parent"] = sorted(abs(c["g_par_draws"][0] - sum(c["g_par_draws"][1:])/(k-1)) for c in cs)[len(cs)//2]
    # regresja: ile wariancji gamma kopii tlumaczy kontrola dziecka, a ile neuron rodzica
    out["R2_child_exact_from_child_ctrl"] = pear(ce, cc)**2
    out["R2_child_exact_from_parent_exact"] = pear(ce, pe)**2
    out["R2_child_exact_from_parent_ctrl"] = pear(ce, pc)**2
    print(label, json.dumps(out, indent=1)); return out
res = {"source": src, "label": "EKSPLORACYJNE", "all": analyse(cells, "ALL"),
       "no_L63": analyse([c for c in cells if c["layer_child"] != 63], "NO_L63")}
json.dump(res, open(sys.argv[2] if len(sys.argv) > 2 else "residual_check_rerun.json", "w", encoding="utf-8"), indent=1)  # public package: output path as argument
