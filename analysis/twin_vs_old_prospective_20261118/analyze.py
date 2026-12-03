"""Twin-vs-old prospective test, ANALYSIS (rules of PREREG.md, rounds 1-3; nothing tuned after the run).
Inputs: prediction.json (frozen), result_Qwen2.5-32B.json, result_Qwen2.5-14B.json. Output: result.json + RESULT.md (atomic).
  python analysis/twin_vs_old_prospective_20261118/analyze.py
  python analysis/twin_vs_old_prospective_20261118/analyze.py --selftest   (synthetic data, no files read/written except stdout)
Definitions (per pair, rows = fresh rows of the task restricted to eval_cls if set; class-balanced mean otherwise):
  e(x) = mean over rows of margin(x) - margin(base); s = frozen sign; CI = 95% block bootstrap (B=2000, seed 0).
  D = s(e_tw - e_old) -> TWIN / OLD / TIE.  u = s e_tw / (s e_old + s e_tw), only if |e_old|+|e_tw| >= 0.10 and CI(s(e_old+e_tw)) > 0 (H4).
  R = s e_both / (s e_old + s e_tw) for pairs with u and |e_both| >= 0.05.  Q = s(e_old+e_tw) / s e_parent if |e_parent| >= 0.10 and CI(e_parent) excludes 0.
  carries(x) = CI(s e_x) > 0 and |e_x| >= 0.05; fake test unit = pair (sign test twin carries vs mean fake carry rate).
Primary (B3 + round 3): one-sided permutation Spearman rho(dgate, u) (10 000 perms, seed 20261118):
  n_u < 10 -> UNDERPOWERED; rho_all >= 0.40 and p < 0.05: group A n_u < 8 -> A_UNDERPOWERED, rho_A >= 0.40 -> GATE_PREDICTS_SHARE,
  else REPLICATES_TEST_I_ONLY; rho_all <= 0 -> NOT_SUPPORTED; else WEAK. Clean stratum, one-entry-per-neuron, within-task permutation: reported.
"""
import sys, json, os, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
B_BOOT, SEED_PERM, N_PERM = 2000, 20261118, 10000


def boot_ci(x, blocks, B=B_BOOT, seed=0, cls=None):
    """Block bootstrap; cls given -> each replicate uses the same class-balanced mean as the point estimate (review R3)."""
    x = np.asarray(x, float); blocks = np.asarray(blocks); ub = np.unique(blocks); rng = np.random.default_rng(seed)
    idx = {b: np.where(blocks == b)[0] for b in ub}; ms = []; cl = None if cls is None else np.asarray(cls)
    for _ in range(B):
        pick = rng.choice(ub, len(ub)); ii = np.concatenate([idx[b] for b in pick])
        if cl is None: ms.append(x[ii].mean())
        else:
            cc = cl[ii]; ms.append(np.mean([x[ii][cc == k].mean() for k in np.unique(cc)]))
    return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def balanced_mean(d, cls):
    cls = np.asarray(cls); return float(np.mean([d[cls == c].mean() for c in np.unique(cls)]))


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x, y, groups=None, n=N_PERM, seed=SEED_PERM):
    x, y = np.asarray(x, float), np.asarray(y, float); r0 = spearman(x, y); rng = np.random.default_rng(seed); k = 0
    for _ in range(n):
        if groups is None: xp = rng.permutation(x)
        else:
            xp = x.copy(); g = np.asarray(groups)
            for gg in np.unique(g): m = g == gg; xp[m] = rng.permutation(x[m])
        k += spearman(xp, y) >= r0
    return r0, (k + 1) / (n + 1)


def ratio_verdict(vals, lo_in=0.8, hi_in=1.25, lo_ci=0.67, hi_ci=1.5):
    vals = np.asarray(vals, float)
    if len(vals) < 6: return dict(verdict='UNDERPOWERED', n=len(vals))
    rng = np.random.default_rng(0); med = float(np.median(vals))
    bs = [np.median(rng.choice(vals, len(vals))) for _ in range(B_BOOT)]; ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    if lo_in <= med <= hi_in and lo_ci <= ci[0] and ci[1] <= hi_ci: v = 'ADDITIVE'
    elif med > hi_in and ci[0] > hi_in: v = 'SUPERADDITIVE'
    elif med < lo_in and ci[1] < lo_in: v = 'SUBADDITIVE'
    else: v = 'INCONCLUSIVE'
    return dict(verdict=v, n=len(vals), median=med, ci=ci)


def pair_stats(c, M32, M14, rows32, rows14):
    t = c['task']; s = c['sign']
    def sel(rows): return [i for i, r in enumerate(rows) if r['task'] == t and (not c['eval_cls'] or r['cls'] == c['eval_cls'])]
    def eff(M, rows, lab):
        ix = sel(rows); b = dict(zip(M[f'{t}|base']['row'], M[f'{t}|base']['m'])); v = dict(zip(M[f'{t}|{lab}']['row'], M[f'{t}|{lab}']['m']))
        d = np.array([v[i] - b[i] for i in ix]); cls = [rows[i]['cls'] for i in ix]; blk = [rows[i]['block'] for i in ix]
        e = float(d.mean()) if c['eval_cls'] else balanced_mean(d, cls)
        return e, d, blk
    eo, do, blk = eff(M32, rows32, f'old|{c["old"]}'); et, dt, _ = eff(M32, rows32, f'twin|{c["twin"]}')
    eb, db, _ = eff(M32, rows32, f'both|{c["old"]}+{c["twin"]}')
    cl_rows = [rows32[i]['cls'] for i in sel(rows32)]; bal = None if c['eval_cls'] else cl_rows
    D = s * (dt - do); ci = boot_ci(D, blk, cls=bal); cmp = 'TWIN' if ci[0] > 0 else 'OLD' if ci[1] < 0 else 'TIE'
    def carries(e, d): lo, hi = boot_ci(s * d, blk, cls=bal); return bool(lo > 0 and abs(e) >= 0.05)
    fk = [carries(*eff(M32, rows32, f'fake|{f["child"]}')[:2]) for f in c['fakes']]
    sum_ci = boot_ci(s * (do + dt), blk, cls=bal); u = R = Q = None
    if abs(eo) + abs(et) >= 0.10 and sum_ci[0] > 0:
        den = s * eo + s * et; u = s * et / den
        if abs(eb) >= 0.05: R = s * eb / den
    ep = None
    if M14 is not None:
        ep, dp, bp = eff(M14, rows14, f'parent|{c["parent"]}')
        cl14 = None if c['eval_cls'] else [rows14[i]['cls'] for i in sel(rows14)]; cip = boot_ci(dp, bp, cls=cl14)
        if abs(ep) >= 0.10 and (cip[0] > 0 or cip[1] < 0) and u is not None: Q = (s * eo + s * et) / (s * ep)
    return dict(pair=f'{t}|{c["parent"]}', group=c['group'], stratum=c['stratum'], dgate=c['dgate'], ddown=c.get('ddown'),
                e_old=eo, e_twin=et, e_both=eb, e_parent=ep, cmp=cmp, D_ci=ci, twin_carries=carries(et, dt),
                fake_carry_rate=float(np.mean(fk)), u=u, R=R, Q=Q, predicted=c['predicted_carrier'])


def verdict(ps):
    U = [p for p in ps if p['u'] is not None]
    out = dict(n_u=len(U))
    if len(U) < 10: out['verdict'] = 'UNDERPOWERED'; return out
    r, p = perm_p([q['dgate'] for q in U], [q['u'] for q in U]); out.update(rho_all=r, p_all=p)
    A = [q for q in U if q['group'] == 'A_prospective']; out['n_u_A'] = len(A)
    rA = spearman([q['dgate'] for q in A], [q['u'] for q in A]) if len(A) >= 3 else None; out['rho_A'] = rA
    if r >= 0.40 and p < 0.05:
        out['verdict'] = 'A_UNDERPOWERED' if len(A) < 8 else ('GATE_PREDICTS_SHARE' if rA >= 0.40 else 'REPLICATES_TEST_I_ONLY')
    elif r <= 0: out['verdict'] = 'NOT_SUPPORTED'
    else: out['verdict'] = 'WEAK'
    C = [q for q in U if q['stratum'] == 'clean']
    out['rho_clean'] = spearman([q['dgate'] for q in C], [q['u'] for q in C]) if len(C) >= 3 else None; out['n_u_clean'] = len(C)
    out['rho_within_task'], out['p_within_task'] = perm_p([q['dgate'] for q in U], [q['u'] for q in U], groups=[q['pair'].split('|')[0] for q in U])
    best = {}
    for q in U:
        n = q['pair'].split('|')[1]
        if n not in best or abs(q['e_parent'] or 0) > abs(best[n]['e_parent'] or 0): best[n] = q
    o = list(best.values()); out['rho_one_per_neuron'] = spearman([q['dgate'] for q in o], [q['u'] for q in o]); out['n_one_per_neuron'] = len(o)
    out['rho_down_secondary'] = spearman([q['ddown'] for q in U], [q['u'] for q in U]) if all(q['ddown'] is not None for q in U) else None
    return out


def descriptive(ps):
    dec = [p for p in ps if p['cmp'] != 'TIE']; tw = sum(p['cmp'] == 'TWIN' for p in dec)
    acc0 = sum((p['dgate'] > 0) == (p['cmp'] == 'TWIN') for p in dec); acc7 = sum((p['dgate'] > -0.07) == (p['cmp'] == 'TWIN') for p in dec)
    pos = [p['dgate'] for p in dec if p['cmp'] == 'TWIN']; neg = [p['dgate'] for p in dec if p['cmp'] == 'OLD']
    auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])) if pos and neg else None
    sign = sum(p['twin_carries'] > p['fake_carry_rate'] for p in ps); worse = sum(p['twin_carries'] < p['fake_carry_rate'] for p in ps)
    ps_sign = sum(math.comb(sign + worse, k) for k in range(sign, sign + worse + 1)) / 2 ** (sign + worse) if sign + worse else None
    Rv = [p['R'] for p in ps if p['R'] is not None]; Qv = [p['Q'] for p in ps if p['Q'] is not None]
    return dict(n_decided=len(dec), twin=tw, old=len(dec) - tw, ties=len(ps) - len(dec), majority_rate=max(tw, len(dec) - tw) / len(dec) if dec else None,
                acc_dgate0=acc0, acc_dgate_m007=acc7, auc=auc, reference='Test I: 11/15 at majority 0.60',
                fake_sign_test=dict(twin_better=sign, twin_worse=worse, p_one_sided=ps_sign),
                additivity_R=ratio_verdict(Rv), sum_vs_parent_Q=ratio_verdict(Qv, 0.67, 1.5, 0.67, 1.5))


def run(P, M32, M14):
    pairs = [c for c in P['pairs'] if c.get('evaluable')]
    ps = [pair_stats(c, M32['margins'], M14['margins'] if M14 else None, M32['rows'], M14['rows'] if M14 else None) for c in pairs]
    return dict(primary=verdict(ps), descriptive=descriptive(ps), pairs=ps)


def selftest():
    rng = np.random.default_rng(1); pairs = []; rows = []; M = {}
    for k in range(14):
        t = f't{k}'; dg = rng.uniform(-0.4, 0.1); share = 1 / (1 + math.exp(-10 * (dg + 0.1)))
        for i in range(30): rows.append(dict(task=t, block=f'b{i % 10}', cls='a'))
        ix = [i for i, r in enumerate(rows) if r['task'] == t]
        c = dict(task=t, parent=f'L40N{k}', old=f'L56N{k}', twin=f'L56N{k + 13824}', sign=1, eval_cls=None, group='A_prospective' if k < 9 else 'B',
                 stratum='clean' if k < 6 else 'twin_seen', dgate=dg, ddown=dg, predicted_carrier='OLD', evaluable=True,
                 fakes=[dict(child=f'L56N{20000 + 3 * k + j}') for j in range(3)])
        pairs.append(c)
        def put(lab, mu): M[f'{t}|{lab}'] = dict(row=ix, m=list(mu + rng.normal(0, 0.05, len(ix))))
        put('base', 0.0); put(f'old|{c["old"]}', 0.5 * (1 - share)); put(f'twin|{c["twin"]}', 0.5 * share); put(f'both|{c["old"]}+{c["twin"]}', 0.5)
        for f in c['fakes']: put(f'fake|{f["child"]}', 0.0)
    M14 = {k.replace('old|L56', 'parent|L40'): v for k, v in M.items() if k.endswith('|base') or '|old|' in k}
    for c in pairs: M14[f'{c["task"]}|parent|{c["parent"]}'] = dict(row=M[f'{c["task"]}|base']['row'], m=[0.5] * 30)
    r = run(dict(pairs=pairs), dict(margins=M, rows=rows), dict(margins=M14, rows=rows))
    print(json.dumps(r['primary'], indent=1)); print(json.dumps({k: v for k, v in r['descriptive'].items()}, indent=1, default=str))
    assert r['primary']['verdict'] in ('GATE_PREDICTS_SHARE', 'REPLICATES_TEST_I_ONLY', 'A_UNDERPOWERED'), r['primary']
    assert r['descriptive']['additivity_R']['verdict'] == 'ADDITIVE'
    print('SELFTEST OK')


def main():
    if '--selftest' in sys.argv: return selftest()
    import hashlib
    txt = (HERE / 'prediction.json').read_text(encoding='utf-8')
    psha = (HERE / 'prediction.sha256').read_text().strip()
    assert hashlib.sha256(txt.encode()).hexdigest() == psha, 'prediction.json sha mismatch'
    P = json.loads(txt)
    M32 = json.load(open(HERE / 'result_Qwen2.5-32B.json', encoding='utf-8'))
    f14 = HERE / 'result_Qwen2.5-14B.json'; M14 = json.load(open(f14, encoding='utf-8')) if f14.exists() else None
    for M in (M32, M14):
        if M is not None: assert M['prediction_sha256'] == psha, M['model'] + ': result made with another prediction'
    R = run(P, M32, M14); R['note'] = 'Q needs the 14B result' if M14 is None else ''
    tmp = HERE / 'result.tmp'; tmp.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding='utf-8'); os.replace(tmp, HERE / 'result.json')
    md = f"# Twin vs old — result\n\nPrimary: **{R['primary']['verdict']}** {json.dumps(R['primary'], default=str)}\n\nDescriptive: {json.dumps(R['descriptive'], default=str)}\n"
    (HERE / 'RESULT.md').write_text(md, encoding='utf-8'); print(md)


if __name__ == '__main__': main()
