"""FIT-only nuisance matching for the frozen P4 design."""
import hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata


class NoMatch(ValueError):
    """The frozen assignment has no admissible complete solution."""


def layer_features(base, ablated, weights, q):
    """Parent FIT arrays [blocks, neurons], W [hidden, neurons], q [blocks, hidden]."""
    base, ablated, weights, q = map(np.asarray, (base, ablated, weights, q))
    if (base.ndim != 2 or base.shape != ablated.shape or weights.ndim != 2
            or q.shape != (base.shape[0], weights.shape[0]) or base.shape[1] != weights.shape[1]):
        raise ValueError("Incompatible FIT dimensions")
    delta = base.astype(float) - ablated
    norm = np.linalg.norm(weights, axis=0)
    direct = delta * (q @ weights)
    features = np.column_stack((abs(base).mean(axis=0), norm, abs(delta).mean(axis=0) * norm,
                                abs(direct).mean(axis=0)))
    # Targets are selected for the signed ablation change, opposite to restoration.
    scores = -direct.mean(axis=0)
    if not np.isfinite(features).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite FIT statistics")
    return features, scores


def _best(cost, floor):
    """Integer optimum subject to minimum donor index in first slot (infinite edges prohibited)."""
    if len(cost) == 0:
        return 0
    matrix = cost.copy()
    matrix[0,:floor] = np.inf
    try:
        row,col = linear_sum_assignment(matrix)
    except ValueError:
        return None
    if len(row) != len(cost):
        return None
    return int(matrix[row,col].sum())


def lexicographic_assignment(cost):
    """Minimize integer cost then donor vector in slot order, via monotone prefix feasibility."""
    cost = np.asarray(cost, dtype=float).copy()
    optimum = _best(cost, 0)
    if optimum is None:
        raise NoMatch("No assignment of distinct real neurons within frozen calipers")
    chosen = []
    while len(cost):
        valid = np.flatnonzero(np.isfinite(cost[0]))
        lo, hi = 0, len(valid)-1
        while lo < hi:
            mid = (lo+hi)//2
            trial = cost.copy()
            trial[0, valid[mid]+1:] = np.inf
            if _best(trial, 0) == optimum:
                hi = mid
            else:
                lo = mid+1
        donor = int(valid[lo])
        chosen.append(donor)
        optimum -= int(cost[0,donor])
        cost=cost[1:].copy()
        cost[:,donor]=np.inf
    return chosen


def match_layer(source, layer, features, targets):
    """Jointly build five disjoint matched sets for targets within one downstream layer."""
    features = np.asarray(features, dtype=float)
    n = len(features)
    targets = sorted(targets)
    if features.shape != (n,4) or n<2 or not np.isfinite(features).all():
        raise ValueError("Expected finite four-feature matrix")
    if len(set(targets))!=len(targets) or not targets or min(targets)<0 or max(targets)>=n:
        raise ValueError("Invalid target IDs")
    # Twice the centered average rank is an integer; use it for exact ties and calipers.
    numer = (2 * (rankdata(features,axis=0,method="average") - 1)).astype(np.int64)
    denom = 2*(n-1)
    decile = np.minimum(9,10*numer[:,0]//denom)
    costs=[]
    for target in targets:
        diff=numer-numer[target]
        valid=(decile==decile[target]) & (10*np.abs(diff[:,1:]).max(axis=1)<=denom)
        valid[targets]=False
        cost=np.where(valid,np.square(diff).sum(axis=1),np.inf)
        costs.extend([cost]*5)
    assigned=lexicographic_assignment(costs)
    result=[]
    for i,t in enumerate(targets):
        donors=assigned[5*i:5*i+5]
        prefix=f"20261202|{source}|L{layer}N{t}|L{layer}N"
        donors.sort(key=lambda d:(hashlib.sha256((prefix+str(d)).encode()).digest(),d))
        result.append(dict(layer=layer,target=t,raw=features[t].tolist(),ranks=(numer[t]/denom).tolist(),
                           donors=[dict(neuron=d,raw=features[d].tolist(),ranks=(numer[d]/denom).tolist(),
                                        cost=float(np.square((numer[d]-numer[t])/denom).sum())) for d in donors]))
    return result
