import itertools
import unittest
import numpy as np
from matched_fit import NoMatch, layer_features, lexicographic_assignment, match_layer


class FrozenMatchingTests(unittest.TestCase):
    def test_feature_definitions(self):
        rng=np.random.default_rng(42)
        x,z=rng.normal(size=(2,10,19))
        q=rng.normal(size=(10,7)); w=rng.normal(size=(7,19))
        features,score=layer_features(x,z,w,q)
        d=(x-z)[:,:,None]*w.T
        direct=(d*q[:,None,:]).sum(axis=2)
        np.testing.assert_allclose(features[:,2],np.linalg.norm(d,axis=2).mean(axis=0))
        np.testing.assert_allclose(features[:,3],abs(direct).mean(axis=0))
        np.testing.assert_allclose(score,-direct.mean(axis=0))

    def test_optimum_and_lexicographic_ties(self):
        rng=np.random.default_rng(20261202)
        for _ in range(50):
            cost=rng.integers(0,4,(3,6)).astype(float); cost[rng.random(cost.shape)<.3]=np.inf
            oracle=min((sum(cost[i,j] for i,j in enumerate(path)),path) for path in itertools.permutations(range(6),3))
            if np.isfinite(oracle[0]):
                self.assertEqual(tuple(lexicographic_assignment(cost)),oracle[1])
            else:
                with self.assertRaises(NoMatch): lexicographic_assignment(cost)

    def test_disjoint_assignment_and_stop(self):
        features=np.ones((18,4))
        rows=match_layer("L24N2454",25,features,[2,4,6])
        donors=[d["neuron"] for r in rows for d in r["donors"]]
        self.assertEqual(len(set(donors)),15)
        self.assertFalse(set(donors)&{2,4,6})
        self.assertEqual(rows,match_layer("L24N2454",25,features,[6,2,4]))
        with self.assertRaises(NoMatch): match_layer("L24N2454",25,features[:17],[2,4,6])

if __name__=="__main__": unittest.main()
