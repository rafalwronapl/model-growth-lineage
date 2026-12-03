import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from p4_cost_model import batch_indices,estimate
from p4_cost_pilot import advance,p4

class RepresentativeCostTests(unittest.TestCase):
    def test_batch_and_scaling(self):
        rows=[dict(block=f"b{i}",cls=c,ids=list(range(4+i))) for i in range(10) for c in ("pos","neg")]
        idx=batch_indices(rows)
        self.assertEqual(len(idx),16);self.assertEqual(idx[:2],[0,1]);self.assertEqual(idx[2:],list(range(6,20)))
        broken=copy.deepcopy(rows);broken[5]["cls"]="pos"
        with self.assertRaises(ValueError):batch_indices(broken)
        r=dict(base_seconds=100,source_seconds={"24":10,"25":20,"26":30})
        h=estimate(dict(parent=r,child=r))
        self.assertAlmostEqual(sum(h.values()),2*4*(100+4*60)/3600)
        for x in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):estimate(dict(parent=r|dict(base_seconds=x),child=r))

    def test_roles_on_tiny_known_write(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        w=torch.nn.Linear(32,6,bias=False); up=torch.nn.Linear(6,32,bias=False)
        model=SimpleNamespace(layer=SimpleNamespace(mlp=SimpleNamespace(down_proj=w)))
        def step(model,state,k,v,t):
            att=state*.02;act=up(state+att);mlp=w(act)
            return state+att+mlp,None,att,mlp,act
        z=torch.zeros(1,1,1); q=torch.randn(1,6)
        with torch.inference_mode(),patch.object(p4,"step_last_parts",step):
            for role,n in (("parent",7),("child",21)):
                s=torch.randn(1,6).repeat(n,1);s[1:]+=torch.randn(1,6)*.1
                if role=="child":s[13]=s[0]
                out,raw=advance(model,s,q,z,z,1,role,"L24N2454",25,[(0,[1,2,3,4,5]),(6,[7,8,9,10,11])])
                self.assertEqual(raw["source_profile"].shape,(6,32));self.assertTrue(torch.isfinite(out).all())
                if role=="child":
                    self.assertLess(float((out[2]-out[15]).abs().max()),1e-5)
                    self.assertLess(float((out[13]-out[0]).abs().max()),1e-5)
                    np.testing.assert_allclose(raw["ghosts"]@q[0].numpy(),raw["column_sum"]@q[0].numpy(),atol=1e-6)
                else:self.assertEqual(set(raw),{"source_profile"})


if __name__=="__main__":unittest.main()
