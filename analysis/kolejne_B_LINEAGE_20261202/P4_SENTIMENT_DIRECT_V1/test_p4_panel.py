import tempfile
import unittest
from pathlib import Path
import numpy as np
from p4_panel_analysis import restoration, hits, update_geometry
from p4_panel_worker import save_once, seal, Accounting


class PanelTests(unittest.TestCase):
    def test_signed_contrasts_and_absolute_recovery(self):
        x=np.ones((12,32,21))
        x[:,:,0]=0
        x[:,:,2]=0
        signs=np.ones(12)
        self.assertTrue(restoration(x,signs,list(range(32)))["verdict"].startswith("WSPARTE"))
        x[:,:,2]=2
        x[:,:,3:13]=3
        r=restoration(x,signs,list(range(32)))
        self.assertEqual(r["mean"],[1,1,-1])
        self.assertEqual(r["verdict"],"OBALONE")

    def test_replay_after_interrupted_batch(self):
        names=["base0","base1","source0","replay/0"]
        schedule={"operations":[dict(id=k,kind="forward") for k in names]}
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"ledger"
            Accounting(schedule,f).spend("base0")
            resumed=Accounting(schedule,f)
            for op in ("base0","base1","source0"):resumed.spend(op)
            self.assertTrue(resumed.base.issubset(resumed.seen))
            with self.assertRaises(ValueError):resumed.spend("base0")
            with self.assertRaises(ValueError):resumed.spend("base1")
            with self.assertRaises(ValueError):resumed.spend("unknown")
            self.assertEqual(Accounting(schedule,f).seen,set(names))

    def test_tied_match(self):
        self.assertEqual(hits(np.array([[1,1],[0,1]])),1)

    def test_independent_geometry(self):
        audit=[0,0.,0.]
        q=np.array([1.,0.]);target=np.array([0.,2.]);ghosts=np.tile(-target,(5,1))
        update_geometry(audit,target,ghosts,q)
        self.assertEqual(audit,[5,0.,0.])
        ghosts[2]=[2.,0.]
        with self.assertRaises(ValueError):update_geometry(audit,target,ghosts,q)

    def test_immutable_receipt_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            f=folder/"identity.json"
            save_once(f,{"key":"a"})
            a=seal(folder)
            with self.assertRaises(ValueError):save_once(f,{"key":"b"})
            f.write_text("{}")
            self.assertNotEqual(seal(folder),a)


if __name__=="__main__":unittest.main()
