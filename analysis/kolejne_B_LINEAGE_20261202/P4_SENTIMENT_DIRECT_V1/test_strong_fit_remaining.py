import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import strong_fit_remaining as fit


class Model:
    ff=64
    d=4
    L=28
    def __init__(self):
        self.weights=torch.zeros(self.d,self.ff)
        self.W=SimpleNamespace(get=lambda _:self.weights)
        self.layer=SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace(weight=self.weights)))
        self.loaded=[]
    def load(self,layer):self.loaded.append(layer)
    def margin(self,hidden,du):return (hidden*du).sum(1)


def dump(path,record):
    path.write_text(json.dumps(record),encoding="utf-8")


class RemainingFITTests(unittest.TestCase):
    def test_schedule(self):
        names=fit.schedule()
        self.assertEqual(len(names),11)
        self.assertNotIn(fit.FIRST,names)
        self.assertEqual(fit.pilot_order(names),["L24N1951","L25N9102","L26N5998"])

    def test_source_geometry_cache_and_restart(self):
        for layer in (24,25,26):
            with self.subTest(layer=layer),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); out=root/"stage"; out.mkdir()
                src=f"L{layer}N3"
                expected=root/"parent_screen/units"/(src+".json")
                expected.parent.mkdir(parents=True)
                rows=[dict(block=f"b{i}") for i in range(10)]
                expected.write_text(json.dumps(dict(address=src,blocks=[r["block"] for r in rows],effects=[0.0]*10)))
                t=torch.zeros(10,4); a=torch.ones(10,64)
                base=dict(hin={l:t.clone() for l in range(24,28)},hfin=t.clone(),act={layer:a},du=t,
                          kv={l:{2:(t,t)} for l in range(25,28)},by={2:list(range(10))},margin_base=torch.zeros(10))
                def step(model,state,k,v,length):
                    return state,None,None,None,torch.ones(len(state),64)
                p4=SimpleNamespace(Cfg=lambda *_,**__:None,guard=lambda _:None,readout=lambda *args:t,
                                   step_last_parts=step,TOL=.002,proc_stats=lambda:{},jdump=dump)
                with patch.object(fit,"HERE",root),patch.object(fit,"OUT",out):
                    model=Model()
                    args=(src,rows,list(range(10)),model,base,out,"unit-key",p4,torch)
                    result=fit.run_source(*args)
                    self.assertEqual(result["source_parity"],0)
                    self.assertEqual(result["status"],"MATCHED_FIT")
                    self.assertEqual(model.loaded,list(range(layer+1,28)))
                    model.loaded.clear()
                    resumed=fit.run_source(*args)
                    self.assertEqual(resumed,result)
                    self.assertEqual(model.loaded,[])
                    with self.assertRaises(ValueError):fit.run_source(*args[:6],"different-key",p4,torch)
                    (out/"STOP").touch()
                    with self.assertRaises(ValueError):fit.run_source(*args)

    def test_cost_gate_and_first_binding(self):
        for invalid in (float("nan"),float("inf"),-1,0,2):
            with self.assertRaises(ValueError):fit.validated_time(invalid,3)
        timings=[fit.validated_time(30,27),fit.validated_time(40,36),fit.validated_time(35,24)]
        gate=dict(state="PASS",name="P4-remaining-k",limit_h=1,threshold_h=1.5,units_done=3,
                  units_left=8,fixed_s=0,sec_per_unit=40,eta_h=.09)
        fit.verified_gate(gate,"k",timings,11)
        for field,value in (("eta_h",float("nan")),("units_left",6),("sec_per_unit",2),("threshold_h",25)):
            with self.assertRaises(ValueError):fit.verified_gate(gate|{field:value},"k",timings,11)
        from subprocess import run
        blob=run(["git","show",fit.FIRST_COMMIT+":"+str((fit.HERE/"strong_fit_first/result.json").relative_to(fit.LAB)).replace(chr(92),"/")],
                 cwd=fit.LAB,check=True,capture_output=True).stdout
        self.assertEqual(json.loads(blob.decode()),fit.read(fit.HERE/"strong_fit_first/result.json"))

    def test_nonfinite_or_malformed(self):
        f=np.zeros((8,4));s=np.zeros(8);h=np.zeros((10,4))
        fit.validate_arrays(f,s,h,h,10,8,4)
        with self.assertRaises(ValueError):fit.validate_arrays(f,s,h[:9],h,10,8,4)
        f[0,0]=np.nan
        with self.assertRaises(ValueError):fit.validate_arrays(f,s,h,h,10,8,4)


if __name__=="__main__":unittest.main()
