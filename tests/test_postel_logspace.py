"""CPU regression tests for this repository's numerical contract.
Run from repository root: python -m unittest discover -s tests -p 'test_postel_logspace.py' -v
The notebook is tested by executing its native class/method definitions only;
no model training or cached outputs are used.
"""
from __future__ import annotations
import ast, itertools, json, math, pathlib, types, unittest, warnings, runpy
from decimal import Decimal, localcontext
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
import torch
torch.set_num_threads(1)

SOURCE = ROOT / 'relabel.py'

def namespace(text,names,**extras):
 env={**extras}
 body=[n for n in ast.parse(text).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
 assert {n.name for n in body}==set(names)
 exec(compile(ast.Module(body=body,type_ignores=[]),'<repository source definitions>','exec'),env)
 return env

class PosteL(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  try:
   cls.funcs=runpy.run_path(str(SOURCE))
   print("Native module import")
  except ModuleNotFoundError as exc:
   if exc.name != 'torch_geometric': raise
   print("Scoped native definitions: torch_geometric unavailable")
   cls.funcs=namespace(SOURCE.read_text(), ['neighborhood_histogram_log_likelihood','prob_label_from_log_likelihood','postel'],torch=torch)
  # run_path returns a copied mapping; patch the actual function globals.
  cls.funcs=cls.funcs['postel'].__globals__
  cls.hist=staticmethod(cls.funcs['neighborhood_histogram_log_likelihood'])
  cls.posterior=staticmethod(cls.funcs['prob_label_from_log_likelihood'])
 def test_large_count_neighborhood(self):
  p=torch.tensor([[.1,.9],[.2,.8],[0.,1.]],dtype=torch.float64)
  h=torch.tensor([[3000,0],[0,0],[0,1],[1,0]])
  actual,mask=self.hist(h,p,2)
  with localcontext() as c:
   c.prec=80
   ref=np.array([[sum(n*float(Decimal(str(q)).ln()) if n and q>0 else -math.inf if n else 0. for n,q in zip(row,d)) for d in p.tolist()] for row in h.tolist()])
  self.assertEqual(mask.tolist(),[False,True,True,True])
  np.testing.assert_allclose(actual.numpy(),ref,rtol=1e-14,atol=1e-13)
 def test_ordinary_histogram_and_degree_mask(self):
  p=torch.tensor([[.2,.8],[.5,.5]],dtype=torch.float64)
  h=torch.tensor([[0,0],[2,1],[1,0]])
  y,mask=self.hist(h,p,2)
  np.testing.assert_allclose(y.numpy(),[[0,0],[math.log(.032),math.log(.125)],[math.log(.2),math.log(.5)]],rtol=1e-14,atol=1e-14)
  self.assertEqual(y.dtype,torch.float64)
  self.assertEqual(mask.tolist(),[True,False,True])
 def test_zero_count_does_not_consume_missing_probability(self):
  p=torch.tensor([[float('nan'),.75],[float('nan'),float('nan')]],dtype=torch.float64)
  h=torch.tensor([[0,0],[0,1],[1,0]])
  y,m=self.hist(h,p,2)
  torch.testing.assert_close(y,torch.tensor([[0.,0.],[math.log(.75),float('nan')],[float('nan'),float('nan')]],dtype=torch.float64),equal_nan=True)
  self.assertEqual(m.tolist(),[True,True,True])
 def test_row_shift_and_temper_before_exp(self):
  for dt, t in itertools.product((torch.float32,torch.float64),(.0001,.25,1.,3.)):
   prior=torch.tensor([.5,.25,.25],dtype=dt)
   ll=torch.tensor([[0.,-1.,-4.],[-10000.,-10001.,-10004.],[0.,-1000.,-2000.]],dtype=dt)
   p,m=self.posterior(ll,prior,t)
   real=[]
   with localcontext() as c:
    c.prec=70
    for row in ll.tolist():
     w=[Decimal(str(x))+Decimal(str(a)).ln() for x,a in zip(row,prior.tolist())]
     z=[(Decimal(str(t))*(v-max(w))).exp() for v in w]
     real.append([float(v/sum(z)) for v in z])
   self.assertEqual(m.tolist(),[False]*3)
   self.assertEqual(p.dtype,torch.float32)
   np.testing.assert_allclose(p.numpy(),real,atol=7e-5 if dt==torch.float32 else 1e-7,rtol=1e-7)
   np.testing.assert_allclose(p[0].numpy(),p[1].numpy(),atol=7e-5 if dt==torch.float32 else 1e-7,rtol=1e-7)
 def test_inherited_posterior_grid_at_strict_tolerance(self):
  rows=[[0,-.7,-3.1],[-2,0,-9.5],[-math.inf,-.4,-.7],[-math.inf,-math.inf,-math.inf],[0,-math.inf,-math.inf]]
  expected_defined=issues=impossible_accepted=0
  for dt,prior,t in itertools.product((torch.float32,torch.float64),([.5,.25,.25],[0,1/3,2/3]),(.25,2,5)):
   ll=torch.tensor([[a+s for a in row] for row,s in itertools.product(rows,(0,-125,-800,-2500))],dtype=dt)
   prior=torch.tensor(prior,dtype=dt);actual,mask=self.posterior(ll,prior,t)
   for row,p,m in zip(ll.tolist(),actual.numpy(),mask.tolist()):
    with localcontext() as c:
     c.prec=80
     logs=[Decimal(str(a))+Decimal(str(b)).ln() if b>0 and math.isfinite(a) else None for a,b in zip(row,prior.tolist())]
     live=[a for a in logs if a is not None]
     if not live: impossible_accepted+=not m;continue
     w=[(Decimal(str(t))*(a-max(live))).exp() if a is not None else Decimal(0) for a in logs]
     oracle=np.array([float(a/sum(w)) for a in w])
    expected_defined+=1;issues+=m or not np.allclose(p,oracle,rtol=0,atol=2e-6)
  print(f'Inherited posterior grid: {expected_defined} defined + {240-expected_defined} impossible; {issues} defined disagreements, {impossible_accepted} impossible accepted.')
  self.assertEqual((expected_defined,issues,impossible_accepted),(168,0,0))
 def test_zero_prior_impossible_and_legacy_zero_temperature(self):
  ll=torch.tensor([[0.,-4.,-1.],[-1.,-torch.inf,-torch.inf]],dtype=torch.float64)
  prior=torch.tensor([0.,.25,.75],dtype=torch.float64)
  p,m=self.posterior(ll,prior)
  self.assertEqual(m.tolist(),[False,True]);self.assertEqual(float(p[0,0]),0.)
  self.assertTrue(torch.isnan(p[1]).all())
  p0,m0=self.posterior(ll,prior,0.)
  torch.testing.assert_close(p0,torch.full_like(p0,1/3));self.assertFalse(m0.any())
 def test_real_caller_preserves_fallback_only_for_undefined(self):
  self.funcs['one_hot']=lambda y,num_classes:torch.nn.functional.one_hot(y,num_classes).float()
  data=types.SimpleNamespace(y=torch.tensor([0,1,0]),train_mask=torch.tensor([True,True,True]),val_mask=None,test_mask=None)
  p=torch.tensor([[.25,.75,0.],[.5,.5,0.]],dtype=torch.float64)
  h=torch.tensor([[3000,0,0],[0,0,1],[0,1,0]])
  self.funcs['neighborhood_label_distribution']=lambda *a:(p,h)
  args=types.SimpleNamespace(degree_cutoff=1,temperature=1.,smoothing_ratio=0.,soft_label_ratio=1.)
  y=self.funcs['postel'](data,2,args)
  torch.testing.assert_close(y,torch.tensor([[0.,1.],[0.,1.],[.75,.25]]),atol=1e-7,rtol=1e-7)


if __name__ == "__main__":
 unittest.main(verbosity=2)
