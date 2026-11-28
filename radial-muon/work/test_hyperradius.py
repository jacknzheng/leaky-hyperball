import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import distributed as dist

def trainer(filename):
    path = Path("outputs/muon-radial") / filename
    ns = dict(torch=torch, Tensor=torch.Tensor, dist=dist, batch_size=16, names={}, args=SimpleNamespace(radius_lr=1.0))
    items = [i for i in ast.parse(path.read_text()).body if getattr(i,"name",None) in ("Muon","muon_update","zeropower_via_newtonschulz5")]
    for item in items:
        item.decorator_list = []
    exec(compile(ast.Module(items, type_ignores=[]), str(path), "exec"), ns)
    return ns

torch.manual_seed(8)
ref = trainer("train-postnorm.py")
learned = trainer("train-hyperradius.py")
initial = torch.randn(5,7)
w1, w2 = [torch.nn.Parameter(initial.clone()) for i in range(2)]
pairs=[]
for ns,w,mode in [(ref,w1,"postnorm"),(learned,w2,"hyperradius")]:
    ns['names'][id(w)]="matrix"
    opt=ns["Muon"]([w],lr=.0275)
    opt.mode=mode
    opt.measure=True
    pairs.append((w,opt))
with patch.object(dist,"get_world_size",return_value=1), patch.object(dist,"get_rank",return_value=0), patch.object(dist,"all_gather"):
    for step in (976,977):
        x=torch.randn(16,5)
        labels=torch.randint(7,(16,))
        for w,opt in pairs:
            opt.rows=[]
            opt.valid=torch.tensor(True)
            opt.learn_radius=step==977
            w.grad=None
            torch.nn.functional.cross_entropy(x @ w,labels,reduction="sum").backward()
            pre=w.detach().clone()
            def loss(s):
                return torch.nn.functional.cross_entropy(x.double() @ (s.exp()*pre.double()),labels)
            eps=torch.tensor(1e-5,dtype=torch.float64)
            derivative=((loss(eps)-loss(-eps))/(2*eps)).item()
            opt.step()
            assert opt.valid.item()
            if opt.mode=="hyperradius":
                observed=opt.rows[0][1][-2].item()
                assert abs(derivative-observed)<3e-7
                target=pre.norm().item()*(torch.exp(torch.tensor(-derivative)).item() if step==977 else 1)
                assert abs(w.norm().item()-target)<1e-6
                print(step, "radius before",pre.norm().item(),"radius after",w.norm().item(),"dot",observed,"finite difference",derivative)
        if step==976:
            assert torch.equal(w1,w2)
        else:
            torch.testing.assert_close(w1/w1.norm(),w2/w2.norm(),atol=1e-7,rtol=1e-6)
            assert abs(w1.norm()-w2.norm())>1e-3
print("Fixed first step bit-identical. Second step preserves the proposal direction and reaches the learned radius.")
