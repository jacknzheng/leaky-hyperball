import ast,torch
import torch.distributed as dist
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
s=Path('outputs/muon-radial/train.py').read_text()
tree=ast.parse(s)
items=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in ('Muon','muon_update','zeropower_via_newtonschulz5')]
for x in items:
    if x.name=='muon_update': x.decorator_list=[]
ns=dict(torch=torch,Tensor=torch.Tensor,dist=dist,batch_size=16,names={})
exec(compile(ast.Module(items,type_ignores=[]),'train.py','exec'),ns)
torch.manual_seed(17)
for mode in ('baseline','scheduled','fixed_k','adaptive','exact'):
    p=torch.nn.Parameter(torch.randn(13,9))
    w=p.detach().clone().double()
    p.grad=-w.float().clone()
    # Force an inward proposal for two arms to test negative decay.
    if mode in ('adaptive','exact'): p.grad=w.float().clone()
    q=ns['muon_update'](p.grad.clone(),torch.zeros_like(p),mu=.95).double()
    lr=.01
    a,b,c=(w*w).sum(),(q*w).sum(),(q*q).sum()
    if mode=='exact':
        decay=(1-lr*b/a-(1-lr**2*(c/a-(b/a)**2)).sqrt())/lr
    else: decay={'adaptive':lr*c/(2*a)-b/a,'baseline':.05,'scheduled':.05*lr/.025,'fixed_k':2*lr}[mode]
    opt=ns['Muon']([p],lr=lr,weight_decay=.05)
    opt.mode=mode;opt.valid=torch.tensor(True);opt.measure=True;opt.rows=[]
    opt.param_groups[0]['initial_lr']=.025;ns['names'][id(p)]=mode
    with patch.object(dist,'get_world_size',return_value=1),patch.object(dist,'get_rank',return_value=0),patch.object(dist,'all_gather'):
        opt.step()
    torch.testing.assert_close(p.double(),(1-lr*decay)*w-lr*q,atol=5e-7,rtol=5e-7)
    if mode in ('exact','adaptive'): assert opt.rows[0][1][-1]<0
    print(mode,'OK')
