import json
import tempfile
import unittest
import sys
from pathlib import Path
import torch
import numpy as np
from src.forensic_v3 import ForensicNet,Similarity,loss
from src.infer_v3 import infer_rgb,open_candidate
from src.metrics_v3 import choose,classification,pixels
from src.dataset_v2 import transform
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import train_v3 as t


class TrainingV3(unittest.TestCase):
    def test_shapes_and_gradients(self):
        for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            for match in [False,True]:
                net=ForensicNet(match).to(device)
                x=torch.rand(2,3,64,64,device=device)
                v=torch.ones_like(x[:,:1])
                mask,score=net(x,v)
                self.assertEqual(mask.shape,(2,1,64,64))
                self.assertEqual(score.shape,(2,))
                y=v.clone()
                y[0]=0
                cost=loss((mask,score),y,v,torch.tensor([0,1],device=device))
                cost.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_padding_empty_extremes(self):
        v=torch.tensor([[[[1.,0.],[1.,0.]]]])
        x=torch.tensor([[[[-1e4,1e4],[1e4,1e4]]]],requires_grad=True)
        for k in t.C['losses']:
            for label in [0,1]:
                z=loss((x,torch.tensor([-1e4])),v*label,v,torch.tensor([label]),k,4)
                self.assertTrue(torch.isfinite(z))
                self.assertEqual(torch.autograd.grad(z,x)[0][:,:,:,1].abs().sum().item(),0)

    def test_neighbor_exclusion(self):
        m=Similarity.forbidden(4,4,'cpu')
        self.assertTrue(m.diagonal().all() and m[0,5] and not m[0,15])
        x=torch.eye(16).reshape(1,16,4,4)
        v=torch.ones(1,1,4,4)
        self.assertEqual(Similarity()(x,v).max().item(),0.)
        x[:,:,3,3]=x[:,:,0,0].clone()
        self.assertEqual(Similarity()(x,v)[0,0,0,0].item(),1.)
        v[:,:,3,3]=0
        self.assertEqual(Similarity()(x,v).max().item(),0.)

    def test_locked_data(self):
        for name in t.C['locked']:
            with self.assertRaises(ValueError):
                t.manifest(name+'.csv')
            with self.assertRaises(ValueError):
                t.guard(t.subset(1).assign(split=name),'train')
        with self.assertRaises(ValueError):
            t.manifest('experiment_B.csv')
        with self.assertRaises(PermissionError):
            t.run('forbidden','M3')
        self.assertTrue(set(t.manifest('val.csv').scene_id).isdisjoint(t.subset(0).scene_id))
        self.assertEqual(len(t.manifest('val.csv')),36)

    def test_reproducibility(self):
        self.assertListEqual(t.subset(4).sample_id.tolist(),t.subset(4).sample_id.tolist())
        torch.manual_seed(42)
        a=ForensicNet(False)
        torch.manual_seed(42)
        b=ForensicNet(True)
        for key,x in a.state_dict().items():
            torch.testing.assert_close(x,b.state_dict()[key])

    def test_resume_next_update(self):
        def step():
            opt.zero_grad()
            m(torch.rand(2,4)).square().sum().backward()
            opt.step()
            sched.step()
        m=torch.nn.Linear(4,2)
        opt=torch.optim.AdamW(m.parameters())
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3)
        step()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'step.pt'
            t.checkpoint(path,dict(weights=m.state_dict(),optimizer=opt.state_dict(),
                                   scheduler=sched.state_dict(),rng=torch.get_rng_state()))
            step()
            ref=m.weight.detach().clone()
            t.restore(path,m,opt,sched)
            step()
            torch.testing.assert_close(ref,m.weight,rtol=0,atol=0)

    def test_metrics(self):
        y=np.array([0,1,1])
        score=np.array([.2,.9,.4])
        s=np.array([[[0,1000,0],[8,2,2],[0,0,10]],[[0,0,0],[10,0,0],[5,0,5]]])
        self.assertEqual(choose(y,score,s,[.3,.6]),[.3,.6])
        self.assertEqual(classification(y,score>.6)['fn'],1)
        self.assertEqual(pixels(0,0,10)['dice'],0)

    def test_sync(self):
        x=np.zeros((60,80,3),np.uint8)
        x[10:20,10:20]=255
        a,b,v=transform(x,x[:,:,0]//255,'rgb',80,True)
        torch.testing.assert_close(a[0],b[0])
        self.assertEqual(v.sum(),4800)

    def test_checkpoint_inference(self):
        folder=t.ROOT/'diagnostic_M2'
        state=json.loads((folder/'status.json').read_text())
        path=folder/'best.pt'
        th=torch.load(path,weights_only=True,map_location='cpu')['thresholds']
        with tempfile.TemporaryDirectory() as td:
            config=Path(td)/'test.json'
            settings=dict(weights=str(path),sha256=t.sha(path),config=state['config'],thresholds=th)
            t.dump(config,settings)
            rgb=np.zeros((87,131,3),np.uint8)
            score,pred,m,p=infer_rgb(rgb,*open_candidate(config))
            self.assertEqual(m.shape,(87,131))
            self.assertTrue(np.isfinite(p).all())
            t.dump(config,dict(settings,sha256='bad'))
            with self.assertRaises(ValueError):
                open_candidate(config)
