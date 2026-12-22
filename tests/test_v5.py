import unittest
import torch
import numpy as np
import pandas as pd
from src.dataset_v5 import manifest,cache
from scripts.train_v5 import choose,metrics,init,terms

class V5(unittest.TestCase):
    def test_roles(self):
        for k in range(1,4):
            parts = [manifest(k,r) for r in ('fit','calibration','outer')]
            self.assertEqual(sum(g.scene_id.nunique() for g in parts),19)
            self.assertEqual(pd.concat(parts).scene_id.nunique(),19)
            with self.assertRaises(ValueError):
                cache(parts[-1])
        with self.assertRaises(ValueError):
            manifest(1,'test')

    def test_initialization(self):
        a,b = init(False),init(True)
        for key,w in a.state_dict().items():
            self.assertTrue(torch.equal(w,b.state_dict()[key]),key)
        with torch.no_grad():
            for net in [a,b]:
                v = torch.ones(2,1,256,256)
                out = net.eval()(torch.zeros(2,3,256,256),v)
                total,log = terms(out,v,v,torch.ones(2))
                self.assertTrue(torch.isfinite(total))
                self.assertAlmostEqual(total.item(),float(log[1]+.5*log[2]+log[3]),places=5)

    def test_selection(self):
        d = pd.DataFrame(dict(scene_id=['a','a','a','a','b','b'],label=[0,1]*3))
        gt = np.zeros((6,512,512),np.uint8)
        gt[1::2]=1
        g = metrics(d,np.array([.1,.9,.1,.9,.7,.9]),gt,gt,[.5,.8],[.4,.5])
        self.assertEqual(g.iloc[0].fpr,.5)
        self.assertEqual(g.iloc[0].dice,1.)
        self.assertEqual(choose(g),([.8,.5],True))
        self.assertEqual(choose(g[g.image==.5]),([.5,.5],False))

