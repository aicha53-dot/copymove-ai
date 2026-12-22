"""Small U-Net and nonlocal cosine scores. No I/O on import."""
import torch
import torch.nn.functional as F
from torch import nn


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Similarity(nn.Module):
    def __init__(self,k=4):
        super().__init__()
        self.k=k

    @staticmethod
    def forbidden(h,w,device):
        idx=torch.arange(h*w,device=device)
        y,x=idx//w,idx%w
        return ((y[:,None]-y).abs()<=1)&((x[:,None]-x).abs()<=1)

    def forward(self,x,valid):
        b,c,h,w=x.shape
        z=F.normalize(x.flatten(2).transpose(1,2),dim=-1,eps=1e-6)
        ok=F.interpolate(valid,size=(h,w),mode='nearest').flatten(2).bool()
        off=self.forbidden(h,w,x.device)
        sim=torch.bmm(z,z.transpose(1,2))
        sim=sim.masked_fill(off,-2.).masked_fill(~ok,-2.)
        vals=sim.topk(self.k,dim=-1).values.transpose(1,2)
        return (vals.masked_fill(vals < -1.5,0.)*ok).reshape(b,self.k,h,w)


class ForensicNet(nn.Module):
    def __init__(self,similarity=False):
        super().__init__()
        self.e1=block(12,16)
        self.e2=block(16,32)
        self.e3=block(32,64)
        self.bottom=block(64,96)
        self.d3=block(160,64)
        self.d2=block(96,32)
        self.d1=block(48,16)
        self.mask=nn.Sequential(nn.Conv2d(16,4,1),nn.PixelShuffle(2))
        self.head=nn.Linear(192,1)
        self.match=Similarity() if similarity else None
        if similarity:
            self.fuse=nn.Conv2d(68,64,1)

    def forward(self,x,valid):
        def up(a,b):
            return torch.cat([F.interpolate(a,size=b.shape[-2:],mode='nearest'),b],1)
        a=self.e1(F.pixel_unshuffle(x*valid,2))
        b=self.e2(F.max_pool2d(a,2))
        c=self.e3(F.max_pool2d(b,2))
        if self.match is not None:
            c=c+self.fuse(torch.cat([c,self.match(c,valid)],1))
        z=self.bottom(F.max_pool2d(c,2))
        v=F.interpolate(valid,size=z.shape[-2:],mode='nearest')
        mean=(z*v).sum((2,3))/v.sum((2,3)).clamp_min(1)
        peak=z.masked_fill(v==0,-1e4).amax((2,3))
        score=self.head(torch.cat([mean,peak],1)).flatten()
        y=self.d3(up(z,c))
        y=self.d2(up(y,b))
        return self.mask(self.d1(up(y,a))),score


def loss(outputs,y,v,label,kind='dice',weight=1.,alpha=.5):
    logits,score=outputs
    if kind not in ('bce','dice','weighted'):
        raise ValueError(kind)
    terms=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    if kind=='weighted':
        terms=terms*(1+(weight-1)*y)
    bce=(terms*v).sum()/v.sum().clamp_min(1)
    cls=F.binary_cross_entropy_with_logits(score,label.float())
    prob=logits.sigmoid()*v
    target=y*v
    axes=(1,2,3)
    dice=(2*(prob*target).sum(axes)+1)/(prob.sum(axes)+target.sum(axes)+1)
    loc=((1-dice)*label).sum()/label.sum().clamp_min(1)
    return bce+alpha*cls+(loc if kind!='bce' else 0.)


def load_model(path,device='cpu'):
    state=torch.load(path,weights_only=True,map_location='cpu')
    net=ForensicNet(state['config']['similarity'])
    net.load_state_dict(state['weights'])
    return net.to(device).eval(),state['config'],state['thresholds']
