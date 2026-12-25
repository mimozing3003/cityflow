"""CARLA-only, history-based residual GRU. No future or map information at inference."""
import importlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

NAMES = ("CV", "Frozen", "Flag probe", "Hold only", "Residual")
TIME = np.arange(1,31)[:,None]/10


def frame(pose):
    """Local forward/right basis at the final observed orientation."""
    if pose.shape != (30,3) or not np.isfinite(pose).all():
        raise ValueError("Require exactly 30 finite observations")
    a = np.deg2rad(pose[-1,2])
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])


def prepare(pose):
    basis = frame(pose)
    v = np.diff(pose[:,:2],axis=0) @ basis * 10
    dv = np.diff(v,axis=0,prepend=v[:1])
    x = np.column_stack((v/10, np.clip(dv*2,-3,3)))
    return x.astype("f"), TIME*v[-1], basis


class ResidualGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(4,32,batch_first=True)
        self.head = nn.Linear(32,60)

    def forward(self, x):
        _,h = self.encoder(x)
        correction = self.head(h[-1]).reshape(-1,30,2)
        # Limit correction scale by observed speed and squared forecast horizon.
        speed = x[:,-1,:2].norm(dim=1)[:,None,None]*10
        t = torch.arange(1,31,device=x.device)[None,:,None]/10
        return torch.tanh(correction)*speed*t.square()/3


def train(root):
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    xx, yy = [], []
    for seed in range(100,108):
        data = np.load(root/"dev"/f"{seed}.npz")
        p = data["pose"]
        if len(p)!=360 or not np.all(np.diff(data["frames"])==1):
            raise ValueError("Incomplete development episode")
        for i in range(29,len(p)-30):
            x,cv,basis = prepare(p[i-29:i+1])
            xx.append(x)
            yy.append((p[i+1:i+31,:2]-p[i,:2])@basis-cv)
    x,y = (torch.tensor(np.stack(a),dtype=torch.float32) for a in (xx,yy))
    model = ResidualGRU()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    history = []
    for epoch in range(24):
        total = 0
        for batch in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(x[batch]),y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total += loss.item()*len(batch)
        history.append(total/len(x))
    torch.save(model.state_dict(),root/"residual.pt")
    np.savetxt(root/"training.csv",history,header="loss",comments="")
    print(len(x),history[0],history[-1])


class Evaluator:
    def __init__(self,path):
        torch.set_num_threads(1)
        self.net = ResidualGRU()
        self.net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        self.net.eval()
        self.frozen = importlib.import_module("06_live_inference").TrajPilotInferenceEngine(torch.device("cpu"))

    @torch.inference_mode()
    def __call__(self,h,pose):
        x,cv,basis = prepare(pose)
        raw = self.frozen.normalizer.transform_history(h)
        probe = raw.copy()
        probe[:,24:] = 0  # ablation only, never deploy as observed context
        probe[0,27] = 1  # time headway undefined at the first row
        pair = self.frozen.model(torch.from_numpy(np.stack([raw,probe]))).numpy()
        velocity = pose[-1,:2]-pose[-2,:2]
        speed = np.linalg.norm(velocity)*10
        if speed > 1:
            u = velocity/np.linalg.norm(velocity)
            orient = np.array([u,[u[1],-u[0]]])
        else:
            orient = np.diag([1,-1]) @ basis.T
        frozen,flags = pair @ orient
        corrected = cv + self.net(torch.from_numpy(x)[None])[0].numpy()
        hold = np.zeros_like(frozen)
        pred = np.stack([cv@basis.T, frozen, flags, hold if speed<.5 else frozen,
                         hold if speed<.5 else corrected@basis.T])
        if not np.isfinite(pred).all():
            raise ValueError("Invalid forecast")
        return pred


if __name__=="__main__":
    import sys
    train(Path(sys.argv[1]))
