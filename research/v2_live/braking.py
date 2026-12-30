"""Causal correction for sustained braking and high-speed cruising."""
from maps import online, load, np, Path, design, constrain
from motion import t


def models(base, old, multi):
    ridge,pilot,_ = load(base)
    return ridge,pilot,np.load(old/'plus.npy'),dict(np.load(multi/'online.npz'))


def forecast(h,*weights):
    previous = online(h,*weights)
    _,v,_,_,_,_ = design(h)
    speed = np.linalg.norm(np.diff(h[0],axis=0),axis=1)*10
    decel = (speed[-4]-speed[-1])/.3
    # Back off to the linear residual model above ordinary city speeds.
    w = .65*np.clip((v.item()-12)/6,0,1)
    path = (1-w)*previous[4] + w*previous[3]
    if decel>3 and speed[-2]>speed[-1] and speed[-3]>speed[-2]:
        # Integrate until rest. Preserve predicted turn direction but shorten the path.
        rate = min(decel,8)
        tau = np.minimum(t,v/rate)
        stop = v*tau-.5*rate*tau*tau
        ratio = np.minimum(1,stop/np.maximum(path[:,:,0],1e-8))
        confidence = np.clip((decel-3)/2,0,1)
        path = path*(1-confidence*(1-ratio[:,:,None]))
    return np.concatenate([previous,constrain(path,v)[None]])
