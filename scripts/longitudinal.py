"""Independent longitudinal projection for fixed-axis forward driving."""
import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def project(path, velocity):
    path, velocity = np.asarray(path,float), np.asarray(velocity,float)
    if path.shape != (len(velocity),30,2) or velocity.shape != (len(path),2):
        raise ValueError("Require 30 future positions and one velocity per path")
    if not np.isfinite(path).all() or not np.isfinite(velocity).all():
        raise ValueError("Non-finite motion")
    speed = np.linalg.norm(velocity,axis=1)
    axis = velocity/np.maximum(speed[:,None],1e-9)
    hold = speed < .5
    axis[hold] = (1,0)
    forward = (path*axis[:,None]).sum(-1)
    proposed = np.diff(forward,axis=1,prepend=0)*10
    result = np.empty_like(proposed)
    speed[hold]=0
    for j in range(30):
        speed = np.maximum(0,np.clip(proposed[:,j],speed-.5,speed+.35))
        speed[hold]=0
        result[:,j]=speed
    out = path+(np.cumsum(result,axis=1)/10-forward)[:,:,None]*axis[:,None]
    out[hold]=0
    return out


def violates(path,v):
    s=np.linalg.norm(v,axis=1)
    unit=v/np.maximum(s[:,None],1e-9)
    hold=s<.5
    velocity=np.diff((path*unit[:,None]).sum(-1),axis=1,prepend=0)*10
    accel=np.diff(velocity,axis=1,prepend=s[:,None])*10
    bad=np.any((accel < -5.00001)|(accel > 3.50001)|(velocity < -1e-6),axis=1)
    bad[hold]=np.max(np.abs(path[hold]),axis=(1,2))>1e-6
    return bad


def evaluate(root,out):
    import json
    from cluster_statistics import cluster_bootstrap_ci
    out.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(root/"windows.csv")
    data=dict(np.load(root/"paths.npz"))
    rows=[]
    for group, g in meta[meta.split.isin(["external","test"])].groupby("site"):
        v=data["cv"][g.index,0]*10
        truth=data["target"][g.index]
        raw=data["ridge"][g.index]
        start=time.perf_counter()
        projected=project(raw,v)
        elapsed=(time.perf_counter()-start)*1000
        np.savez_compressed(out/f"longitudinal_{group}.npz",index=g.index.to_numpy(),projected=projected)
        for label,path in [("CV",data["cv"][g.index]),("Ridge",raw),("Vector",data["bounded"][g.index]),("KCL",projected)]:
            e=np.linalg.norm(path-truth,axis=2)
            if group=="I294" and label=="KCL":
                clusters=g.run.astype(str)+"/"+g.track.astype(str)
                ci=cluster_bootstrap_ci(e[:,-1]-g.cv_fde,clusters)
                (out/"road_clusters.json").write_text(json.dumps(ci,indent=2))
            rows.append([group,label,len(g),e.mean(),e[:,-1].mean(),100*np.mean(e[:,-1]>2),
                         100*violates(path,v).mean(),elapsed if label=="KCL" else np.nan])
    pd.DataFrame(rows,columns=["site","method","n","ADE","FDE","over2_pct","violation_pct","projection_batch_ms"]).to_csv(out/"kcl.csv",index=False)


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
