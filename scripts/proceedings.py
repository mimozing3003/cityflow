"""Recompute paired results without using generated trajectories as labels."""
import sys
import time
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, wilcoxon
from cluster_statistics import holm_adjust
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"carla_demo"))
from residual import ResidualGRU, prepare
from replay_i24 import GRU, encode, names


def checkpoint(data):
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray,
                                          np.dtype, np.dtypes.Float32DType]):
        ck = torch.load(data/"models/gru_physical_8/best_physical_8_gru.pt", map_location="cpu", weights_only=True)
    if ck["feature_names"] != names[:8]:
        raise ValueError("Physical order")
    model = GRU(**ck["model_config"])
    model.load_state_dict(ck["model_state_dict"])
    return model.eval(),ck["train_mean"],ck["train_std"]


def controlled(data, out, model, mu, sd):
    r = data/"processed/carla_adaptation"
    def source(part):
        df = pd.read_csv(r/f"carla_controlled_{part}_V12.csv").sort_values(["episode","step"])
        if df.duplicated(["episode","step"]).any() or not df.groupby("episode").size().eq(30).all():
            raise ValueError("Nonunique controlled episode rows")
        return df
    hist,ft = source("history"),source("future")
    np.testing.assert_array_equal(hist.episode,ft.episode)
    x = np.load(r/"X_carla_physical_8_V12.npy")
    y = np.load(r/"Y_carla_ego_aligned_V12.npy")
    np.testing.assert_allclose(hist[["vx","vy","speed"]].to_numpy().reshape(-1,30,3),x[:,:,:3],atol=1e-5)
    delta = ft[["x","y"]].to_numpy().reshape(-1,30,2)-hist[["x","y"]].to_numpy().reshape(-1,30,2)[:,29:]
    np.testing.assert_allclose(np.linalg.norm(delta,axis=2),np.linalg.norm(y,axis=2),atol=.001)
    pred = model(torch.tensor(encode(x,mu,sd))).numpy()
    cv = np.zeros_like(y)
    cv[:,:,0] = x[:,-1,2,None]*np.arange(1,31)/10
    tab = hist.iloc[29::30][["episode","target_speed"]].copy()
    for k,a in [("physical",pred),("cv",cv)]:
        e = np.linalg.norm(a-y,axis=-1)
        tab[k+"_ADE"],tab[k+"_FDE"] = e.mean(1),e[:,-1]
    tab.to_csv(out/"controlled.csv",index=False)
    np.savez_compressed(out/"controlled.npz",physical=pred,cv=cv,truth=y)
    print("V12",tab.mean())


def adapted(net, poses, history=30, hold=True, drop=None):
    seq,cv,basis = map(np.stack,zip(*(prepare(p) for p in poses)))
    seq = seq[:,-(history-1):].copy()
    seq[:,0,2:] = 0  # remove any pre-window difference
    if drop is not None:
        seq[:,:,drop] = 0
    result = cv+net(torch.from_numpy(seq)).numpy()
    if hold:
        result[np.linalg.norm(cv[:,-1],axis=1)<1.5] = 0
    return result @ basis.transpose(0,2,1)


def measurements(root, out, model, mu, sd, confirm):
    net = ResidualGRU()
    net.load_state_dict(torch.load(root/"residual.pt",weights_only=True,map_location="cpu"))
    net.eval()
    keys = ["CV","Frozen","Flags","Hold","Adapted"]
    rows, traces = [], {}
    for seed in (range(300,306) if confirm else range(200,208)):
        d = np.load(root/("confirm" if confirm else "test")/f"{seed}.npz")
        p = d["pose"]
        if len(p)!=450 or not np.all(np.diff(d["frames"])==1):
            raise ValueError("Broken cadence")
        i = np.arange(29,420)
        poses = p[i[:,None]+np.arange(-29,1)]
        truth = p[i[:,None]+np.arange(1,31),:2]-p[i,None,:2]
        preds = dict(zip(keys,d["pred"][:-30].transpose(1,0,2,3)))
        np.testing.assert_allclose(adapted(net,poses),preds["Adapted"],atol=2e-5)
        v = p[i,:2]-p[i-1,:2]
        np.testing.assert_allclose(preds["CV"],v[:,None]*np.arange(1,31)[:,None],atol=1e-5)
        ang = np.where(np.linalg.norm(v,axis=1)>.1,np.arctan2(v[:,1],v[:,0]),np.deg2rad(p[i,2]))
        c,s = np.cos(ang),np.sin(ang)
        z = model(torch.from_numpy(encode(d["inputs"][:-30,:,:8],mu,sd))).numpy()
        preds["Physical"] = z @ np.array([[c,s],[s,-c]]).transpose(2,0,1)
        for n in [10,20]:
            preds[f"H{n}"] = adapted(net,poses,n)
        preds["NoHold"] = adapted(net,poses,hold=False)
        preds["NoDV"] = adapted(net,poses,drop=slice(2,4))
        preds["NoV"] = adapted(net,poses,drop=slice(0,2))
        # Each perturbation is shared across overlapping windows of the same episode.
        for sigma in [.01,.05,.10]:
            noisy = p.copy()
            noisy[:,:2] += np.random.default_rng(seed+2026).normal(0,sigma,(len(p),2))
            jitter = noisy[i[:,None]+np.arange(-29,1)]
            offset = noisy[i,None,:2]-p[i,None,:2]
            preds[f"N{sigma}"] = adapted(net,jitter)+offset
            preds[f"CV{sigma}"] = (noisy[i,:2]-noisy[i-1,:2])[:,None]*np.arange(1,31)[:,None]+offset
        for key,a in preds.items():
            e = np.linalg.norm(a-truth,axis=2)
            rows.append([seed,key,len(e),e.mean(),e[:,-1].mean(),np.median(e[:,-1]),np.quantile(e[:,-1],.95)])
        np.savez_compressed(out/f"forecast_{seed}.npz",truth=truth,**preds)
    df = pd.DataFrame(rows,columns=["episode","method","n","ADE","FDE","median","p95"])
    name = "confirm" if confirm else "test"
    df.to_csv(out/f"{name}_scores.csv",index=False)
    means=df.groupby("method")[["ADE","FDE"]].mean()
    print(name,means.round(4))
    means.to_csv(out/f"{name}_means.csv")
    paired = df.pivot(index="episode",columns="method",values="FDE")
    results=[]
    for k in ["CV","Frozen","Physical","NoHold"]:
        diff=(paired.Adapted-paired[k]).to_numpy()
        boot=np.random.default_rng(2026).choice(diff,(20000,len(diff))).mean(1)
        nz=diff[diff!=0]
        results.append([k,diff.mean(),*np.quantile(boot,[.025,.975]),int(sum(diff<0)),
                        binomtest(int(sum(nz<0)),len(nz)).pvalue if len(nz) else 1.,
                        wilcoxon(nz,method="exact").pvalue if len(nz) else 1.])
    stat=pd.DataFrame(results,columns=["method","delta","lo","hi","wins","sign","wilcoxon"])
    stat["adjusted_sign"]=holm_adjust(stat.sign.to_numpy())
    stat.to_csv(out/f"{name}_stats.csv",index=False)
    print(stat)
    if confirm:
        return
    full=importlib.import_module("06_live_inference").TrajPilotInferenceEngine(torch.device("cpu"))
    raw = d["inputs"][50]
    bench=[]
    for key,m,x in [("Frozen",full.model,full.normalizer.transform_history(raw)),
                    ("Physical",model,encode(raw[:,:8],mu,sd)),
                    ("Adapted",net,prepare(poses[50])[0])]:
        batch = torch.from_numpy(x)[None]
        for j in range(330):
            t=time.perf_counter_ns()
            m(batch)
            dt=(time.perf_counter_ns()-t)/1e6
            if j>=30:
                bench.append([key,sum(v.numel() for v in m.parameters()),j,dt])
    pd.DataFrame(bench,columns=["model","parameters","repeat","ms"]).to_csv(out/"latency.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    root,data,out=map(Path,sys.argv[1:4])
    out.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        args=checkpoint(data)
        controlled(data,out,*args)
        measurements(root,out,*args,False)
        if (root/"confirm/305.json").exists():
            measurements(root,out,*args,True)
