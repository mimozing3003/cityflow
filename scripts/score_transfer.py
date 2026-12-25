"""Recompute every matched error using only saved CARLA poses and live forecasts."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["CV","Frozen","Flag probe","Hold only","Residual"]


def score(root):
    out = root/"report"
    out.mkdir(exist_ok=True)
    frames, runs = [], []
    for seed in range(200,208):
        path = root/"test"/str(seed)
        meta = json.loads(path.with_suffix(".json").read_text())
        data = np.load(path.with_suffix(".npz"))
        p = data["pose"][:,:2]
        y = data["pred"]
        if (meta["seed"]!=seed or len(p)!=450 or y.shape!=(421,5,30,2)
                or not np.isfinite(y).all() or not np.all(np.diff(data["frames"])==1)):
            raise ValueError("Broken live record")
        ix = np.arange(29,len(p)-30)
        steps = np.arange(1,31)
        actual = p[ix[:,None]+steps] - p[ix,None]
        diff = p[ix]-p[ix-1]
        np.testing.assert_allclose(y[:-30,0],diff[:,None]*steps[:,None],atol=1e-6)
        speed = np.linalg.norm(diff,axis=1)*10
        err = np.linalg.norm(y[:-30]-actual[:,None],axis=-1)
        block = pd.DataFrame(dict(seed=seed,tick=ix+1,speed=speed,
                                  actual=np.linalg.norm(actual[:,-1],axis=1)))
        for j,key in enumerate(MODELS):
            block[key+" FDE"] = err[:,j,-1]
            block[key+" ADE"] = err[:,j].mean(1)
            block[key+" range"] = np.linalg.norm(y[:-30,j,-1],axis=1)
        frames.append(block)
        runs.append(meta)
    df = pd.concat(frames,ignore_index=True)
    df.to_csv(out/"origins.csv",index=False)
    meta = pd.DataFrame(runs).set_index("seed")
    if meta.spawn.nunique()!=8:
        raise ValueError("Repeated test spawn")
    fde = [m+" FDE" for m in MODELS]
    ade = [m+" ADE" for m in MODELS]
    stats = df.groupby("seed")[fde+ade].mean()
    meta.join(stats).to_csv(out/"episodes.csv")
    stop = df.speed<.5
    groups = {"All":df,"Slow":df[stop],"Moving":df[~stop],
              "Still at 3 s":df[stop & (df.actual<.05)],"Departing":df[stop & (df.actual>=.05)]}
    summary = pd.DataFrame({k:dict(n=len(g),**g.mean().to_dict()) for k,g in groups.items()}).T
    summary.to_csv(out/"groups.csv")
    print(stats[fde].round(3).to_string())
    print(summary[["n","actual","Frozen range"]+fde].round(3).to_string())
    print(summary[ade].round(3).to_string())
    # Paired bootstrap, resampling whole episodes only.
    draws = np.random.default_rng(2026).integers(0,8,(20000,8))
    intervals=[]
    for key in fde[:-1]:
        delta = (stats["Residual FDE"]-stats[key]).to_numpy()
        lo,hi = np.quantile(delta[draws].mean(1),[.025,.975])
        intervals.append([key,delta.mean(),lo,hi,int((delta<0).sum())])
    ci = pd.DataFrame(intervals,columns=["reference","delta","lo","hi","wins"])
    ci.to_csv(out/"paired.csv",index=False)
    print(ci)
    outage = pd.read_csv(root/"outage.csv",index_col=0)
    outage.index = [s[:10] for s in outage.index]
    outage.columns = ["Recorded","Neutral","Masked"]
    for num,src,cols,label in [
        (15,outage,list(outage.columns),"I-24 drive"),
        (16,stats,["Frozen FDE","CV FDE","Residual FDE"],"Episode seed"),
        (17,summary.loc[["Slow","Moving"]],fde,"Observed motion"),
        (18,summary.loc[["Still at 3 s","Departing"]],["actual","Frozen range","Residual range"],"Low-speed origins")]:
        table = src[cols].copy()
        table.to_csv(out/f"fig{num}.csv")
        table.columns=[k.replace(" FDE","").replace(" range","").title() if k!="CV FDE" else "CV" for k in cols]
        fig,ax = plt.subplots(figsize=(7.1,3.1),layout="constrained")
        table.plot.bar(ax=ax,rot=0,color=["#165675","#D65D30","#008779","#855399","#579AC6"],width=.8)
        ax.set(xlabel=label,ylabel="Mean endpoint range (m)" if num==18 else "Mean FDE (m)")
        ax.legend(ncol=len(cols),fontsize=9,loc="upper center",bbox_to_anchor=(.5,1.19),frameon=False)
        ax.spines[["top","right"]].set_visible(False)
        for ext in ("png","pdf"):
            fig.savefig(out/f"fig{num}.{ext}",dpi=220)
        plt.close(fig)


if __name__=="__main__":
    score(Path(sys.argv[1]))
