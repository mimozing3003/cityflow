"""Run from the evidence directory with i24, verified and corridors subfolders."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("exhibits")
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.prop_cycle":plt.cycler(color=["#155976","#d65d30","#008779","#86609e"])})
a = pd.read_csv("i24/errors.csv.gz")
b = a[a.unique_start].copy()
b["partition"] = b.partition.replace("unseen_stress_test", "stress")
test = b[b.partition=="test"]
ref = pd.read_csv("i24/refit.csv.gz")
learn = pd.read_csv("i24/learning.csv")
t = pd.read_csv("corridors/windows.csv")
v = t[t.split.isin(["external","test"])]
l = pd.read_csv("verified/ticks.csv")
if len(l) < 60 or not (np.all(np.diff(l.frame)==1) and
                        np.array_equal(l.tick, np.arange(1,len(l)+1)) and
                        (l.inference == (l.tick>=30)).all()):
    raise ValueError("Invalid live frame sequence")
xy = l[["x","y"]].to_numpy()
ix = np.arange(29,len(l)-30)
future = xy[ix[:, None]+np.arange(1,31)]
pred = l[[f"{k}{j}" for j in range(1,31) for k in "xy"]].to_numpy()[ix].reshape(future.shape)
cv = xy[ix,None]+(xy[ix]-xy[ix-1])[:,None]*np.arange(1,31)[None,:,None]
diag = l.loc[ix, ["tick","speed_mps"]].copy()
for k, y in [("GRU",pred),("CV",cv)]:
    dist = np.linalg.norm(y-future, axis=2)
    if not np.isfinite(dist).all():
        raise ValueError("Nonfinite prediction")
    diag[k+" ADE"] = dist.mean(1)
    diag[k+" FDE"] = dist[:,-1]
diag.to_csv(out/"live_errors.csv",index=False)
print(diag.mean(),diag.groupby(diag.speed_mps<.5).mean())
print(v.groupby("site")[[c for c in v if c.endswith(("_ade","_fde"))]].mean().T)
print(test[["cv_gps_fde","full_gps_fde","physical_gps_fde"]].quantile([.5,.95,.99]))
scores = []
for which, group in [("all",a),("distinct",b)]:
    for split,g in group.groupby("partition"):
        for model in ["cv","full","physical"]:
            for target in ["gps","legacy"]:
                prefix = model+"_"+target+"_"
                scores.append([which,split,model,target,len(g),g[prefix+"ade"].mean(),g[prefix+"fde"].mean(),g[prefix+"fde"].quantile(.95)])
pd.DataFrame(scores, columns=["sample","partition","model","target","n","ade","fde","p95"]).to_csv(out/"replay.csv",index=False)
ref.groupby(["seed","split"])[["ade","fde"]].mean().to_csv(out/"seeds.csv")
fields = ["cv_gps_fde","full_gps_fde","physical_gps_fde"]
sessions = b.groupby(["partition","session_label"])[fields].mean()
sessions.to_csv(out/"sessions.csv")
corr = v.groupby("site")[["cv_fde","ridge_fde","bounded_fde"]].mean()
v.groupby(["site","run"])[[c for c in v if c.endswith(("_ade","_fde"))]].mean().to_csv(out/"runs.csv")
v.groupby("site")[[c for c in v if c.endswith(("_ade","_fde"))]].mean().to_csv(out/"transfer.csv")
def fig(n, data, ylabel, kind="bar", xlabel="", **kw):
    data.to_csv(out/f"fig{n:02}.csv")
    f, ax = plt.subplots(figsize=(7.1,3.25),layout="constrained")
    if kind == "bar":
        kw.update(rot=0, width=.72)
    data.plot(ax=ax, kind=kind, **kw)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis="y",alpha=.24)
    ax.set_axisbelow(True)
    if data.shape[1]>1:
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.19), ncol=4,frameon=False,fontsize=9)
    else:
        ax.get_legend().remove()
    for ext in ["png","pdf"]:
        f.savefig(out/f"fig{n:02}.{ext}",dpi=260)
    plt.close(f)
counts = pd.read_csv("i24/sessions.csv").groupby("split").windows.sum().rename(index={"unseen_stress_test":"stress"})
fig(1,pd.DataFrame({"Archived":counts,"Distinct starts":pd.read_csv("i24/counts.csv",index_col=0)["distinct"].rename(index={"unseen_stress_test":"stress"})}),"Windows")
m = b.groupby("partition")[fields].mean()
m.columns=["CV","Full GRU","Physical GRU"]
fig(2,m,"Mean FDE (m)")
q = test[fields].quantile(np.arange(.01,1,.01))
q.columns=m.columns
fig(3,q,"FDE (m)","line","Empirical quantile")
sess = sessions.loc["test"].copy()
sess.index = [i[:10] for i in sess.index]
sess.columns=m.columns
fig(4,sess,"Mean FDE (m)")
fig(5,learn.pivot(index="epoch",columns="seed",values="validation"),"Smooth L1 loss","line","Training epoch",marker=".")
r = ref.groupby(["seed","split"]).fde.mean().unstack()
r.columns=["Test","Stress"]
fig(6,r,"Mean FDE (m)",xlabel="Refit seed")
sel = pd.read_csv("corridors/selection.csv",index_col=0)
fig(7,sel,"Validation FDE (m)",xlabel="Ridge penalty")
corr.columns=["CV","Ridge","Bounded ridge"]
fig(8,corr,"Mean FDE (m)")
paths = np.load("corridors/paths.npz")
err = {site:np.linalg.norm(paths["bounded"][g.index]-paths["target"][g.index],axis=2).mean(0) for site,g in v.groupby("site")}
fig(9,pd.DataFrame(err,index=np.arange(1,31)/10),"Mean error (m)","line","Forecast time (s)")
fig(10,l.set_index("tick")[["speed_mps"]],"Speed (m/s)","line","Simulation tick")
fig(11,l.set_index("tick")[["latency_ms"]].dropna(),"Forward pass (ms)","line","Simulation tick",logy=True)
fig(12,diag.set_index("tick")[["GRU FDE","CV FDE"]],"FDE (m)","line","Forecast origin (tick)")
fig(13,diag.assign(state=np.where(diag.speed_mps<.5,"Below 0.5 m/s","At least 0.5 m/s")).groupby("state")[["GRU FDE","CV FDE"]].mean(),"Mean FDE (m)")
print("live stats",l.latency_ms.describe(),len(diag),sum(diag.speed_mps<.5))
