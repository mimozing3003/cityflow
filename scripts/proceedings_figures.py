"""Build exhibit set from verified outputs. Run from the evidence root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from cycler import cycler

out=Path("paper/figures")
out.mkdir(exist_ok=True,parents=True)
colors=["#173f5b","#bb4b23","#007568","#7e5099","#677321","#496fc0"]
plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.prop_cycle":cycler(color=colors),"pdf.fonttype":42,"svg.fonttype":"none"})
records=[]
def save(n,fig,title,source,description):
    for ext in ("pdf","png","svg"):
        fig.savefig(out/f"f{n:02}.{ext}",dpi=320,bbox_inches="tight",pad_inches=.035)
    plt.close(fig)
    records.append(dict(number=n,title=title,source=source,alt=description))

def chart(n,title,d,y,source,desc,line=False,labels=""):
    fig,ax=plt.subplots(figsize=(5.65,2.25))
    if line:
        d.plot(ax=ax,marker="o",lw=1.5,ms=4)
    else:
        d.plot.bar(ax=ax,rot=0,width=.72)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),frameon=False,ncol=4,fontsize=8.5)
    ax.set(ylabel=y,xlabel=labels,ylim=(0,None))
    ax.grid(axis="y",alpha=.2)
    ax.set_axisbelow(True)
    d.to_csv(out/f"f{n:02}.csv")
    save(n,fig,title,source,desc)

def diagram(n,title,steps,source):
    fig,ax=plt.subplots(figsize=(5.8,1.12))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    for i,text in enumerate(steps):
        x=.005+i*.257
        ax.add_patch(FancyBboxPatch((x,.14),.214,.73,boxstyle="round,pad=.006,rounding_size=.02",
                        ec=colors[i],fc="#f6f8fa",lw=1))
        ax.text(x+.107,.5,text,ha="center",va="center",color=colors[i],fontsize=8.7,fontweight="medium")
        if i<3:
            ax.annotate("",xy=(x+.253,.5),xytext=(x+.219,.5),arrowprops=dict(arrowstyle="->",color="#344b5e"))
    save(n,fig,title,source," then ".join(s.replace("\n"," ") for s in steps))

diagram(1,"Forecast evaluation",["Observed\npositions","History-only\nfeatures","30 predicted\npositions","Future path\nscoring"],"episodes.py and score_transfer.py")
diagram(2,"Simulator protocol",["8 training\nepisodes","One fixed\ncheckpoint","8 initial\nevaluations","6 additional\nevaluations"],"episodes.py and residual.py")
diagram(3,"Motion representation",["30 poses\nat 10 Hz","29 velocity\nvectors","Rotate by\nfinal yaw","Velocity and\nchange"],"residual.py")
diagram(4,"Coordinate transformation",["Map frame\nX and Y","Subtract\nlast position","Rotate to\nforward/right","Inverse rotate\nforecast"],"residual.prepare")
for n,name,k in [(5,"Full",16),(6,"Physical",8)]:
    diagram(n,name+" highway GRU",[f"{k} values\n{k} flags","128-unit\nprojection","2 GRU layers\n128 units","30 pairs of\noffsets"],"01_load_model.py and checkpoint configuration")
diagram(7,"Longitudinal projection",["Proposed\npath","Forward\nspeed","Clip changes\nthen floor","Integrate and\nrestore lateral"],"longitudinal.py")
diagram(8,"Sensor outage intervention",["Same road\nhistories","Record full\nforecast","Zero context\nvalues","Set missing\nflags"],"context_probe.py")
a=Path("analysis")
read=lambda f:pd.read_csv(a/f)
k=pd.concat([read("kcl.csv"),read("boost.csv")])
road=k.pivot(index="site",columns="method",values="FDE").loc[["I294","I90","Urban"]]
chart(9,"Matched I-294 endpoint errors",road.loc["I294"].sort_values().to_frame("I-294"),"FDE (m)","kcl.csv and boost.csv","KCL and vector ridge lead on I-294.")
test,confirm=[pd.read_csv(a/f"{s}_means.csv",index_col=0) for s in ["test","confirm"]]
for i,key in [(10,"ADE"),(11,"FDE")]:
    tab=pd.DataFrame({"Initial eight":test[key],"Additional six":confirm[key]}).loc[["Frozen","Physical","CV","Adapted"]]
    chart(i,"Matched simulator "+key,tab,key+" (m)","test_means.csv and confirm_means.csv","Adapted predictions have the smallest mean error in both sets.")
chart(12,"Corridor transfer",road[["CV","Ridge","KCL","Boost+KCL"]],"FDE (m)","kcl.csv and boost.csv","CV wins on the two external products.")
p=read("confirm_scores.csv").pivot(index="episode",columns="method",values="FDE")
chart(13,"Additional live runs",p[["CV","Physical","Adapted"]],"FDE (m)","confirm_scores.csv","Adapted FDE is lower than CV in each episode.",labels="Episode seed")
chart(14,"Paths failing the longitudinal rules",k.pivot(index="site",columns="method",values="violation_pct")[["Ridge","Vector","Boost","KCL"]],"Paths flagged (%)","kcl.csv and boost.csv","KCL satisfies the rules by construction.")
for i,keys,idx,title,label in [(15,["H10","H20","Adapted"],[10,20,30],"History truncation","Observed positions"),
        (17,["Adapted","NoDV","NoV","NoHold"],["Full","No change","No velocity","No hold"],"Adaptation ablations","")]:
    tab=pd.DataFrame({"Initial eight":test.FDE,"Additional six":confirm.FDE}).loc[keys]
    tab.index=idx
    chart(i,title,tab,"FDE (m)","test_means.csv and confirm_means.csv","Short histories worsen error." if i==15 else "Removing velocity or its change hurts the residual model.",labels=label)
d=pd.DataFrame({name:confirm.loc[ids,"FDE"].values for name,ids in
        [("Adapted",["Adapted","N0.01","N0.05","N0.1"]),("CV",["CV","CV0.01","CV0.05","CV0.1"])]},index=[0,1,5,10])
chart(16,"Position noise sensitivity",d,"FDE (m)","confirm_means.csv","At five centimetres noise, the adapted model loses its advantage.",True,"Added position noise per axis (cm, standard deviation)")
fig,ax=plt.subplots(figsize=(5.65,2.15))
for key,g in read("latency.csv").groupby("model"):
    ax.plot(np.sort(g.ms),np.arange(1,len(g)+1)/len(g),label=key)
ax.set(xlabel="CPU forward latency (ms, logarithmic scale)",ylabel="Cumulative fraction",xscale="log")
ax.legend(frameon=False)
save(18,fig,"CPU forward latency","latency.csv","Cumulative distribution of 300 post-warmup calls per model.")
z=np.load(a/"forecast_302.npz")
fig,axs=plt.subplots(1,2,figsize=(6.3,2.8),layout="constrained")
for ax,ix in zip(axs,[100,200]):
    for name,marker in zip(["truth","CV","Adapted"],[".","o","x"]):
        line=z[name][ix]
        ax.plot(*line.T,marker=marker,markevery=4,label=name,ms=4)
    ax.set(xlabel="Map X (m)",ylabel="Map Y (m)",title=f"Tick {ix+30}")
    ax.set_aspect("equal",adjustable="datalim")
axs[0].legend(frameon=False,loc="upper center",ncol=3,fontsize=7)
save(19,fig,"Departure and turn","forecast_302.npz, indices 100 and 200","Map displacements. CV and adapted paths overlap at rest on the left.")
fig,axs=plt.subplots(1,2,figsize=(5.8,2))
for ax,seed in zip(axs,[300,302]):
    ax.imshow(plt.imread(f"transfer/confirm/{seed}.png"))
    ax.axis("off")
    ax.set_title(f"Seed {seed}   /   tick 226",fontsize=9)
fig.tight_layout(pad=.1)
save(20,fig,"Live camera observations","transfer/confirm/300.png and 302.png","Two synchronized chase camera views from distinct spawns.")
(out/"generated_catalog.json").write_text(json.dumps(sorted(records,key=lambda x:x["number"]),indent=2))
