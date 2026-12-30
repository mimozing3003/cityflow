from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out = Path(sys.argv[1])
sim,road = [pd.read_csv(out/f'{s}.csv') for s in ('sim','road')]
models = list(road.model.unique())
colors = ['#8694a0','#a85235','#6274b7','#1e4161','#008675']
labels = ['Town01','Town03','Town05','I-294','I-90/I-94','Foggy Bottom']
data = pd.concat([sim,road])
means = data.groupby(['site','model'],sort=False)[['ADE','FDE']].mean()
means.to_csv(out/'means.csv')
plt.rcParams.update({'font.size':10,'text.color':'#15344a','axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False})
with PdfPages(out/'comparison.pdf') as pdf:
    for index,frame in enumerate([sim,road]):
        fig=plt.figure(figsize=(9,11))
        def title(y,line,size=11):
            fig.text(.075,y,line,fontsize=size,weight='bold' if size>=13 else 'normal')
        title(.94,['Nine live CARLA runs','Three real-world traffic datasets'][index],21)
        title(.9,['Three starts per map   /   45 seconds per run   /   391 overlapping forecasts per run',
                  'TGSIM   /   34,636 non-overlapping windows   /   10 Hz   /   3-second horizon'][index])
        title(.849,'Mean endpoint error in metres   •   lower is better',13)
        for i,site in enumerate(frame.site.unique()):
            sub=means.loc[site].loc[models]
            ax=fig.add_axes([.195,.66-i*.207,.67,.136])
            bars=ax.barh(models,sub.FDE,color=colors,height=.65)
            ax.invert_yaxis()
            ax.set_xlim(0,sub.FDE.max()*1.25)
            ax.bar_label(bars,fmt='%.3f',padding=4)
            ax.set_title(labels[index*3+i],loc='left',weight='bold')
            ax.tick_params(axis='y',length=0)
        title(.18,'How to read the comparison',13)
        lines = [
            ['All five predictors saw the same positions. Autopilot drove one Tesla Model 3.',
             'Each world reset used a different seed. The third run on each map included braking.',
             'No other traffic was spawned. These runs evaluate forecasts, not driving safety.',
             'V2 Plus 2 combines 80% tree prediction and 20% V2 Plus, selected on older runs.'],
            ['I-294 uses 547 held-out windows. I-90/I-94 and Foggy Bottom use 8,132 and 25,957.',
             'The road blend uses 70% trees, 20% pilot and 10% V2 Plus, chosen on I-294 validation.',
             'The same blend was used on all sites. No external site was used for fitting.',
             'At Foggy Bottom the gain over the pilot is only 0.009 m. Its significance is unknown.']
        ][index]
        for j,line in enumerate(lines):
            title(.148-.024*j,line,10)
        title(.032,'TrajPilot   /   V1 replay uses an I-294 rebuild. Original I-24 weights were unavailable.',9)
        pdf.savefig(fig)
        plt.close(fig)
    fig=plt.figure(figsize=(9,11))
    title(.94,'Where the forecasts improved',21)
    title(.899,'Change in three-second error from V2 Plus to V2 Plus 2, in metres')
    values=sim.pivot(index='seed',columns='model',values='FDE')
    gain=values['V2 Plus']-values['V2 Plus 2']
    ax=fig.add_axes([.22,.57,.66,.285])
    bars=ax.barh([f'{labels[i//3]}   {s}' for i,s in enumerate(gain.index)],gain,
                 color=np.where(gain>=0,colors[-1],colors[1]))
    ax.invert_yaxis()
    ax.axvline(0,color='grey',lw=.8)
    ax.bar_label(bars,fmt='%+.3f',padding=3)
    ax.margins(x=.22)
    title(.505,f'Positive values mean lower error. V2 Plus 2 improved in {(gain>0).sum()} of 9 runs.')
    title(.45,'Mean errors by model, in metres',14)
    ax=fig.add_axes([.07,.235,.86,.18])
    ax.axis('off')
    stats=[frame.groupby('model')[['ADE','FDE']].mean().loc[models] for frame in [sim,means.iloc[15:].reset_index()]]
    cells=[[name]+[f'{x:.3f}' for table in stats for x in table.loc[name]] for name in models]
    tab=ax.table(cellText=cells,colLabels=['Model','CARLA ADE','CARLA FDE','Road ADE','Road FDE'],bbox=[0,0,1,1])
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#c5e6e1' if r in (0,5) else '#eff3f7')
    title(.182,'ADE averages all 30 forecast points. FDE measures only the last point.',10)
    title(.155,'Each run or road site has equal weight. Windows within a run are correlated.',10)
    title(.128,'The two settings use separate training data. The road blend includes the simulator model.',10)
    title(.101,'After a road audit, the blended paths were checked against motion limits and clipped',10)
    title(.078,'where needed. These results are exploratory. The original paper is unchanged.',10)
    pdf.savefig(fig)
    print(*stats, gain)
