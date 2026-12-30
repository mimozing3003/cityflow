from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out = Path(sys.argv[1])
scores,trace,checks = [pd.read_csv(out/(key+'.csv')) for key in ('scores','trace','checks')]
fresh = scores[scores.seed.between(3601,3609)]
checks = checks[checks.seed<3610]
names = list(fresh.model.unique())
colors = ['#889ca9','#ad5743','#6872af','#496077','#d48722','#00766a']
whole = fresh[fresh.phase=='whole']
brake = fresh[fresh.phase=='braking']
town = brake[brake['map']=='Town03']
def avg(d):
    return d.groupby('model')[['ADE','FDE']].mean().loc[names]
def gain(d):
    return 100*(1-avg(d).FDE.iloc[-1]/avg(d).FDE.iloc[-2])
def page(title,sub):
    global fig
    fig=plt.figure(figsize=(9,11))
    label(.94,title,20)
    label(.9,sub,11)
def label(y,text,size=10):
    fig.text(.075,y,text,color='#153549',fontsize=size,weight='bold' if size>=13 else 'normal')
def bars(d,pos,title):
    ax = fig.add_axes([.21,pos,.68,.177])
    vals = avg(d).FDE
    obj = ax.barh(names,vals,color=colors)
    ax.invert_yaxis()
    ax.set_xlim(0,vals.max()*1.2)
    ax.bar_label(obj,fmt='%.3f',padding=4)
    ax.set_title(title,loc='left',weight='bold')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
def finish():
    label(.035,'TrajPilot    /    CARLA 0.9.16    /    10 Hz    /    V1 replay uses the I-294 rebuild, original I-24 weights unavailable.',9)
    pdf.savefig(fig)
    plt.close(fig)
with PdfPages(out/'traffic.pdf') as pdf:
    page('Braking with traffic on three CARLA maps','Nine fresh runs   /   15 background cars per run   /   lower endpoint error is better')
    bars(whole,.655,'All forecasts   •   mean three-second endpoint error (m)')
    bars(town,.39,'Town03   •   forecasts issued in the first 3 s of scripted braking (m)')
    label(.31,'What changed',14)
    label(.273,'V2 Plus 3 estimates how far the car will travel before it stops when recent speeds fall quickly.')
    label(.248,'At higher speeds it also gives more weight to V2 Plus. Only the last 30 positions are inputs.')
    label(.202,f'Town03 braking FDE fell {gain(town):.1f}% versus V2 Plus 2. The whole-run change across all maps')
    label(.177,f'was {gain(whole):+.1f}% in favour of the update. These averages give each eligible run equal weight.')
    label(.13,'The first braking forecast already includes one observation after the command. The model')
    label(.105,'cannot see the command or future traffic. Autopilot and scripted braking controlled the car.')
    finish()
    page('Town03   /   before and after braking','Each point shows the endpoint error of a forecast issued at that time.')
    for j,seed in enumerate(town.seed.unique()):
        d=trace[trace.seed==seed]
        ax=fig.add_axes([.12,.637-.28*j,.8,.197])
        ax.axvspan(0,3.5,color='#edf1f4')
        for k in [4,5]:
            ax.plot(d.time,d[names[k]],label=names[k],color=colors[k],lw=2)
        ax.set_title(f'Run {seed}    /    shaded interval = brake command',loc='left')
        ax.set_ylabel('FDE (m)')
        ax.set_xlabel('Forecast time relative to braking (s)')
        ax.legend(frameon=False,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    label(.267,'Town03 mean endpoint error by phase',14)
    for j,phase in enumerate(['before','braking','recovery']):
        vals=avg(fresh[(fresh['map']=='Town03')&(fresh.phase==phase)]).FDE
        label(.228-.029*j,f'{phase.capitalize():12}     V2 Plus 2   {vals.iloc[-2]:.3f} m      /      V2 Plus 3   {vals.iloc[-1]:.3f} m')
    label(.114,'Before covers 3 s preceding the command. Recovery covers 3 s from brake release.')
    label(.087,'Both runs start at spawn 30 with different seeds and brake timings. They share a route start.')
    finish()
    page('Run-by-run results','Mean error in metres. Positive differences indicate lower error for V2 Plus 3.')
    table=whole.pivot(index=['map','seed'],columns='model',values='FDE')[names]
    table['Gain']=table.iloc[:,-2]-table.iloc[:,-1]
    ax=fig.add_axes([.04,.58,.92,.275])
    ax.axis('off')
    cells=[[m,str(seed)]+[f'{x:.3f}' for x in r] for (m,seed),r in table.iterrows()]
    tab=ax.table(cellText=cells,colLabels=['Map','Seed']+names+['Gain'],bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#d6ebe9' if r==0 or c==7 else '#eef3f7')
    label(.53,'Average displacement error (ADE) and final displacement error (FDE)',13)
    for i,(name,row) in enumerate(avg(whole).iterrows()):
        label(.493-i*.028,f'{name}     /     ADE {row.ADE:.3f} m     /     FDE {row.FDE:.3f} m')
    label(.292,'Scope and checks',14)
    label(.255,f'{brake.seed.nunique()} runs reached the scripted braking condition. The other runs remain in the overall scores.')
    label(.23,f'Between {checks.moving_NPCs.min()} and {checks.moving_NPCs.max()} of 15 background cars travelled more than 1 m in each run.')
    label(.205,'Each run contains 391 overlapping forecasts. These are correlated observations.')
    label(.18,'All six predictors used the same paths. All saved predictions were checked by replay.')
    label(.14,'The earlier Town03 run 2506 guided development. It is excluded from these charts.')
    extra=avg(scores[(scores.seed==3610)&(scores.phase=='braking')]).FDE
    label(.115,'Town05 missed both braking triggers. A separate early brake test (3610) is excluded above.')
    label(.09,f'Supplemental braking FDE for V2 Plus 2 and 3 was {extra.iloc[-2]:.3f} m and {extra.iloc[-1]:.3f} m.')
    finish()
print(avg(whole),avg(town),avg(brake),table.Gain)
