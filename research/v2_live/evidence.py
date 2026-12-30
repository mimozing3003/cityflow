"""Regenerate public report and README chart from measured scores."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out=Path(sys.argv[1])
s,r,c=[pd.read_csv(out/(f+'.csv')) for f in ('scores','road','checks')]
prior,new='V2 Plus 4','V2 Plus 5'
models=[n for n in s.model.unique() if n!='No neighbours']
whole=s[s.phase=='whole'].groupby('model')[['ADE','FDE']].mean().loc[models]
ego=s[(s.kind=='ego')&s.model.isin([prior,new])]
ph=ego.groupby(['phase','model']).FDE.mean().unstack().loc[['before','onset','braking','recovery']]
roads=r[r.group=='all'].pivot(index='model',columns='site',values='FDE').loc[models]
colors=['#ac7841','#007467']
def page(name,sub):
    global fig
    fig=plt.figure(figsize=(9,11))
    text(.94,name,20)
    text(.9,sub,11)
def text(y,body,size=10):
    fig.text(.075,y,body,fontsize=size,weight='bold' if size>=13 else 'normal',color='#102940')
def finish():
    text(.035,'TRAJPILOT     /     V2 PLUS 5      •      3 s horizon      •      Distances in metres      •      Lower errors are better',9)
    pdf.savefig(fig)
    plt.close(fig)
def table(y,height,cols,rows):
    ax=fig.add_axes([.065,y,.87,height])
    ax.axis('off')
    tab=ax.table(cellText=rows,colLabels=cols,bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (i,k),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#c8ece5' if i==0 else '#edf3f7' if i%2 else '#f6f8fb')
def paired(ax,d,labels):
    d.plot.barh(ax=ax,color=colors,width=.7,legend=False)
    ax.invert_yaxis()
    ax.set_yticklabels(labels)
    ax.set_xlim(0,d.max().max()*1.2)
    for bars in ax.containers:
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False)
with PdfPages(out/'evaluation.pdf') as pdf:
    page('Unexpected braking in CARLA','12 fresh runs   /   Town01, Town03 and Town05   /   15 background vehicles per run')
    text(.84,'Mean endpoint error by forecast time',14)
    paired(fig.add_axes([.25,.52,.63,.26]),ph,['Before command','First 0.5 s','First 3 s','After release'])
    text(.462,'The first half-second improved by 19.5%. Recovery error increased by 2.6%.',12)
    text(.414,'Five ego brake events qualified. The sixth run stayed below the trigger conditions. Before covers')
    text(.39,'up to 2 s before the command. The 0.5 s interval is part of the first 3 s. Recovery starts at release.')
    text(.34,'Whole-run comparison on the same 4,692 forecasts',13)
    table(.113,.2,['Model','ADE','FDE'],[[n,f'{v.ADE:.3f}',f'{v.FDE:.3f}'] for n,v in whole.iterrows()])
    text(.079,'V2 Plus 4 had the lowest overall error. V1 replay uses an I-294 rebuild. Original I-24 weights were unavailable.',9)
    finish()
    page('How much can the model anticipate?','The brake timing was randomized and hidden from every predictor.')
    a=ego[ego.phase=='before'].pivot(index='seed',columns='model',values='FDE')
    paired(fig.add_axes([.22,.562,.66,.26]),a,[f'Run {i}' for i in a.index])
    text(.49,'One event accounts for most of the gain',14)
    text(.451,'Before braking, mean FDE fell from 12.629 m to 11.510 m. Without Town03 run 5802, the mean')
    text(.426,'gain was only 0.050 m. The update shortens high-speed forecasts. It cannot see driver intent.')
    text(.377,'After a sharp observed speed drop, the model limits projected distance using recent')
    text(.352,'deceleration. That rule can also shorten forecasts during normal driving.')
    text(.292,'Experiment design',14)
    text(.254,'Each map had two planned ego brake runs, one lead-car brake and one unscripted control.')
    text(.229,'The ego brake used 0.85 input for 3.5 s. Autopilot handled driving outside the script.')
    text(.204,'All runs contributed 391 overlapping windows. Event scores give each qualifying run equal weight.')
    text(.16,'The road and simulator settings differ. The road setting starts with the earlier highway model.')
    text(.135,'This is a forecasting study. No prediction controlled a car or established driving safety.')
    finish()
    page('Surrounding vehicles on two highways','TGSIM   /   547 held-out I-294 windows and 8,132 external I-90/I-94 windows')
    text(.848,'Mean endpoint error across all windows',14)
    table(.552,.26,['Model','I-294','I-90/I-94'],[[n,f'{v.I294:.4f}',f'{v.I90:.4f}'] for n,v in roads.iterrows()])
    text(.5,'Isolating the neighbour adjustment',14)
    tab=r[r.group=='all'].pivot(index='site',columns='model',values='FDE')
    effect=tab[['No neighbours',new]].rename(columns={'No neighbours':'Traffic adjustment off',new:'Traffic adjustment on'})
    paired(fig.add_axes([.195,.275,.69,.142]),effect,['I-294','I-90/I-94'])
    text(.214,'I-294 had 332 candidate leaders. None met the closing and braking thresholds. On I-90/I-94,')
    text(.188,'222 forecasts changed and 204 improved. The mean FDE reduction across all 8,132 was 2.66%.')
    text(.146,'Each neighbour shared the same recording and seven timestamps with the target. Filtered')
    text(.121,'positions were used. A vehicle ahead in the same corridor is a candidate, not a confirmed leader.')
    text(.08,'V2 Plus 5 uses the V2 Plus 2 road model. Its full difference from V2 Plus 4 cannot be attributed to traffic.')
    finish()
    page('Run ledger','All forecasts use the same targets within a run. Commands are listed only if triggered.')
    w=s[s.phase=='whole'].pivot(index='seed',columns='model',values='FDE')
    table(.455,.39,['Seed','Map','Command','V2 Plus 4','V2 Plus 5'],
          [[v.seed,v['map'],v.kind if v.command>=0 else 'none',f'{w.loc[v.seed,prior]:.3f}',f'{w.loc[v.seed,new]:.3f}'] for _,v in c.iterrows()])
    text(.399,'Additional checks',14)
    text(.357,'Every stored forecast was replayed from positions up to the prediction time. The surrounding')
    text(.332,'vehicle test also includes a paired comparison with the same model and traffic adjustment off.')
    text(.288,'ADE averages the errors at all 30 future positions. FDE measures the last position only.')
    text(.263,'The highway windows do not overlap within a track, but many observations share a recording.')
    text(.217,'Only three held-out runs on I-294 and two on I-90/I-94 were available. These benchmarks')
    text(.192,'were used previously. Results are descriptive and do not establish generalisation to new sites.')
    text(.145,'The earlier V2 Plus 3 and 4 models retain their simulator settings on the road data.')
    text(.12,'Foggy Bottom was excluded because its file did not supply a run identifier.')
    finish()
