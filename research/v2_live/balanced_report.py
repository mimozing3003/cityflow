"""Regenerate the charts from the published, unrounded measurements."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out=Path(sys.argv[1])
s,c,r=[pd.read_csv(out/(n+'.csv')) for n in ['scores','checks','highways']]
names=[n for n in s.model.unique() if 'neighbours' not in n]
last=names[-3:]
whole=s[s.phase=='whole']
avg=whole.groupby('model')[['ADE','FDE']].mean().loc[names]
ego=s[(s.kind=='ego')&s.model.isin(last)]
order=['before','onset','braking','recovery','accelerating']
events=ego.groupby(['phase','model']).FDE.mean().unstack().loc[order,last]
wide=whole.pivot(index='seed',columns='model',values='FDE')[last]
maps=whole.groupby(['map','model']).FDE.mean().unstack()[last]
r['total']=r.n*r.FDE
road=r.groupby(['site','group','model'])[['n','total']].sum()
table_road=(road.total/road.n).unstack()
allsites=table_road.xs('all',level='group').T.loc[names]
colors=['#566c97','#bd6a25','#007968']
def page(title,sub):
    global fig
    fig=plt.figure(figsize=(9,11))
    note(.936,title,20)
    note(.894,sub,11)
def note(y,txt,sz=10):
    fig.text(.075,y,txt,fontsize=sz,weight='bold' if sz>=13 else 'normal',color='#142f45')
def finish():
    note(.034,'TrajPilot CityFlow     /     V2 Plus 6     •     3-second forecasts     •     Errors in metres     •     Lower is better',9)
    pdf.savefig(fig)
    plt.close(fig)
def table(y,h,cols,rows):
    ax=fig.add_axes([.062,y,.876,h])
    ax.axis('off')
    tab=ax.table(cellText=rows,colLabels=cols,bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (i,k),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#c9e9e5' if i==0 else '#e8eff5' if i%2 else '#f3f7fa')
def plot(data,labels,y,h):
    ax=fig.add_axes([.222,y,.657,h])
    data.iloc[:,::-1].plot.barh(ax=ax,width=.79,color=colors[::-1],legend=False)
    ax.set_yticklabels(labels)
    ax.set_ylabel('')
    ax.invert_yaxis()
    ax.set_xlim(0,data.max().max()*1.21)
    for bars in ax.containers:
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
    ax.spines[['left','top','right']].set_visible(False)
    handles,legend=ax.get_legend_handles_labels()
    ax.legend(handles[::-1],legend[::-1],loc='lower left',bbox_to_anchor=(0,1),ncol=3,frameon=False)
def frow(row):
    return [f'{v:.3f}' for v in row]

with PdfPages(out/'recovery.pdf') as pdf:
    page('Braking and acceleration recovery',f'{len(c)} fresh CARLA runs   /   4 maps   /   15 traffic vehicles per run   /   10 Hz')
    note(.84,'Mean endpoint error by map',14)
    plot(maps,maps.index,.527,.255)
    note(.463,'All models on the same forecast windows',14)
    table(.165,.272,['Model','Mean path error','Endpoint error'],[[n,*frow(v)] for n,v in avg.iterrows()])
    note(.125,'ADE averages the 30 position errors. FDE measures only the final point. Runs have equal weight.')
    note(.098,'V1 replay uses the I-294 ridge rebuild. The original I-24 paper checkpoint was unavailable.')
    note(.071,'The model never controlled the car. Autopilot and scripted braking determined the observed paths.')
    finish()

    count=int(((c.kind=='ego')&(c.command>=0)).sum())
    page('What happens when braking starts?',f'{count} triggered ego brakes   /   0.85 brake input for 3.5 s   /   timing hidden from predictors')
    note(.84,'Endpoint error by time of forecast',14)
    plot(events,['Before','First 0.5 s','First 3 s','Recovery','Accelerating'],.44,.349)
    note(.379,'How to read the intervals',14)
    note(.339,'Before covers up to 2 s preceding the command. The first 0.5 s overlaps the first 3 s. Recovery')
    note(.314,'covers 3 s from brake release. Accelerating keeps recovery frames gaining over 0.4 m/s in 0.4 s.')
    note(.274,'Each eligible event has equal weight. The table shows event counts and overlapping forecasts.')
    table(.104,.145,['Phase','Events','Forecasts'],[[k.title(),len(g),g.windows.sum()] for k in order
           for g in [ego[(ego.phase==k)&(ego.model==last[-1])]]])
    note(.067,'Errors before a hidden command measure forecast accuracy. They do not prove intent detection.',9)
    finish()

    page('Real-world highway replay','TGSIM I-294 and I-90/I-94   /   33 single-vehicle I-24 GPS files   /   26,873 windows')
    note(.842,'Mean endpoint error across all windows',14)
    table(.548,.265,['Model','I-294','I-90/I-94','I-24 GPS'],
          [[n,*frow(v)] for n,v in allsites[['I294','I90','I24 GPS']].iterrows()])
    note(.489,'Observed motion before the forecast',14)
    labels={'I294':'I-294','I90':'I-90/I-94','I24 GPS':'I-24 GPS'}
    table(.236,.226,['Site','Motion','Count',*last],[[labels[k],g,int(road.loc[(k,g,last[0]),'n']),*frow(row)]
          for (k,g),row in table_road[last].iterrows() if g!='all'])
    note(.192,'Speed changes above +1 or below −1 m/s over a second define these groups. They are not')
    note(.168,'verified brake commands. V2 Plus 6 lost ground to V2 Plus 5 on I-294, including both groups.')
    note(.129,'The road branch uses the V2 Plus 5 road predictor with a bounded acceleration adjustment.')
    note(.105,'I-24 has no synchronized neighbours. The V2 pilot had the lowest overall I-24 GPS error.')
    note(.073,'Earlier V2 Plus 3 and 4 use their simulator settings. Compare each version within a dataset.',9)
    finish()

    page('Run ledger and overlap checks','Whole-run endpoint error. A dash means that no brake command was issued.')
    table(.395,.45,['Seed','Map','Brake target',*last],
          [[v.seed,v['map'],v.kind if v.command>=0 else '—',*frow(wide.loc[v.seed])] for _,v in c.iterrows()])
    note(.342,'Repeated routes affect how far these results generalise',13)
    note(.305,'The simulator forest used 31 earlier traffic episodes. Some starting locations repeat. Town02')
    note(.28,'was absent from this training set. No new episode was used to fit or select the model.')
    subset=s[s.phase=='unmatched']
    a=subset.groupby('model').apply(lambda d:np.average(d.FDE,weights=d.windows),include_groups=False)
    note(.237,f'{c.unmatched.sum():,} of {len(c)*391:,} position histories had no exact match after rounding the last 30 XY points to 1 cm.')
    note(.211,'Their pooled mean FDE was '+', '.join(f'{n} {a[n]:.3f} m' for n in last)+'.')
    note(.171,'This check cannot exclude similar routes. Forecasts overlap. Each site and phase has limited')
    note(.146,'independent evidence. The report describes these runs and does not establish driving safety.')
    note(.098,'TGSIM was reused. I-24 scores use local GPS coordinates and may include tracking noise.')
    finish()
    page('Where the gains were uneven','Paired comparisons on the same events and road windows')
    note(.839,'Ego recovery by event • endpoint error (m)',14)
    recovery=ego[ego.phase=='recovery'].pivot(index='seed',columns='model',values='FDE')[last]
    table(.584,.218,['Map','Run',*last],[[c[c.seed==k]['map'].iat[0],k,*frow(row)] for k,row in recovery.iterrows()])
    note(.541,'The largest improvement came from run 6901. Recovery was worse than both baselines in')
    note(.516,'Town05 run 6909 and Town02 run 6913. It also trailed V2 Plus 5 in run 6914.')
    note(.455,'Highway endpoint error by site (m)',14)
    plot(allsites.loc[last,['I294','I90','I24 GPS']].T,['I-294','I-90/I-94','I-24 GPS'],.178,.223)
    note(.12,'The small changes versus V2 Plus 5 are descriptive. Windows from one recording share driving')
    note(.095,'conditions. The simulator gain should not be assumed to transfer to a new road or vehicle.')
    finish()
print(avg,maps,events,wide,sep='\n')
