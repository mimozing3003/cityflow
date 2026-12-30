from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out=Path(sys.argv[1])
s,c,tr=[pd.read_csv(out/(f+'.csv')) for f in ['scores','checks','traces']]
names=list(s.model.unique())
old,off,new=names[-3:]
palette=['#9da8af','#aa5844','#8599c8','#496785','#715590','#d17b19','#809184','#007468']
def results(phase,kind=None):
    q=s[s.phase==phase]
    if kind:
        q=q[q.kind==kind]
    return q.groupby('model')[['ADE','FDE']].mean().loc[names]
def compare(d):
    return 100*(1-d.FDE[new]/d.FDE[old])
allruns=results('whole')
early=results('anticipation')
recover=results('recovery','ego')
before=results('before','ego')
wide=s[s.phase=='whole'].pivot(index='seed',columns='model',values='FDE')[names]
event=s[(s.phase=='anticipation')&(s.model==new)]
def text(y,line,size=10):
    fig.text(.075,y,line,fontsize=size,color='#153249',weight='bold' if size>=13 else 'normal')
def page(title,sub):
    global fig
    fig=plt.figure(figsize=(9,11))
    text(.94,title,20)
    text(.90,sub,11)
def end():
    text(.035,'TrajPilot    /    CARLA 0.9.16    /    10 Hz    /    Three-second forecasts    /    Lower errors are better',9)
    pdf.savefig(fig)
    plt.close(fig)
def bars(d,y,title):
    ax=fig.add_axes([.225,y,.64,.22])
    values=d.FDE
    bars=ax.barh(names,values,color=palette)
    ax.invert_yaxis()
    ax.set_xlim(0,values.max()*1.22)
    ax.bar_label(bars,fmt='%.3f',padding=4)
    ax.spines[['left','top','right']].set_visible(False)
    ax.set_title(title,loc='left',weight='bold')
def table(y,height,cols,rows):
    ax=fig.add_axes([.055,y,.89,height])
    ax.axis('off')
    tab=ax.table(cellText=rows,colLabels=cols,bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (r,k),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#cae4df' if r==0 or k==len(cols)-1 else '#ecf2f6')
with PdfPages(out/'interactions.pdf') as pdf:
    page('Forecasting in moving traffic','Nine fresh runs across Town01, Town03 and Town05   /   15 background cars per run')
    bars(allruns,.603,'Mean final displacement error (m)')
    text(.532,'Where the change came from',14)
    text(.49,f'V2 Plus 3 averaged {allruns.FDE[old]:.3f} m. Using recent cruising speed alone changed that to {allruns.FDE[off]:.3f} m.')
    text(.461,f'Adding nearby traffic brought the error to {allruns.FDE[new]:.3f} m. The combined reduction was {compare(allruns):.1f}%.')
    text(.418,'“No neighbours” uses the new recovery rule with the traffic adjustment disabled.')
    text(.389,'The full predictor uses up to 12 s of ego positions and seven observations of other cars.')
    text(.36,'Previous models saw the same forecast times and targets using their original inputs.')
    text(.30,'Mean errors by version (m)',14)
    table(.096,.174,['Model','ADE','FDE'],[[n,f'{r.ADE:.3f}',f'{r.FDE:.3f}'] for n,r in allruns.iterrows()])
    text(.068,'V1 replay is the I-294 ridge rebuild. The original I-24 paper weights were unavailable.',9)
    end()
    page('When the car ahead brakes','The lead car received a brake command. The forecast model could see only vehicle positions.')
    bars(early,.616,'Endpoint error before the ego car slows (m)')
    text(.536,f'{int(event.windows.sum())} overlapping forecasts across {len(event)} runs',14)
    text(.504,'The interval starts once the lead car loses 0.5 m/s and ends when the ego car loses 0.5 m/s.')
    text(.478,'Both changes use speed just before the command. Each eligible run has equal weight.')
    text(.452,'This measures forecast error during a short response interval, not brake detection accuracy.')
    text(.427,'Town05 had no eligible interval. The chart uses seven Town03 and six Town01 forecasts.',9)
    lead=c[c.kind=='lead']
    for j,(_,row) in enumerate(lead.iterrows()):
        ax=fig.add_axes([.09+j*.296,.225,.25,.158])
        a=tr[(tr.seed==row.seed)&tr.seconds.between(-1,3)]
        ax.plot(a.seconds,a.ego_speed,color='#165278',label='Ego')
        ax.plot(a.seconds,a.target_speed,color='#ba6216',label='Lead')
        ax.axvline(0,ls=':',color='grey')
        ax.set_title(row['map']+'  /  '+str(row.seed),fontsize=10)
        ax.set_xlabel('Seconds from command',fontsize=9)
        ax.set_ylim(bottom=0)
        if not j:
            ax.set_ylabel('Speed (m/s)')
            ax.legend(fontsize=8)
    text(.14,'Unannounced braking of the ego car',13)
    text(.106,f'In the preceding 2 s, V2 Plus 3 averaged {before.FDE[old]:.3f} m and V2 Plus 4 averaged {before.FDE[new]:.3f} m.')
    text(.079,'Error rose 2.9% here. A hidden command has no guaranteed signal in position history.')
    end()
    page('Recovery and individual runs','Recovery covers the first 3 s after the ego brake was released, including any time still stopped.')
    bars(recover,.614,'Recovery endpoint error (m)')
    text(.547,'Whole-run endpoint error by seed (m)',13)
    table(.29,.225,['Map','Seed','Command','V2 Plus 3','No neighbours','V2 Plus 4'],
          [[r['map'],r.seed,r.kind if r.command>=0 else 'none']+[f'{wide.loc[r.seed,k]:.3f}' for k in [old,off,new]]
           for _,r in c.iterrows()])
    text(.232,f'The neighbour adjustment was active in {c.active.sum()} of 3,519 forecasts. The selector uses a narrow')
    text(.206,'corridor ahead and can miss bends or mistake another lane for the current lane.')
    text(.166,'Each run contributes 391 overlapping forecasts. ADE averages errors over all 30 future points.')
    text(.14,'FDE uses only the final point. Each map had one ego brake, one lead brake and one control.')
    text(.10,'These are simulation results. Autopilot and scripted inputs controlled the vehicles.')
    text(.074,'The study does not measure collision avoidance or real-road performance.')
    end()
for title,d in [('overall',allruns),('anticipation',early),('recovery',recover),('before',before)]:
    print(title,d.iloc[-3:],compare(d))
print(wide.iloc[:,-3:],event.windows.sum())
