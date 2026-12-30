from model import *
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

base, out = map(Path, sys.argv[1:3])
ridge, pilot, files = load(base)
weights = np.load(out/'plus.npy')
assert digest(out/'plus.npy') == json.loads((out/'freeze.json').read_text())['weights']
rows, hashes = [], {}
for seed in range(1701, 1709):
    file = out/f'{seed}.npz'
    data = np.load(file)
    hashes[file.name] = digest(file)
    h, y = windows(file)
    p = data['predictions'].transpose(1, 0, 2, 3)
    assert len(h)==391 and np.allclose(np.diff(data['seconds']), .1)
    np.testing.assert_allclose(p, predict(h, ridge, pilot, weights), atol=1e-6)
    assert not audit(p[-1], features(h)[1]).any()
    distance = np.linalg.norm(np.diff(data['pose'], axis=0), axis=1).sum()
    for name, path in zip(names,p):
        e = np.linalg.norm(path-y, axis=2)
        rows.append([seed,int(data['spawn']),int(data['reduction']),int(data['brake']),
                     distance,name,e.mean(),e[:,-1].mean()])
df = pd.DataFrame(rows, columns=['seed','spawn','slow_pct','brake_tick','distance_m','model','ADE','FDE'])
df.to_csv(out/'scores.csv',index=False)
(out/'logs.json').write_text(json.dumps(hashes,indent=2))
avg = df.groupby('model')[['ADE','FDE']].mean().loc[names]
wide = df.pivot(index='seed',columns='model',values='FDE')[names]
print(avg, wide)

colors = ['#758797','#b65a33','#4264a1','#007669']
with PdfPages(out/'CARLA.pdf') as pdf:
    fig = plt.figure(figsize=(8.3,11.7))
    def label(y,s,size=11,bold=False):
        fig.text(.08,y,s,fontsize=size,color='#162f45',weight='bold' if bold else 'normal')
    label(.94,'TrajPilot   /   Live CARLA evaluation',21,True)
    label(.902,'Eight separate runs   |   Town10HD_Opt   |   3 s forecasts   |   10 Hz')
    label(.85,'Mean position error in metres   /   lower is better',14,True)
    for i,metric in enumerate(['ADE','FDE']):
        ax=fig.add_axes([.22,.655-i*.195,.65,.145])
        bars=ax.barh(names,avg[metric],color=colors,height=.65)
        ax.invert_yaxis()
        ax.bar_label(bars,fmt='%.3f',padding=4)
        ax.set_xlim(0,avg[metric].max()*1.22)
        ax.set_title(['Across all 30 future points','At the three-second endpoint'][i],loc='left',fontsize=11)
        ax.spines[['top','right','left']].set_visible(False)
    for i,name in enumerate(names[:3]):
        gain=100*(1-avg.FDE.iloc[-1]/avg.FDE[name])
        wins=(wide[name]>wide[names[-1]]).sum()
        label(.397-.026*i,f"V2 plus vs {name}     {abs(gain):.1f}% {'lower' if gain>=0 else 'higher'} mean FDE     |     lower in {wins} of 8 runs")
    label(.285,'What this comparison covers',14,True)
    label(.225,'V1 replay uses the saved I-294 ridge rebuild with motion limits. In the archive setup,\nit matched predictions on six earlier runs. The original I-24 paper weights\nwere unavailable. CV projects the current velocity forward.',10)
    label(.151,'V2 plus learns corrections for braking, turning and speed from earlier CARLA\nruns 100–105. Runs 106–107 selected the settings. The highway-trained pilot\nis shown separately. These results measure adaptation to this simulator.',10)
    label(.075,'Each model saw identical histories. Autopilot drove the car. Predictions did not\ncontrol it. One map and one vehicle type limit how far these findings apply.',10)
    pdf.savefig(fig)
    plt.close(fig)

    fig=plt.figure(figsize=(8.3,11.7))
    label(.94,'Endpoint error by run',21,True)
    label(.9,'Each world was reloaded with a new spawn point and Traffic Manager seed.')
    ax=fig.add_axes([.11,.57,.81,.26])
    wide.plot.bar(ax=ax,color=colors,rot=0,width=.82)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,fontsize=9)
    ax.set_ylabel('FDE (m)')
    ax.set_xlabel('Run seed')
    ax.spines[['top','right']].set_visible(False)
    table=df.iloc[::4,:5].to_numpy()
    cells=[[str(int(a)),str(int(b)),f'{c:.0f}%',str(int(d)) if d>0 else '—',f'{e:.1f}']+
           [f'{v:.3f}' for v in row] for (a,b,c,d,e),row in zip(table,wide.values)]
    ax=fig.add_axes([.055,.264,.89,.21])
    ax.axis('off')
    tab=ax.table(cellText=cells,colLabels=['Seed','Spawn','Slower','Brake','Trip (m)','CV','Replay','Pilot','Plus'],bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#d3e7eb' if not r else '#eff4f7' if r%2 else '#fafafa')
    label(.215,'Slower is the requested reduction from the speed limit. Brake gives the start\ntick of a 3.5 s brake command. The last four columns show FDE in metres.',10)
    label(.14,'Each 45 s run produced 391 overlapping windows. Each window uses 30 past\npositions and 30 future observations. Errors are averaged within each run,\nthen equally across runs. The 3,128 windows are correlated.',10)
    check=pd.read_csv(out/'sensitivity.csv')
    label(.097,f"V1 replay in the archive environment gave {check.archive_FDE.mean():.4f} m FDE vs {avg.FDE.iloc[1]:.4f} m live.",9)
    label(.065,'CARLA 0.9.16   /   Tesla Model 3   /   synchronous simulation   /   no other traffic',9)
    pdf.savefig(fig)
