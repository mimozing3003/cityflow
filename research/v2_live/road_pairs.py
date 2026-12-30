"""Evaluate same-run, same-timestamp vehicle tracks without using future context."""
import json, sys, joblib
import pandas as pd
from surprise import models, predict, np, Path, constrain
from adapt import sites, tracks, forecast, baselines
from model import digest, design
from motion import audit
from interaction import predict_scene

NAMES=['CV','V1 replay','V2 pilot','V2 Plus','V2 Plus 2','V2 Plus 3','V2 Plus 4','No neighbours','V2 Plus 5','V4 no neighbours']


def index_tracks(file):
    d=pd.read_csv(file)
    d.columns=d.columns.str.lower()
    d=d[d.type_most_common.isin(['small-vehicle','large-vehicle'])].copy()
    d['tick']=(d.time*10).round().astype(int)
    assert np.allclose(d.tick,d.time*10,atol=1e-5,rtol=0)
    d=d.sort_values(['run_index','id','tick']).reset_index(drop=True)
    assert not d.duplicated(['run_index','id','tick']).any()
    xy=d[['xloc_kf','yloc_kf']].to_numpy()
    ticks=d.tick.to_numpy()
    runs=d.run_index.to_numpy()
    ids=d.id.to_numpy()
    assert np.isfinite(xy).all()
    frames=d.groupby(['run_index','tick']).indices
    def aligned(k,n):
        j=np.maximum(0,k-n)
        return (ticks[k]-ticks[j]==n)&(ids[k]==ids[j])&(runs[k]==runs[j])
    def get(run,track,start):
        k=frames[run,round(start*10)+29]
        ego,=k[ids[k]==track]
        other=k[(ids[k]!=track)&aligned(k,6)]
        assert aligned(ego,29)
        length=30
        while length<120 and aligned(ego,length):
            length+=1
        return xy[ego-length+1:ego+1],xy[other[None,:]+np.arange(-6,1)[:,None]]
    return get


def main(base,old,multi,raw,out):
    assert digest(multi/'experts.joblib')==json.loads((multi/'lock.json').read_text())['sha256']
    expert=joblib.load(multi/'experts.joblib')['road']
    weights=models(base,old,multi)
    bench=baselines(base,old)
    index=pd.read_csv(base/'Marked_revision/private/index.csv')
    rows=[]
    paired=[]
    hashes={}
    for site in ['I294','I90']:
        file,=(raw/('TGSIM_'+sites[site])).glob('*.csv')
        hashes[file.name]=digest(file)
        h,y,split=tracks(base,raw,site)
        mask=np.isin(split,['test','external'])
        h,y=h[mask],y[mask]
        ref=np.load(base/f'Marked_revision/private/{site}.npz')
        np.testing.assert_allclose(y,ref['truth'],atol=1e-7)
        meta=index[index.site==site].loc[mask]
        get=index_tracks(file)
        paths=forecast(h,bench,expert)
        speed=design(h)[1]
        road=constrain(paths[-1],speed)
        results,states=[],[]
        for i,row in enumerate(meta.itertuples()):
            history,cars=get(row.run,row.track,row.start)
            np.testing.assert_allclose(history[-30:],h[i],atol=1e-7)
            p,state=predict(history,cars,*weights,road_base=road[i:i+1])
            v4_off=predict_scene(history,cars,*weights)[0][6,0]
            results.append(np.concatenate([p[:,0],v4_off[None]]))
            states.append(state)
        p=np.array(results)
        np.testing.assert_allclose(p[:,1],ref['Ridge+KCL'],atol=1e-6)
        assert not audit(p[:,8],speed).any()
        err=np.linalg.norm(p-y[:,None],axis=3)
        assert np.isfinite(err).all()
        for i,(found,active) in enumerate(states):
            paired.append([site,i,found,active,*err[i,[9,6,7,8],-1]])
        for group,ix in [('all',np.ones(len(h),bool)),('lead',np.array(states)[:,0]),('changed',np.array(states)[:,1])]:
            if not ix.any():
                continue
            for k,name in enumerate(NAMES):
                e=err[ix,k]
                rows.append([site,group,len(e),meta.loc[ix,'run'].nunique(),name,e.mean(),e[:,-1].mean()])
            print(site,group,ix.sum(),err[ix,:,-1].mean(0).round(5),flush=True)
    pd.DataFrame(rows,columns=['site','group','windows','runs','model','ADE','FDE']).to_csv(out/'road.csv',index=False)
    pd.DataFrame(paired,columns=['site','window','lead','active','V4off','V4','V5off','V5']).to_csv(out/'pairs.csv',index=False)
    (out/'sources.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
