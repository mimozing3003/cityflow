"""Fresh inference on TGSIM and a separate single-vehicle GPS evaluation."""
from road_pairs import index_tracks
from adapt import tracks,sites,forecast,baselines,design,digest
from balanced import predict,models,constrain,Path,np
from motion import audit
import sys,joblib,json,pandas as pd

NAMES=['CV','V1 replay','V2 pilot','V2 Plus','V2 Plus 2','V2 Plus 3','V2 Plus 4','V5 no neighbours','V2 Plus 5','V2 Plus 6']


def gps_windows(file):
    df=pd.read_csv(file)
    time=df.Time.to_numpy()
    lat,lon=np.radians(df[['LatitudeGPS','LongitudeGPS']].to_numpy().T)
    good=np.isfinite(lat+lon+time)&(abs(lat)<np.pi/2)&(abs(lon)<np.pi)&(lat!=0)&(lon!=0)
    groups=np.split(np.flatnonzero(good),np.where(abs(np.diff(time[good])-.1)>1e-5)[0]+1)
    for group in groups:
        for j in range(0,len(group)-59,60):
            ix=group[j:j+60]
            # Local tangent approximation centred at the forecast origin.
            origin=ix[29]
            xy=6371000*np.stack([(lon[ix]-lon[origin])*np.cos(lat[origin]),lat[ix]-lat[origin]],axis=1)
            yield xy


def evaluate(base,old,multi,raw,out):
    assert digest(multi/'experts.joblib')==json.loads((multi/'lock.json').read_text())['sha256']
    expert=joblib.load(multi/'experts.joblib')['road']
    bench=baselines(base,old)
    weights=(*models(base,old,multi),None)
    index=pd.read_csv(base/'Marked_revision/private/index.csv')
    rows=[]
    hashes={}
    def score(site,run,h,y,contexts):
        speed=design(h)[1]
        road=constrain(forecast(h,bench,expert)[-1],speed)
        results=[]
        for i,(history,cars) in enumerate(contexts):
            np.testing.assert_allclose(history[-30:],h[i],atol=1e-7)
            p,_=predict(history,cars,*weights,road_base=road[i:i+1])
            results.append(p[:,0])
        p=np.array(results)
        if site!='I24 GPS':
            ref=np.load(base/f'Marked_revision/private/{site}.npz')
            np.testing.assert_allclose(y,ref['truth'],atol=1e-7)
            np.testing.assert_allclose(p[:,1],ref['Ridge+KCL'],atol=1e-6)
        assert not audit(p[:,-1],speed).any()
        err=np.linalg.norm(p-y[:,None],axis=3)
        assert np.isfinite(err).all()
        # Descriptive motion strata determined from the observed speed history only.
        s=np.linalg.norm(np.diff(h,axis=1),axis=2)*10
        change=s[:,-3:].mean(1)-s[:,-13:-10].mean(1)
        for label,mask in [('all',np.ones(len(h),bool)),('slowing',change< -1),
                           ('accelerating',change>1)]:
            if mask.any():
                for k,name in enumerate(NAMES):
                    e=err[mask,k]
                    rows.append([site,run,label,len(e),name,e.mean(),e[:,-1].mean()])
        print(site,run,len(h),err[:,[6,8,9],-1].mean(0).round(4),flush=True)
        pd.DataFrame(rows,columns=['site','record','group','n','model','ADE','FDE']).to_csv(out/'highways.csv',index=False)
    for site in ['I294','I90']:
        file,=(raw/('TGSIM_'+sites[site])).glob('*.csv')
        hashes[site]=digest(file)
        h,y,split=tracks(base,raw,site)
        mask=np.isin(split,['test','external'])
        meta=index[index.site==site].loc[mask]
        get=index_tracks(file)
        score(site,0,h[mask],y[mask],(get(r.run,r.track,r.start) for r in meta.itertuples()))
    for i,file in enumerate(sorted((raw/'I24').rglob('*masterArray.csv')),1):
        sha=digest(file)
        if sha in hashes.values():
            continue
        hashes[f'gps{i}']=sha
        xy=np.stack(list(gps_windows(file)))
        h=xy[:,:30]
        y=(xy[:,30:]-xy[:,29:30])@design(h)[2]
        score('I24 GPS',i,h,y,((a,np.empty((7,0,2))) for a in h))
    (out/'highway_hashes.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
