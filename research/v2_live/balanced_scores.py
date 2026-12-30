"""Check every live prediction before exporting run and event metrics."""
import sys,csv,json
from balanced import frozen,models,predict,np,Path
from model import windows,design,digest
from motion import audit
from balanced_live import PLAN

NAMES = ['CV','V1 replay','V2 pilot','V2 Plus','V2 Plus 2','V2 Plus 3','V2 Plus 4','V5 no neighbours','V2 Plus 5','V2 Plus 6']


def evaluate(out,base,old,multi):
    weights=(*models(base,old,multi),frozen(out))
    # Flag repeated 30-position histories including near repeats at centimetre resolution.
    seen=set()
    sources=json.loads((out/'lock.json').read_text())['sources']
    def signature(row):
        return np.rint(row*100).astype('int32').tobytes()
    for name,sha in sources.items():
        folder={'36':'traffic03','47':'interactions04','58':'unexpected05'}[name[:2]]
        path=out.parent/folder/name
        assert digest(path)==sha
        seen.update(map(signature,windows(path)[0]))
    files=[base/'Marked_revision/private/fit.npz',base/'V2_pilot/checkpoint.npz',
           old/'plus.npy',multi/'online.npz',Path(__file__).with_name('balanced.py')]
    hashes={f.name:digest(f) for f in files}
    metrics,checks,series=[],[],[]
    for seed,(town,index,trigger,kind) in enumerate(PLAN,6901):
        file=out/f'{seed}.npz'
        hashes[file.name]=digest(file)
        data=np.load(file)
        assert str(data['version']).startswith('0.9.16') and str(data['town']).endswith('/'+town)
        assert str(data['model'])==hashes['balanced.py']
        assert data['seed']==seed and str(data['kind'])==kind
        assert data['trigger']==(trigger or -1)
        h,y=windows(file)
        assert len(h)==391 and np.allclose(np.diff(data['seconds']),.1)
        p,xy,cars,flags=[data[k] for k in ('predictions','pose','traffic','flags')]
        assert cars.shape==(450,15,3) and p.shape==(391,10,30,2)
        assert np.isfinite(p).all() and not audit(p[:,-1],design(h)[1]).any()
        ticks=np.arange(29,420)
        for j,i in enumerate(ticks):
            replay,state=predict(xy[max(0,i-119):i+1],cars[i-6:i+1],*weights)
            np.testing.assert_allclose(p[j],replay[:,0],atol=1e-7,rtol=0)
            np.testing.assert_array_equal(flags[j],state)
        v=np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=1)*10]
        lead=np.r_[0,np.linalg.norm(np.diff(cars[:,0,:2],axis=0),axis=1)*10]
        distances=np.linalg.norm(np.diff(cars,axis=0),axis=2).sum(0)
        assert distances.max()>1 and v.sum()>10
        b=int(data['brake'])
        masks={'whole':ticks>=29,'interaction':flags[:,1]}
        novel=np.array([signature(row) not in seen for row in h])
        masks['unmatched']=novel
        response=-1
        if b>=0:
            masks['before']=(ticks>=b-20)&(ticks<b)
            masks['onset']=(ticks>=b)&(ticks<b+5)
            masks['braking']=(ticks>=b)&(ticks<b+30)
            masks['recovery']=(ticks>=b+35)&(ticks<b+65)
            masks['accelerating']=masks['recovery'] & (v[ticks]-v[ticks-4]>.4)
            if kind=='lead':
                # Lead has slowed by 0.5 m/s while ego has not yet lost 0.5 m/s.
                response=next((i for i in range(b,b+30) if v[i]<=v[b-1]-.5),b+30)
                masks['anticipation']=(ticks>=b)&(ticks<response)&(lead[ticks]<=lead[b-1]-.5)
        for key in ("before","onset","braking","recovery","accelerating"):
            if key in masks:
                masks[key+"_unmatched"]=masks[key] & novel
        errors=np.linalg.norm(p-y[:,None],axis=3)
        site=town.split('_')[0]
        for phase,mask in masks.items():
            if not mask.any():
                continue
            for k,name in enumerate(NAMES):
                err=errors[mask,k]
                metrics.append([seed,site,kind,phase,len(err),name,err.mean(),err[:,-1].mean()])
        checks.append([seed,site,kind,int(data['spawn']),b,response,v.sum()/10,int((distances>1).sum()),
                       flags[:,0].sum(),flags[:,1].sum(),int(novel.sum())])
        for j,i in enumerate(ticks):
            series.append([seed,i,(i-b)/10 if b>=0 else '',v[i],lead[i] if kind=='lead' else '',
                           int(flags[j,1]),*errors[j,:,-1]])
        print(seed,b,response,flags.sum(0),errors[:,5:,-1].mean(0).round(3),flush=True)
    for label,head,rows in [
        ('scores',['seed','map','kind','phase','windows','model','ADE','FDE'],metrics),
        ('checks',['seed','map','kind','spawn','command','response','distance_m','moving','detected','active','unmatched'],checks),
        ('traces',['seed','tick','seconds','ego_speed','target_speed','active']+NAMES,series)]:
        with (out/f'{label}.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(head)
            w.writerows(rows)
    (out/'hashes.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
