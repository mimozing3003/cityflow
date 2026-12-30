from adapt import *
from maps import PLAN
from motion import audit
import hashlib

names = ['CV','V1 replay','V2 pilot','V2 Plus','V2 Plus 2']
base,old,raw,out = map(Path,sys.argv[1:5])
models = baselines(base,old)
assert digest(out/'experts.joblib') == json.loads((out/'lock.json').read_text())['sha256']
experts = joblib.load(out/'experts.joblib')
rows = []


def score(site,seed,p,y,h):
    assert np.isfinite(p).all()
    v = design(h)[1]

    p[-1] = constrain(p[-1],v)
    assert not audit(p[-1],v).any()
    for name,path in zip(names,p):
        err = np.linalg.norm(path-y,axis=2)
        rows.append([site,seed,len(h),name,err.mean(),err[:,-1].mean()])
    print(site,seed,[round(float(r[-1]),4) for r in rows[-5:]],flush=True)


if sys.argv[5]=='road':
    for site in sites:
        h,y,s = tracks(base,raw,site)
        mask = np.isin(s,['test','external'])
        h,y = h[mask],y[mask]
        p = np.concatenate([forecast(batch,models,experts['road'])
                            for batch in np.array_split(h,1+len(h)//1000)],axis=1)
        archive = np.load(base/f'Marked_revision/private/{site}.npz')
        np.testing.assert_allclose(y,archive['truth'],atol=1e-7)
        np.testing.assert_allclose(p[1],archive['Ridge+KCL'],atol=1e-7)
        score(site,0,p,y,h)
else:
    logs = {}
    for seed,(town,plan) in enumerate(PLAN,2501):
        file = out/f'{seed}.npz'
        logs[file.name] = digest(file)
        data = np.load(file)
        assert str(data['town']).endswith('/'+town) and int(data['seed'])==seed
        assert np.allclose(np.diff(data['seconds']),.1)
        assert len(data['pose'])==450
        h,y = windows(file)
        p = data['predictions'].transpose(1,0,2,3)
        replay = forecast(h,models,experts['sim'])
        print("Live violations before final projection",int(audit(p[-1],design(h)[1]).sum()))
        for pred in [p,replay]:
            pred[-1] = constrain(pred[-1],design(h)[1])
        np.testing.assert_allclose(p[[0,2,3,4]],replay[[0,2,3,4]],atol=1e-6)
        # Ridge is sensitive to NumPy versions. Verify separately in capture environment.
        score(town,seed,p,y,h)
    (out/'hashes.json').write_text(json.dumps(logs,indent=2))
pd.DataFrame(rows,columns=['site','seed','windows','model','ADE','FDE']).to_csv(out/(sys.argv[5]+'.csv'),index=False)
