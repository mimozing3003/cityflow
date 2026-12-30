"""Train a simulator and a highway expert without target-map observations."""
from model import design, predict, load, windows, digest, constrain, t
from tracks import extract, assign
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
import pandas as pd
import numpy as np
import json, sys, joblib

sites = dict(I294='I294_L2', I90='I90_I94_MOVING', Urban='FOGGY_BOTTOM')


def tracks(base, raw, site):
    file, = (raw/('TGSIM_'+sites[site])).glob('*.csv')
    assert digest(file) == json.loads((base/'Marked_revision/sources.json').read_text())['inputs'][file.name]
    keys, xy = zip(*extract(file, site))
    meta = pd.DataFrame(keys, columns=['site','run','track','start'])
    assign(meta)
    ref = pd.read_csv(base/'Marked_revision/private/index.csv')
    pd.testing.assert_frame_equal(meta,ref[ref.site==site].reset_index(drop=True),check_dtype=False)
    xy = np.stack(xy)
    h = xy[:,:30]
    return h, (xy[:,30:]-xy[:,29:30]) @ design(h)[2], meta.split.to_numpy()


def inputs(h):
    _,v,_,cv,old,new = design(h)
    return np.column_stack([v,old,new[:,:10]]),cv,v


def candidate(h, forest):
    x,cv,v = inputs(h)
    return constrain(cv+forest.predict(x).reshape(cv.shape),v)


def forecast(h, models, expert):
    prior = predict(h,*models)
    forest,weights = expert
    paths = [prior[2],prior[3],candidate(h,forest)]
    new = sum(w*p for w,p in zip(weights,paths))
    return np.concatenate([prior,new[None]])


def fit(train, valid, models):
    h,y = train
    x,cv,_ = inputs(h)
    vh,vy = valid
    pilot,plus = predict(vh,*models)[2:]
    best = np.inf
    for leaf in [3,12,40]:
        forest = ExtraTreesRegressor(n_estimators=80,min_samples_leaf=leaf,
                                     random_state=42,n_jobs=2).fit(x,(y-cv).reshape(len(y),60))
        pred = candidate(vh,forest)
        for a in range(11):
            for b in range(11-a):
                weights = [a/10,b/10,(10-a-b)/10]
                path = sum(w*p for w,p in zip(weights,[pilot,plus,pred]))
                fde = np.linalg.norm(path[:,-1]-vy[:,-1],axis=1).mean()
                if fde < best:
                    best,expert = fde,(forest,weights)
    return expert,dict(validation=float(best),leaf=expert[0].min_samples_leaf,weights=expert[1])


def baselines(base,old):
    ridge,pilot,files = load(base)
    freeze = json.loads((old/'freeze.json').read_text())
    assert digest(old/'plus.npy') == freeze['weights']
    assert all(digest(f)==freeze['inputs'][f.relative_to(base).as_posix()] for f in files)
    return ridge,pilot,np.load(old/'plus.npy')


if __name__ == '__main__':
    base,old,raw,out = map(Path,sys.argv[1:])
    if (out/'lock.json').exists():
        raise FileExistsError('Choose a new run directory')
    models = baselines(base,old)
    train = [base/f'transfer/dev/{i}.npz' for i in range(100,108)]+[old/f'{i}.npz' for i in range(1701,1709)]
    val = [base/f'transfer/test/{i}.npz' for i in range(200,208)]
    def read(files):
        return tuple(map(np.concatenate,zip(*(windows(p) for p in files))))
    sim,info = fit(read(train),read(val),models)
    h,y,s = tracks(base,raw,'I294')
    road,details = fit((h[s=='train'],y[s=='train']),(h[s=='val'],y[s=='val']),models)
    joblib.dump(dict(sim=sim,road=road),out/'experts.joblib',compress=3)
    record = dict(sim=info,road=details,sha256=digest(out/'experts.joblib'),
                  sources={p.name:digest(p) for p in train+val})
    with (out/'lock.json').open('x') as f:
        json.dump(record,f,indent=2)
    print(info, details)
