from pathlib import Path
import sys, json
import numpy as np
from model import predict, load, digest, constrain, design

PLAN = [(town, args) for town in ['Town01_Opt','Town03_Opt','Town05_Opt']
        for args in [(3,5,None),(16,25,None),(30,10,200)]]


def export(out):
    import joblib
    lock = json.loads((out/'lock.json').read_text())
    assert digest(out/'experts.joblib') == lock['sha256']
    forest,w = joblib.load(out/'experts.joblib')['sim']
    trees = [e.tree_ for e in forest.estimators_]
    start = np.cumsum([0]+[tree.node_count for tree in trees[:-1]])
    def cat(key):
        return np.concatenate([getattr(tree,key) for tree in trees])
    np.savez(out/'online.npz',start=start,left=cat('children_left'),right=cat('children_right'),
             feature=cat('feature'),threshold=cat('threshold'),value=cat('value')[:,:,0],w=w)


def raw_online(h, ridge, pilot, plus, tree):
    prior = predict(h,ridge,pilot,plus)
    _,v,_,cv,old,new = design(h)
    x = np.column_stack([v,old,new[:,:10]])[0].astype('float32')
    node = tree['start'].copy()
    while True:
        mask = tree['left'][node]>=0
        if not mask.any():
            break
        i = node[mask]
        go = x[tree['feature'][i]] <= tree['threshold'][i]
        node[mask] = tree['start'][mask]+np.where(go,tree['left'][i],tree['right'][i])
    result = constrain(cv+tree['value'][node].mean(0).reshape(cv.shape),v)
    blend = sum(w*p for w,p in zip(tree['w'],[prior[2],prior[3],result]))
    return np.concatenate([prior,blend[None]])


def online(h,*models):
    p = raw_online(h,*models)
    p[-1] = constrain(p[-1],design(h)[1])
    return p


if __name__ == '__main__':
    out = Path(sys.argv[1])
    if sys.argv[2]=='export':
        export(out)
    else:
        import live, carla
        seed = int(sys.argv[2])
        town,args = PLAN[seed-2501]
        assert not (out/f'{seed}.npz').exists()
        ridge,pilot,_ = load(Path(sys.argv[3]))
        models = ridge,pilot,np.load(Path(sys.argv[4])/'plus.npy'),dict(np.load(out/'online.npz'))
        client = carla.Client('127.0.0.1',2250)
        client.set_timeout(120)
        assert client.get_server_version().startswith('0.9.16')
        live.run(client,seed,args,models,out,town,online)
