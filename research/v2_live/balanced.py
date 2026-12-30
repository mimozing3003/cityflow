"""V2 Plus 6. Online predictor and offline simulator forest training."""
import json,sys
from surprise import predict as previous, models, np, Path, constrain, t, lead_state
from model import windows,digest


def inputs(xy,cars):
    vel=np.diff(xy,axis=0)*10
    speed=np.linalg.norm(vel,axis=1)
    v=speed[-1]
    u=vel[-1]/max(v,1e-8)
    body=vel@np.array([[u[0],-u[1]],[u[1],u[0]]])
    lead=lead_state(xy,cars)
    context=lead if lead is not None else (70,v,0)
    z=[v,*context]
    for k in (2,4,8,16,29,60,100):
        z.extend([*(body[-k:].mean(0)-[v,0]),speed[-k:].max(),speed[-k:].min()])
    return np.array(z,dtype=np.float32),speed


def infer(x,tree):
    node=tree['start'].copy()
    while True:
        active=tree['left'][node]>=0
        if not active.any():
            break
        i=node[active]
        left=x[tree['feature'][i]]<=tree['threshold'][i]
        node[active]=tree['start'][active]+np.where(left,tree['left'][i],tree['right'][i])
    return tree['value'][node].mean(0).reshape(1,30,2)


def predict(xy,cars,*weights,road_base=None):
    p,state=previous(xy,cars,*weights[:-1],road_base=road_base)
    z,s=inputs(xy,cars)
    v=s[-1]
    speed=np.array([[v]])
    out=p[-1].copy()
    if road_base is None:
        cv=np.stack([v*t,t*0],axis=2)
        learned=constrain(cv+infer(z,weights[-1]),speed)
        # Preserve V5 on sudden speed loss. Trust the longer history on restart.
        if min((s[-2]-v)*10,(s[-4]-v)/.3)<2 and (s[-2]-v)*10<3:
            weight=.88 if v-s[-5]>.5 and s[-40:].min()<.5 else .72
            out+=weight*(learned-out)
    else:
        # Small sustained-speed corrections, limited to the current ego frame.
        a=(v-s[-7])/.6
        b=(s[-4]-s[-10])/.6
        if a*b>0 and min(abs(a),abs(b))>.45:
            accel=np.sign(a)*min(abs(a),abs(b),3)
            desired=v*t+.5*accel*t*t
            delta=np.clip(desired-out[:,:,0],-1.6,1.6)
            out[:,:,0]+=.24*delta
    return np.concatenate([p,constrain(out,speed)[None]]),state


def train(folder,out):
    from sklearn.ensemble import ExtraTreesRegressor
    files=[folder/d/f'{i}.npz' for d,start,n in [('traffic03',3601,10),('interactions04',4701,9),
                                                ('unexpected05',5801,12)] for i in range(start,start+n)]
    X,Y=[],[]
    for f in files:
        d=np.load(f)
        h,y=windows(f)
        xy,cars=d['pose'],d['traffic']
        for j,i in enumerate(range(29,420)):
            z,s=inputs(xy[max(i-119,0):i+1],cars[i-6:i+1])
            if s[-1]>.4:
                X.append(z)
                Y.append((y[j]-np.stack([s[-1]*t,t*0],axis=2)[0]).ravel())
    forest=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=5,max_features=.8,
                               random_state=61,n_jobs=3).fit(X,Y)
    trees=[e.tree_ for e in forest.estimators_]
    def cat(attr):
        return np.concatenate([getattr(tree,attr) for tree in trees])
    start=np.cumsum([0]+[tree.node_count for tree in trees[:-1]])
    path=out/'forest.npz'
    np.savez_compressed(path,start=start,left=cat('children_left'),right=cat('children_right'),
                        feature=cat('feature'),threshold=cat('threshold'),value=cat('value')[:,:,0])
    tree=dict(np.load(path))
    np.testing.assert_allclose(forest.predict(X[::50]),np.stack([infer(z,tree).ravel() for z in X[::50]]),atol=1e-7)
    meta=dict(windows=len(X),sources={f.name:digest(f) for f in files},forest=digest(path),model=digest(Path(__file__)))
    (out/'lock.json').write_text(json.dumps(meta,indent=2))
    print(len(X),meta['forest'])


def frozen(out):
    meta=json.loads((out/'lock.json').read_text())
    assert digest(out/'forest.npz')==meta['forest'] and digest(Path(__file__))==meta['model']
    return dict(np.load(out/'forest.npz'))


if __name__=='__main__':
    dest=Path(sys.argv[2])
    if (dest/'lock.json').exists():
        raise FileExistsError('Use a new output folder')
    train(Path(sys.argv[1]),dest)
