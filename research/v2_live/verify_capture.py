"""Replay every capture under the same NumPy build as the live server client."""
from maps import PLAN, online, raw_online, load, np, Path, sys, constrain, design

base,old,out = map(Path,sys.argv[1:])
ridge,pilot,_ = load(base)
plus = np.load(old/'plus.npy')
tree = dict(np.load(out/'online.npz'))
for seed,(town,(spawn,reduction,brake)) in enumerate(PLAN,2501):
    log = np.load(out/f'{seed}.npz')
    assert (log['spawn'],log['reduction'],log['brake'])==(spawn,reduction,brake or -1)
    assert str(log['version']).startswith('0.9.16')
    pose = log['pose']
    assert np.linalg.norm(np.diff(pose,axis=0),axis=1).sum()>1
    p = np.array([raw_online(pose[None,i:i+30],ridge,pilot,plus,tree)[:,0] for i in range(391)])
    if not np.allclose(p,log['predictions'],rtol=0,atol=1e-7):
        h = pose[np.arange(391)[:,None]+np.arange(30)]
        p[:,4] = constrain(p[:,4],design(h)[1])
    np.testing.assert_allclose(p,log['predictions'],rtol=0,atol=1e-7)
    checked = np.array([online(pose[None,i:i+30],ridge,pilot,plus,tree)[-1,0] for i in range(391)])
    h = pose[np.arange(391)[:,None]+np.arange(30)]
    np.testing.assert_allclose(checked,constrain(log['predictions'][:,4],design(h)[1]),atol=1e-7)
    print(seed, 'verified',flush=True)
