from pathlib import Path
import hashlib, json, sys
import numpy as np
from motion import features, constrain, audit, t

root = Path(sys.argv[1]) if __name__ == '__main__' else None
names = ['CV', 'V1 replay', 'V2 pilot', 'V2 plus']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design(h):
    x, v, _, rotation = features(h)
    vel = x.reshape(-1, 30, 8)[:, :, :2]
    delta = vel - vel[:, -1:]
    def pool(lengths):
        return np.clip(np.column_stack([delta[:, -k:].mean(1) for k in lengths]), -6, 6)
    old = pool([3, 6, 11, 21, 29])
    z = pool([2, 4, 8, 15, 29])
    # Separate braking, turning and speed-dependent changes. No position or run IDs.
    new = np.column_stack([z, abs(z), z * np.minimum(v / 12, 2), z * abs(z)])
    cv = np.stack((v*t, v*t*0), 2)
    return x, v, rotation, cv, old, new


def windows(file):
    with np.load(file) as data:
        assert np.all(np.diff(data['frames']) == 1)
        xy = data['pose'][:, :2].astype(float)
    h = xy[np.arange(len(xy)-59)[:, None]+np.arange(60)]
    r = features(h[:, :30])[3]
    return h[:, :30], (h[:, 30:]-h[:, 29:30]) @ r


def load(root):
    files = [root/'Marked_revision/private/fit.npz', root/'V2_pilot/checkpoint.npz']
    return dict(np.load(files[0])), np.load(files[1])['W'], files


def predict(h, ridge, pilot, weights):
    x, v, _, cv, old, new = design(h)
    raw = ((x-ridge['mean'])/ridge['scale']) @ ridge['coef'].T + ridge['intercept']
    limit = 2*t[:, :, None]**2
    pilot_path = cv + np.clip((old@pilot).reshape(cv.shape), -limit, limit)
    plus = constrain(cv + (new@weights).reshape(cv.shape), v)
    return np.stack([cv, constrain(raw.reshape(cv.shape), v), constrain(pilot_path, v), plus])


def train(root, out):
    out.mkdir(exist_ok=False)
    ridge, pilot, files = load(root)
    dev = [root/f'transfer/dev/{i}.npz' for i in range(100,108)]
    h, y = map(np.concatenate, zip(*(windows(f) for f in dev[:6])))
    _, _, _, cv, _, z = design(h)
    target = (y-cv).reshape(len(y), -1)
    val = [windows(f) for f in dev[6:]]
    trials = []
    for alpha in [1, 10, 100, 1000, 10000]:
        w = np.linalg.solve(z.T@z + alpha*np.eye(z.shape[1]), z.T@target)
        for shrink in [.25, .5, .75, 1]:
            errors = []
            for hist, truth in val:
                pred = predict(hist, ridge, pilot, w*shrink)[-1]
                errors.append(float(np.linalg.norm(pred[:, -1]-truth[:, -1], axis=1).mean()))
            trials.append((float(np.mean(errors)), alpha, shrink, w*shrink))
    score, alpha, shrink, best = min(trials, key=lambda row: row[0])
    for seed in range(300,306):
        h, y = windows(root/f'transfer/confirm/{seed}.npz')
        ref = np.load(root/f'Marked_revision/private/{seed}.npz')
        p = predict(h, ridge, pilot, best)
        for a,b in [(y,'truth'), (p[0],'CV'), (p[1],'Ridge+KCL')]:
            np.testing.assert_allclose(a, ref[b], atol=1e-7, rtol=0)
        assert not audit(p[-1], features(h)[1]).any()
    np.save(out/'plus.npy', best)
    meta = dict(alpha=alpha, shrink=shrink, validation_FDE=score,
                inputs={f.relative_to(root).as_posix():digest(f) for f in files+dev},
                weights=digest(out/'plus.npy'), trials=[r[:3] for r in trials])
    (out/'freeze.json').write_text(json.dumps(meta, indent=2))
    print(score, alpha, shrink, meta['weights'])


if __name__ == '__main__':
    train(root, Path(sys.argv[2]))
