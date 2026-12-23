"""Paired, open-loop 3 s forecasting benchmark. See PAIRED_MOTION.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DT = 0.1
LIMITS = dict(speed=45., acceleration=4.5, braking=7.5, curvature=.045, stop=.2)


def constrain(raw, speed):
    """Forward ego frame, heading initially zero. Integrate bounded speed and yaw."""
    raw = np.asarray(raw, dtype=float)
    speed = np.asarray(speed, dtype=float)
    if raw.shape != (speed.size, 30, 2) or speed.ndim != 1:
        raise ValueError("Expected N x 30 x 2 and N initial speeds")
    if not np.isfinite(raw).all() or not np.all((speed >= 0) & (speed <= LIMITS['speed'])):
        raise ValueError("Invalid prediction or initial speed outside benchmark range")
    pos = np.zeros((len(raw), 2))
    yaw = np.zeros(len(raw))
    v = speed.copy()
    result = []
    for target in raw.transpose(1, 0, 2):
        diff = target - pos
        desired = np.arctan2(diff[:, 1], np.maximum(diff[:, 0], 0))
        desired[np.linalg.norm(diff, axis=1) < 1e-9] = yaw[np.linalg.norm(diff, axis=1) < 1e-9]
        wanted = np.hypot(*diff.T) / DT
        wanted[diff[:, 0] < 0] = 0
        v = np.clip(wanted, np.maximum(0, v - LIMITS['braking']*DT),
                    np.minimum(LIMITS['speed'], v + LIMITS['acceleration']*DT))
        v[speed <= LIMITS['stop']] = 0
        bound = LIMITS['curvature'] * v * DT
        yaw += np.clip(desired - yaw, -bound, bound)
        pos = pos + (v * DT)[:, None] * np.column_stack((np.cos(yaw), np.sin(yaw)))
        result.append(pos)
    return np.stack(result, axis=1)


def audit(pred, speed):
    """Reconstruct motion from positions, retaining last heading through stops."""
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    step = np.diff(pred, axis=1, prepend=np.zeros_like(pred[:, :1]))
    distance = np.linalg.norm(step, axis=2)
    v = distance / DT
    a = np.diff(v, axis=1, prepend=speed[:, None]) / DT
    angle = np.arctan2(step[:, :, 1], step[:, :, 0])
    for i in range(30):
        angle[:, i] = np.where(distance[:, i] > 1e-10, angle[:, i],
                               angle[:, i-1] if i else 0.)
    turn = np.diff(angle, axis=1, prepend=np.zeros_like(angle[:, :1]))
    eps = 1e-7
    return {
        'speed': (v > LIMITS['speed'] + eps).any(1),
        'acceleration': (a > LIMITS['acceleration'] + eps).any(1),
        'braking': (a < -LIMITS['braking'] - eps).any(1),
        'curvature': (np.abs(turn) > LIMITS['curvature'] * distance + eps).any(1),
        'reverse': (step[:, :, 0] < -eps).any(1),
        'stop_drift': (speed <= LIMITS['stop']) & (distance.sum(1) > .5 + eps)
    }


def windows(frame):
    keys = ['domain', 'session', 'vehicle', 'split']
    cols = ['time_s', 'x_m', 'y_m']
    if frame.empty or frame[keys].isna().any().any() or any(
            frame[k].str.strip().eq('').any() for k in keys):
        raise ValueError("Missing identifiers")
    if set(frame.split) != {'train', 'test'} or frame.groupby('session').split.nunique().max() > 1:
        raise ValueError("Need distinct, globally identified train and test sessions")
    if frame.loc[frame.split == 'train', 'domain'].nunique() != 1:
        raise ValueError("Specify one source domain")
    for key, group in frame.groupby(keys, sort=False):
        data = group[cols].to_numpy(float)
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite track {key}")
        if (np.diff(data[:, 0]) <= 0).any():
            raise ValueError(f"Duplicate or reversed time in {key}")
        cuts = np.flatnonzero(np.abs(np.diff(data[:, 0]) - DT) > 1e-6) + 1
        for segment in np.split(data, cuts):
            for start in range(0, len(segment)-59, 60):
                block = segment[start:start+60]
                xy = block[:, 1:] - block[29, 1:]
                velocity = np.diff(xy[:30], axis=0) / DT
                speed = np.linalg.norm(velocity[-1])
                if speed > LIMITS['speed'] + 1e-8:
                    raise ValueError(f"Initial speed above limit in {key}")
                moving = velocity[np.linalg.norm(velocity, axis=1) > 1e-6]
                heading = moving[-1] if len(moving) else np.array([1., 0.])
                c, s = heading / np.linalg.norm(heading)
                local = xy @ np.array([[c, -s], [s, c]])
                yield (*key, block[29, 0], min(speed, LIMITS['speed'])), local


def run(source, output):
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    samples = list(windows(frame))
    meta = pd.DataFrame([k for k, _ in samples], columns=[
        'domain', 'session', 'vehicle', 'split', 'anchor_s', 'speed_mps'])
    if set(meta.split) != {'train', 'test'}:
        raise ValueError("Need continuous 60-frame windows in both splits")
    tracks = np.stack([p for _, p in samples])
    train = (meta.split == 'train').to_numpy()
    x = np.diff(tracks[:, :30], axis=1).reshape(len(meta), -1) / DT
    y = tracks[:, 30:]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.))
    model.fit(x[train], y[train].reshape(train.sum(), 60))
    test = meta[~train].reset_index(drop=True)
    speed = test.speed_mps.to_numpy(float)
    truth = y[~train]
    t = DT * np.arange(1, 31)[None, :, None]
    cv = x[~train, None, -2:] * t
    ca = cv + .5 * (x[~train, None, -2:] - x[~train, None, -4:-2]) / DT * t**2
    raw = model.predict(x[~train]).reshape(-1, 30, 2)
    predictions = dict(CV=cv, CA=ca, Ridge=raw, Ridge_KCL=constrain(raw, speed))
    rows = []
    for name, pred in predictions.items():
        flags = audit(pred, speed)
        error = np.linalg.norm(pred - truth, axis=2)
        rows.append(test.assign(model=name, ADE_m=error.mean(1), FDE_m=error[:, -1],
                                violation=np.logical_or.reduce(list(flags.values())), **flags))
    scores = pd.concat(rows)
    summary = scores.groupby(['domain', 'model']).agg(
        windows=('session','size'), sessions=('session','nunique'), ADE_m=('ADE_m','mean'),
        FDE_m=('FDE_m','mean'), violation_fraction=('violation','mean'))
    output.mkdir(parents=True, exist_ok=False)
    meta.to_csv(output/'windows.csv', index=False)
    scores.to_csv(output/'scores.csv', index=False)
    summary.to_csv(output/'summary.csv')
    np.savez_compressed(output/'paths.npz', truth=truth, **predictions)
    manifest = dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                    limits=LIMITS, dt=DT, source_domain=meta[train].domain.iloc[0],
                    input_rows=len(frame), unused_rows=len(frame)-60*len(meta))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(summary.to_string())
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
