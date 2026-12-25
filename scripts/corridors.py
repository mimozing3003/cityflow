"""Purged run split, fixed 10 Hz cadence and nonoverlapping track windows."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract(file, site):
    df = pd.read_csv(file)
    df.columns = df.columns.str.lower()
    if site == "Urban":
        df = df[df.type_most_common.isin([3, 4, 6, 7])].copy()
        df["run_index"] = 0
    else:
        df = df[df.type_most_common.isin(["small-vehicle", "large-vehicle"])]
    cols = ["run_index", "id", "time", "xloc_kf", "yloc_kf"]
    df = df.loc[np.isfinite(df[cols]).all(axis=1)].sort_values(cols[:3])
    if df.duplicated(cols[:3]).any():
        raise ValueError("Duplicate timestamp in trajectory")
    for (run, track), g in df.groupby(cols[:2]):
        t = g.time.to_numpy()
        xy = g[cols[-2:]].to_numpy()
        for seg in np.split(np.arange(len(t)), np.flatnonzero(abs(np.diff(t)-.1)>1e-5)+1):
            for j in range(0, len(seg)-59, 60):
                start = seg[j]
                yield (site, int(run), track, t[start]), xy[start:start+60]


def assign(meta):
    split = np.where(meta.run >= 38, "test", np.where(meta.run >= 35, "val", "train"))
    meta["split"] = np.where(meta.site == "I294", split, "external")
    seen = set()
    for name in ("test", "val", "train"):
        mask = meta.split.eq(name)
        meta.loc[mask & meta.track.isin(seen), "split"] = "purged"
        seen.update(meta.loc[mask, "track"])


def design(history):
    v = np.diff(history, axis=1)*10
    base = v[:, -5:].mean(1)
    features = np.stack([v[:, -k:].mean(1) for k in [1, 5, 10, 20, 29]], 1)
    return features.reshape(len(v), -1), base


def limit(pred, v):
    steps = np.diff(pred, axis=1, prepend=np.zeros_like(pred[:, :1])) * 10
    last = v.copy()
    for j in range(steps.shape[1]):
        delta = steps[:, j] - last
        last = last + delta * (.4 / np.maximum(.4, np.linalg.norm(delta, axis=1, keepdims=True)))
        steps[:, j] = last
    return np.cumsum(steps, axis=1) / 10


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    windows, hashes = [], {}
    for site, name in [("I294","I294_L2"), ("I90","I90_I94_MOVING"), ("Urban","FOGGY_BOTTOM")]:
        file, = (root / ("TGSIM_"+name)).glob("*.csv")
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        windows.extend(extract(file, site))
    pd.Series(hashes, name="sha256").to_csv(out/"sources.csv")
    keys, xy = zip(*windows)
    meta = pd.DataFrame(keys, columns=["site","run","track","start"])
    assign(meta)
    xy = np.stack(xy)
    x, v = design(xy[:, :30])
    y = xy[:, 30:] - xy[:, 29:30]
    cv = v[:, None] * np.arange(1,31)[None, :, None] / 10
    np.save(out/'velocity_history.npy', x)
    train = meta.split.eq("train")
    valid = meta.split.eq("val")
    def fit(a):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=a))
        reg.fit(x[train], (y-cv)[train].reshape(train.sum(), -1))
        return cv + reg.predict(x).reshape(cv.shape)
    scores = {a: np.linalg.norm((fit(a)-y)[valid, -1], axis=1).mean() for a in [.1, 1., 10., 100.]}
    pd.Series(scores, name="validation_fde").to_csv(out/"selection.csv")
    ridge = fit(min(scores, key=scores.get))
    bounded = limit(ridge, v)
    np.savez_compressed(out/"paths.npz", target=y, cv=cv, ridge=ridge, bounded=bounded)
    for key, pred in [("cv",cv), ("ridge",ridge), ("bounded",bounded)]:
        error = np.linalg.norm(pred-y, axis=-1)
        meta[key+"_ade"] = error.mean(1)
        meta[key+"_fde"] = error[:, -1]
    meta.to_csv(out/"windows.csv", index=False)
    print(meta.groupby(["site","split"]).agg({"start":"size","cv_fde":"mean","ridge_fde":"mean","bounded_fde":"mean"}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
