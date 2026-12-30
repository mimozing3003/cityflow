"""Purged run split, fixed 10 Hz cadence and nonoverlapping track windows."""
import numpy as np
import pandas as pd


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
