"""Reconstruct history from a 30-sample slice only. Coordinates must be metric."""
import numpy as np


def features(xy, sensor):
    if xy.shape[1:] != (30, 2) or sensor.shape != (len(xy), 30, 8):
        raise ValueError("Expected exactly 30 observations")
    h = np.full((*xy.shape[:2], 16), np.nan)
    v = np.diff(xy, axis=1) * 10
    s = np.linalg.norm(v, axis=2)
    h[:, 1:, :2] = v
    h[:, 1:, 2] = s
    h[:, 6:, 4] = np.linalg.norm(v[:, 5:] - v[:, :-5], axis=2) * 2
    a = np.diff(v, axis=1) * 10
    angle = np.arctan2(v[:, :, 1], v[:, :, 0])
    rate = np.angle(np.exp(1j*np.diff(angle, axis=1))) * 10
    valid = s[:, 1:] > 1
    h[:, 2:, 5] = np.where(valid, rate, np.nan)
    cross = np.abs(v[:, 1:, 0]*a[:, :, 1] - v[:, 1:, 1]*a[:, :, 0])
    h[:, 2:, 6] = np.where(valid, cross/np.maximum(1, s[:, 1:])**3, np.nan)
    h[:, 3:, 7] = np.diff(np.linalg.norm(a, axis=2), axis=1)*10
    h[:, :, [3,8,9,10,12,13,14,15]] = sensor
    h[:, 1:, 11] = sensor[:, 1:, 1] / np.maximum(s, .1)
    return h.astype("f")


def audit(root, out):
    import pandas as pd
    from pyproj import Transformer
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(root/"manifests/i24_exact_prediction_window_index_3s3s.csv")
    files = {p.name:p for p in (root/"raw/I24").rglob("*.csv")}
    project = Transformer.from_crs(4326,32616,always_xy=True)
    rows = []
    for part, g in index.groupby("partition"):
        seq = root/"processed/i24_sequences"
        x = np.load(seq/f"X_{part}.npy", mmap_mode="r")
        ids = pd.Index(np.load(seq/f"window_ids_{part}.npy"))
        for name, records in g.groupby("source_file"):
            raw = pd.read_csv(files[name])
            ticks = pd.Index(np.rint(raw.Time*10).astype("int64"))
            query = np.rint(records.history_start_time.to_numpy()*10)[:,None]+np.arange(30)
            loc = ticks.get_indexer(query.ravel()).reshape(query.shape)
            pos = ids.get_indexer(records.window_id)
            if min(loc.min(),pos.min()) < 0:
                raise ValueError("Unmapped records")
            xy = np.stack(project.transform(raw.LongitudeGPS.to_numpy(),raw.LatitudeGPS.to_numpy()),1)
            sensor = raw[["Acceleration","SpaceGap","RelativeVelocity","LateralDistance",
                          "L_Approach","R_Approach","L_Adjacent","R_Adjacent"]].to_numpy()
            rebuilt = features(xy[loc],sensor[loc])
            match = np.isclose(rebuilt,x[pos],atol=.001,rtol=1e-5,equal_nan=True)
            rows.append([part,name,len(pos),*np.sum(~match,axis=(0,1))])
    result = pd.DataFrame(rows,columns=["split","source","windows",*[f"errors_{i}" for i in range(16)]])
    result.to_csv(out/"raw_checks.csv",index=False)
    if result.iloc[:,3:].to_numpy().any():
        raise ValueError("Raw feature mismatch, see raw_checks.csv")
    print("Raw histories verified:", result.windows.sum())


if __name__ == "__main__":
    from pathlib import Path
    import sys
    audit(*map(Path,sys.argv[1:]))
