"""Replay archived checkpoints only on raw-anchored windows. Refit a separate physical model."""
from pathlib import Path
import hashlib
import importlib
import sys

import numpy as np
import pandas as pd
import torch
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla_demo"))
GRU = importlib.import_module("01_load_model").TrajPilotGRU
names = importlib.import_module("02_load_normalization").CANONICAL_FEATURES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(x, mean, std):
    valid = np.isfinite(x)
    return np.concatenate([np.where(valid, (x - mean) / std, 0), ~valid], axis=-1)


def metrics(pred, target):
    dist = np.linalg.norm(pred - target, axis=-1)
    if not np.isfinite(dist).all():
        raise ValueError("Nonfinite error")
    return dist.mean(1), dist[:, -1]


def main(root, out):
    from raw_history import audit
    out.mkdir(parents=True, exist_ok=True)
    audit(root, out)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seq = root / "processed/i24_sequences"
    manifest = root / "manifests/i24_exact_prediction_window_index_3s3s.csv"
    index = pd.read_csv(manifest).set_index("window_id")
    if not index.index.is_unique or index.isna().any().any():
        raise ValueError("Incomplete or duplicate manifest rows")
    if (index.groupby("session_label").partition.nunique().max() != 1
            or index.groupby("source_file").partition.nunique().max() != 1):
        raise ValueError("Split overlap")
    index.drop_duplicates(["session_label","history_start_time"]).groupby("partition").size().to_csv(out/"counts.csv",header=["distinct"])
    files = {p.name: p for p in (root / "raw/I24").rglob("*.csv")}
    stats = seq / "gru_inputs/train_normalization_statistics.csv"
    tab = pd.read_csv(stats)
    if not (tab.feature.tolist() == names):
        raise ValueError("Input verification failed: tab.feature.tolist() == names")
    train = np.load(seq / "X_train.npy", mmap_mode="r")
    mu, sd = [tab[k].to_numpy(np.float32) for k in ("train_mean", "train_std")]
    for func, ref in [(np.nanmean, mu), (np.nanstd, sd)]:
        np.testing.assert_allclose(func(train, axis=(0, 1), dtype=np.float64), ref, atol=2e-5)
    hashes = {str(p.relative_to(root)): digest(p) for p in [manifest, stats]}
    models = {}
    for key, file in [("full", "gru_baseline/best_gru_baseline.pt"),
                      ("physical", "gru_physical_8/best_physical_8_gru.pt")]:
        path = root / "models" / file
        hashes[str(path.relative_to(root))] = digest(path)
        with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray,
                                              np.dtype, np.dtypes.Float32DType]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
        model = GRU(**ck["model_config"])
        model.load_state_dict(ck["model_state_dict"], strict=True)
        if key == "physical":
            if not (ck["feature_names"] == names[:8]):
                raise ValueError("Input verification failed: ck['feature_names'] == names[:8]")
        models[key] = model.to(device).eval(), ck.get("train_mean", mu), ck.get("train_std", sd)
    project = Transformer.from_crs(4326, 32616, always_xy=True)
    rows, reports, datasets = [], [], {}
    starts = index.history_start_time.sort_values()
    if ((starts.diff() < 5.999) & (index.loc[starts.index].partition != index.loc[starts.index].partition.shift())).any():
        raise ValueError("Overlapping time spans between partitions")
    for part in ["train", "validation", "test", "unseen_stress_test"]:
        def load(name):
            path = seq / (name + ".npy")
            hashes[str(path.relative_to(root))] = digest(path)
            return np.load(path, mmap_mode="r")
        ids = load("window_ids_" + part)
        np.testing.assert_array_equal(ids, load("target_window_ids_" + part))
        df = index.loc[ids].reset_index()
        if not (df.partition.eq(part).all() and len(set(ids)) == len(ids) == index.partition.eq(part).sum()):
            raise ValueError("Input verification failed: df.partition.eq(part).all() and len(set(ids)) == len(ids) == index.partition.eq(part).sum()")
        x = load("X_" + part)
        target = load("Y_ego_aligned_" + part)
        frozen = load("gru_inputs/X_" + part + "_normalized_masked")
        keep = df.sort_values("window_id").drop_duplicates(["session_label", "history_start_time"]).index
        samples = []
        for source, g in df.groupby("source_file"):
            path = files[source]
            hashes[str(path.relative_to(root))] = digest(path)
            raw = pd.read_csv(path)
            ticks = np.rint(raw.Time * 10).astype("int64")
            query = np.rint(g.history_start_time.to_numpy() * 10).astype("int64")[:, None] + np.arange(60)
            loc = pd.Index(ticks).get_indexer(query.ravel()).reshape(query.shape)
            if not (loc.min() >= 0 and np.max(abs(raw.Time.to_numpy()[loc] - query / 10)) < 1e-4):
                raise ValueError("Input verification failed: loc.min() >= 0 and np.max(abs(raw.Time.to_numpy()[loc] - query / 10)) < 1e-4")
            xy = np.stack(project.transform(raw.LongitudeGPS.to_numpy(), raw.LatitudeGPS.to_numpy()), 1)[loc]
            h = x[g.index]
            np.testing.assert_allclose(h[:, 1:, :2], np.diff(xy[:, :30], axis=1)*10, atol=0.001)
            np.testing.assert_allclose(h[:, :, 3], raw.Acceleration.to_numpy()[loc[:, :30]], atol=1e-5)
            np.testing.assert_allclose(encode(h, mu, sd), frozen[g.index], atol=2e-5)
            vel = h[:, -1, :2].astype(float)
            angle = np.arctan2(vel[:, 1], vel[:, 0])
            delta = xy[:, 30:] - xy[:, 29:30]
            z = (delta[:, :, 0] + 1j*delta[:, :, 1]) * np.exp(-1j*angle[:, None])
            y = np.stack([z.real, z.imag], 2)
            old = target[g.index]
            diff = np.linalg.norm(old - y, axis=-1)
            reports.append(dict(split=part, source=source, windows=len(g),
                                mean_change=diff.mean(), max_change=diff.max()))
            take = g.index.isin(keep)
            samples.append((h[take, :, :8], y[take], g.window_id.to_numpy()[take]))
            if part == "train":
                continue
            block = g[["partition", "window_id", "session_label"]].copy()
            block["unique_start"] = take
            block["speed"] = np.linalg.norm(vel, axis=1)
            cv = np.zeros_like(y)
            cv[:, :, 0] = block.speed.to_numpy()[:, None] * np.arange(1,31) / 10
            for key in ["cv", *models]:
                pred = cv
                if key != "cv":
                    model, m, s = models[key]
                    inp = torch.from_numpy(encode(h[:, :, :len(m)], m, s))
                    with torch.inference_mode():
                        pred = torch.cat([model(batch.to(device)).cpu() for batch in inp.split(512)]).numpy()
                for label, truth in [("legacy", old), ("gps", y)]:
                    block[key+"_"+label+"_ade"], block[key+"_"+label+"_fde"] = metrics(pred, truth)
            rows.append(block)
        datasets[part] = tuple(np.concatenate(v) for v in zip(*samples))
        print(part, len(df), flush=True)
    pd.DataFrame(reports).to_csv(out/"sessions.csv", index=False)
    pd.concat(rows).to_csv(out/"errors.csv.gz", index=False)
    pd.Series(hashes, name="sha256").to_csv(out/"inputs.csv")
    from refit import fit
    fit(datasets, out, GRU, encode, metrics, device)
    print(pd.concat(rows).groupby("partition").mean(numeric_only=True).T)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
