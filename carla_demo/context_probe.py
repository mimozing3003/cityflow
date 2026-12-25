"""Matched sensor outage on archived, distinct I-24 test origins."""
from pathlib import Path
import importlib
import sys
import numpy as np
import pandas as pd
import torch


def run(seq, errors, out):
    torch.set_num_threads(4)
    engine = importlib.import_module("06_live_inference").TrajPilotInferenceEngine(torch.device("cpu"))
    d = pd.read_csv(errors)
    d = d[(d.partition=="test") & d.unique_start].set_index("window_id")
    loc = pd.Index(np.load(seq/"window_ids_test.npy")).get_indexer(d.index)
    if loc.min()<0:
        raise ValueError("Unmatched test ID")
    a = np.load(seq/"gru_inputs/X_test_normalized_masked.npy",mmap_mode="r")[loc]
    y = np.load(seq/"Y_ego_aligned_test.npy",mmap_mode="r")[loc]
    for key in ("original","zero_context","masked"):
        if key!="original":
            a[:,:,8:16] = 0
        if key=="masked":
            a[:,:,24:] = 1
        with torch.inference_mode():
            pred = torch.cat([engine.model(t) for t in torch.from_numpy(a).split(512)]).numpy()
        e = np.linalg.norm(pred-y,axis=2)
        d[key] = e[:,-1]
    if abs(d.original.mean()-d.full_legacy_fde.mean())>.001:
        raise ValueError("Reference replay drift")
    result = d.groupby("session_label")[["original","zero_context","masked"]].mean()
    result.loc["All"] = d[["original","zero_context","masked"]].mean()
    result.to_csv(out)
    print(result)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
