"""Verify all adapted forecasts from logged observations, without CARLA."""
from pathlib import Path
import sys
import numpy as np
import torch
from residual import ResidualGRU, prepare


def verify(root):
    torch.set_num_threads(1)
    model = ResidualGRU()
    model.load_state_dict(torch.load(root/"residual.pt",map_location="cpu",weights_only=True))
    model.eval()
    for seed in range(200,208):
        d = np.load(root/"test"/f"{seed}.npz")
        p = d["pose"]
        replay = []
        with torch.inference_mode():
            for j in range(30,len(p)+1):
                x,cv,basis = prepare(p[j-30:j])
                delta = model(torch.from_numpy(x)[None])[0].numpy()
                pred = (cv+delta)@basis.T
                if np.linalg.norm(cv[-1])<1.5:
                    pred.fill(0)
                replay.append(pred)
        np.testing.assert_allclose(replay,d["pred"][:,4],atol=1e-5)
        print(seed,len(replay),"matched")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
