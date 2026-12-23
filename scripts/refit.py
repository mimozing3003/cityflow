"""Train a new physical GRU after removing duplicate start times."""
import numpy as np
import pandas as pd
import torch


def fit(data, out, gru, encode, metrics, device):
    train = data["train"][0]
    if not np.isfinite(train).any(axis=(0,1)).all():
        raise ValueError("Unobserved training channel")
    mean = np.nanmean(train, axis=(0, 1), dtype=np.float64).astype("f")
    std = np.nanstd(train, axis=(0, 1), dtype=np.float64).astype("f")
    if (std <= 0).any():
        raise ValueError("Degenerate training feature")
    tensors = {k: (torch.from_numpy(encode(x, mean, std)).to(device),
                   torch.tensor(y, dtype=torch.float32, device=device))
               for k, (x, y, _) in data.items()}
    history, results = [], []
    for seed in [42, 43, 44]:
        torch.manual_seed(seed)
        model = gru(input_dim=16).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        loss = torch.nn.SmoothL1Loss()
        best = float("inf")
        path = out / f"refit_{seed}.pt"
        for epoch in range(1, 13):
            model.train()
            x, y = tensors["train"]
            for ids in torch.randperm(len(x), device=device).split(512):
                opt.zero_grad()
                value = loss(model(x[ids]), y[ids])
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            model.eval()
            with torch.inference_mode():
                x, y = tensors["validation"]
                val = loss(torch.cat([model(b) for b in x.split(512)]), y).item()
            history.append(dict(seed=seed, epoch=epoch, validation=val))
            if val < best:
                best = val
                torch.save(dict(model=model.state_dict(), mean=torch.tensor(mean),
                                std=torch.tensor(std), seed=seed, epoch=epoch), path)
        print("Refit", seed, best, flush=True)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
        with torch.inference_mode():
            for k in ["test", "unseen_stress_test"]:
                x, _ = tensors[k]
                pred = torch.cat([model(b) for b in x.split(512)]).cpu().numpy()
                ade, fde = metrics(pred, data[k][1])
                results.append(pd.DataFrame(dict(window_id=data[k][2], split=k, seed=seed, ade=ade, fde=fde)))
    pd.DataFrame(history).to_csv(out/"learning.csv", index=False)
    pd.concat(results).to_csv(out/"refit.csv.gz", index=False)
