"""Run under the archive environment after live capture."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from model import load, windows, predict

base, out = map(Path, sys.argv[1:3])
ridge, pilot, _ = load(base)
rows = []
for seed in range(1701,1709):
    file = out/f'{seed}.npz'
    h,y = windows(file)
    live = np.load(file)['predictions'].transpose(1,0,2,3)
    replay = predict(h,ridge,pilot,np.load(out/'plus.npy'))
    np.testing.assert_allclose(live[[0,2,3]], replay[[0,2,3]], atol=1e-7)
    error = np.linalg.norm(replay[1]-y,axis=2)
    rows.append([seed,error.mean(),error[:,-1].mean(),abs(replay[1]-live[1]).max()])
table = pd.DataFrame(rows,columns=['seed','archive_ADE','archive_FDE','max_coordinate_delta'])
table.to_csv(out/'sensitivity.csv',index=False)
print(table.mean(), table.max_coordinate_delta.max())
