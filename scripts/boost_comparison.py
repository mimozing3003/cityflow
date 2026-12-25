"""Secondary fixed-configuration benchmark. Distinct from all historical fitted models."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from longitudinal import project, violates


def main(root,out):
    df = pd.read_csv(root/"windows.csv")
    x = np.load(root/"velocity_history.npy")
    y = dict(np.load(root/"paths.npz"))
    tr = df.split.eq("train")
    model = XGBRegressor(n_estimators=60,max_depth=3,learning_rate=.07,random_state=42,n_jobs=2)
    model.fit(x[tr],(y["target"]-y["cv"])[tr].reshape(-1,60))
    model.save_model(out/"boost.ubj")
    pred = y["cv"]+model.predict(x).reshape(-1,30,2)
    v = y["cv"][:,0]*10
    limited = project(pred,v)
    np.savez_compressed(out/"boost.npz",raw=pred,limited=limited)
    rows=[]
    for site,g in df[df.split.isin(["test","external"])].groupby("site"):
        for label,a in [("Boost",pred),("Boost+KCL",limited)]:
            e=np.linalg.norm(a[g.index]-y["target"][g.index],axis=2)
            rows.append([site,label,len(g),e.mean(),e[:,-1].mean(),100*np.mean(e[:,-1]>2),
                         100*violates(a[g.index],v[g.index]).mean()])
    pd.DataFrame(rows,columns=["site","method","n","ADE","FDE","over2_pct","violation_pct"]).to_csv(out/"boost.csv",index=False)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
