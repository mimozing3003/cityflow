# Paired CARLA experiment

This experiment leaves V1 files alone. V1 replay is the existing I-294 ridge plus kinematic limits rebuild. The original I-24 checkpoint was unavailable. CV is the constant velocity reference. V2 pilot is the frozen highway residual model. V2 plus fits 60 displacement corrections to constant velocity using 40 velocity-change features. Split by episode before windowing. Fit 100–105, select regularization and shrinkage by mean endpoint error on 106–107, freeze, then test on 1701–1708. Archived 300–305 only check baseline agreement.

The scripted brake and speed settings are hidden from the predictors. Each episode reloads Town10HD_Opt. All models use the same ego frame, timestamps and observed XY positions. These are separate simulator runs on one map. Overlapping windows are dependent. No claim of road transfer or predictive control.

## Run from the repository root in PowerShell

Private prerequisites under $data are listed by SHA-256 in results/freeze.json. Also supply transfer/confirm/300.npz through 305.npz and Marked_revision/private/300.npz through 305.npz for the regression check. The source logs require pose (XY first) and sequential frames. The archived reference files contain truth, CV and Ridge+KCL. The public checkout alone can run the unit tests but cannot rebuild the private comparison without these inputs.

Use Python 3.13 with NumPy 2.1.3 and pandas for archive checks and training. Set $sim to Python 3.12 with carla 0.9.16, NumPy 2.5.1, pandas and matplotlib. Start a dedicated CARLA 0.9.16 server on port 2250 with Town10HD_Opt, -RenderOffScreen -quality-level=Low -nosound. Reserve port 8250 for Traffic Manager. Wait for server readiness.

~~~powershell
$d = "research/v2_live"
python -m unittest discover -s $d
python "$d/model.py" $data $newRun
foreach ($seed in 1701..1708) {
  & $sim "$d/live.py" $data $newRun $seed
  if ($LASTEXITCODE) { throw "Failed run $seed" }
}
python "$d/sensitivity.py" $data $newRun
& $sim "$d/report.py" $data $newRun
~~~

Use a new output directory path for $newRun. Each simulator process records all four predictions before observing their targets. Report generation checks them against batched replay. The archive environment also rescores the identical logs because the ridge output varies slightly between numerical environments. The reported live scores use the saved online predictions. Seeds do not guarantee identical physics on another machine. Log hashes identify this run. Lower ADE and FDE are better, both in metres.
