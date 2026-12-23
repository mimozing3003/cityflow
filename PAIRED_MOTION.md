# TrajPilot paired motion audit

Does bounded decoding reduce measured violations without increasing 3 s error on unseen roads? Compare Ridge with and without decoding on identical windows. Report both tradeoffs even when accuracy falls. This experiment is a new baseline. Historical rankings, latency and compliance figures remain unverified.

## Reproduce

From this branch's root, with Python 3.10+ and NumPy, pandas and scikit-learn installed, run

```sh
python -m unittest -v test_paired_motion
python paired_motion.py ../tracks.csv ../motion-run-01
```

Alternatively run Paired_Motion.ipynb with Matplotlib and Jupyter. Choose a new output folder per run. The tests use synthetic fixtures only.

Supply one CSV with header

```
domain,session,vehicle,split,time_s,x_m,y_m
```

Use original globally unique recording identifiers (prefix by source if necessary), stable vehicle IDs, seconds, and planar metric positions in a consistent frame per recording. Preserve original temporal order per track. Verify units, coordinate transforms, sampling and acquisition metadata before exporting. Never invent recording IDs. Assign whole recordings to train or test before extracting windows. Use one source domain for train and reserve separate recordings for test. Report same-domain and unseen-domain results separately. Do not use test outcomes to tune parameters. The script cannot detect renamed copies of recordings.

Strict 10 Hz intervals within 1 microsecond are required. Gaps split tracks. Duplicate or decreasing timestamps stop the run. Review unused_rows and compare retained sessions with the input. Discarded short segments can bias the evaluation. This in-memory reference is intended for manageable audited extracts.

## Interpretation

Every nonoverlapping 60-frame block uses 30 history positions and 30 future offsets. The last moving history step defines the forward axis, with global +x for fully stationary histories. CV uses the latest velocity. CA uses the last two velocities. Ridge uses 29 velocity pairs, training-only standardization and fixed alpha 1. KCL bounds step speed, signed speed change and heading change per metre. The notebook decoder's limits are experimental choices, not calibrated vehicle limits. A stop lock below or at 0.2 m/s can miss restarts. Report restart errors separately. Initial speeds above 45 m/s stop the benchmark. The check does not assess collisions, lateral acceleration, jerk, lane compliance or safe control.

Inspect manifest.json for hashes, settings and versions. windows.csv labels the splits. Test rows in order correspond to paths.npz. scores.csv gives paired per-window errors and flags. summary.csv reports window-weighted means and the fraction with any violation. Inspect session counts before inference. For uncertainty resample independent sessions together across models within domain. With only one recording, restrict conclusions to that recording.

## Audit of the supplied notebooks

Both historical notebooks use random normal samples in the error boxplot and print a fixed zero violation claim. Replace those figures with output from this run only for the models actually tested. A 10 m/s zigzag with x = 1..30 m and y alternating +0.5 and -0.5 m passed through the old position envelope with 30 curvature and two acceleration flags in its own checker. This is a counterexample to a guarantee, not an estimate of real-world frequency.

motion_features.telemetry takes contiguous 10 Hz planar velocities, accelerations and yaw in degrees, including the current frame. It projects signed acceleration, unwraps yaw and derives curvature. Reset history after gaps or actor changes. Verify axis conventions and retrain or validate feature parity before connecting to a checkpoint. The original live demo remains unchanged.

Before publication, recover the raw provenance, train-only transforms, checkpoints and held-out predictions. Evaluate frozen GRU and XGBoost on the same eligible cases, distinguish transfer from target retraining, and report excluded cases. For CARLA, retain per-episode seeds, timestamped predictions, actual futures and controls. Separate replay forecasting from closed-loop trials. Measure warmed batch-one pipeline latency and report hardware, p50, p95 and missed 100 ms deadlines separately from batch throughput.
