# Reproduce the 2026 TrajPilot experiments

Base commit 54c43f4. Use the code in this revision for the manuscript. Preserve the separate output folders. No raw data, model files or run logs are tracked by Git.

## Environments used

* Windows, Python 3.12.13 for frozen replay, refitting and live inference. PyTorch 2.5.1+cu121, NumPy 2.5.1, pandas 3.0.5, pyproj 3.7.2, pygame 2.6.1, CARLA 0.9.16. GPU was an NVIDIA GeForce RTX 3060.
* Windows, Python 3.13.5 for corridors, evidence and tests. NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.15.3, Matplotlib 3.10.0, pytest 9.1.1. Use python-docx 1.2.0 for the archived manuscript builder.

## Local inputs

Use the local research **data** directory, distinct from the lightweight handover folder. Check SHA-256 against the supplied i24/inputs.csv and corridors/sources.csv. Files with the same basename must be unique within the I24 source tree.

- raw/I24 with the version_1.1.1 driving exports and GPS timestamps
- manifests/i24_exact_prediction_window_index_3s3s.csv with the original session split and inclusion list
- processed/i24_sequences containing X, Y_ego_aligned, window_ids and target_window_ids for train, validation, test and unseen_stress_test, plus feature_names.npy and gru_inputs containing normalized masked arrays and train_normalization_statistics.csv
- models/gru_baseline/best_gru_baseline.pt and models/gru_physical_8/best_physical_8_gru.pt
- raw/TGSIM_I294_L2, raw/TGSIM_I90_I94_MOVING and raw/TGSIM_FOGGY_BOTTOM with one original CSV each

This is a replay and refit from a fixed cohort. The original inclusion manifest and frozen checkpoints are external dependencies. The raw reconstruction checks all 16 channels before fitting. For refits the verified eight physical columns are normalized again on distinct training starts. Frozen scores use the original statistics, including the separate physical checkpoint statistics. The external corridor model trains directly from CSV.

## Commands from the repository root in PowerShell

Choose an empty experiment directory for each new run. The examples assume the local environment names used during verification. Change the data location if needed.

~~~powershell
$Data = "$HOME\Desktop\research paper\cityflow\data"
$Sim = "$HOME\anaconda3\envs\carla_py312\python.exe"
$Base = "$HOME\anaconda3\python.exe"
$Run = (New-Item -ItemType Directory -Path "../run-$(Get-Date -Format yyyyMMdd-HHmmss)").FullName
& $Base -m pytest -q tests
& $Sim scripts/replay_i24.py $Data "$Run/i24"
& $Base scripts/corridors.py "$Data/raw" "$Run/corridors"
~~~

Stop on any nonzero exit. For the demo place a local copy of the baseline checkpoint, training statistics CSV and feature_names.npy at their original relative locations beneath the repository's ignored data directory. The delivered local checkout already has these three files. Start a dedicated CARLA server and wait for it to accept connections on port 2000. The client assumes a fresh server and an initially asynchronous Traffic Manager on 8000. Close the server you started after the client restores world settings.

~~~powershell
Start-Process -WindowStyle Hidden -FilePath "C:\CARLA_0.9.16\CarlaUE4.exe" -ArgumentList "-RenderOffScreen -quality-level=Low -nosound -unattended"
# Set these two variables only for off-screen client capture.
$env:SDL_VIDEODRIVER = "dummy"
$env:SDL_AUDIODRIVER = "dummy"
& $Sim carla_demo/08_run_demo.py --frames 600 --evidence "$Run/verified" *> "$Run/verified.log"
$Plot = (Resolve-Path scripts/evidence.py).Path
Push-Location $Run
try { & $Base $Plot } finally { Pop-Location }
~~~

For an interactive display use a fresh terminal without the two dummy SDL variables. New traffic episodes and GPU timings can differ. To reproduce the paper figures exactly, use the archived verified/ticks.csv alongside the archived i24 and corridors folders and invoke evidence.py from their parent. Do not replace the archived tick file with another episode for manuscript verification.

## Interpretation and outputs

- i24/raw_checks.csv records channel mismatch counts. sessions.csv records the legacy versus rebuilt target change. errors.csv.gz contains paired checkpoint errors with a distinct-start flag. Use unique_start for primary scores. learning.csv, refit.csv.gz and refit_*.pt belong only to the new physical fits. The latter have model, mean, std, seed and epoch fields.
- corridors/windows.csv indexes paths.npz in row order. Purged rows are never used for fitting or reported test results. Selection uses only validation FDE. The bounded decoder limits a discrete change in planar velocity. It cannot certify road safety.
- verified/ticks.csv contains the projection heading in yaw, simulator x/y, predicted world x1/y1 through x30/y30, raw model endpoints, frame matches and synchronized forward latency. Grading starts at tick 30 and excludes the last 30 origins. The vehicle uses Traffic Manager. The earlier CARLA diagnostic is excluded.
- exhibits/figNN.csv is the numerical source for each plotted PNG and PDF. Figure 14 is the captured verified/frame300.png. Use per-session and per-run tables to see dependence. There are only three test sessions, one stress session and one CARLA episode.
- Hardware, stop frequency, source interpolation and upstream tracking limit interpretation. Neither direct simulator transfer nor accuracy on an independently collected population is established.
