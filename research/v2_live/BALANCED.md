# V2 Plus 6 • recovery experiment

Read [the report](recovery_results/recovery.pdf). To regenerate it from the public tables run `python balanced_report.py recovery_results` from this directory with matplotlib, NumPy and pandas 2.2 or newer. The earlier model files and the original paper are preserved.

## Design

The simulator model adds an 80-tree Extra Trees residual predictor with minimum leaf size 5. It learns corrections to constant velocity from current speed, seven trailing velocity summaries, observed speed ranges and estimated distance, speed and slowing of a potential leader. Inputs exclude location, route, trigger time, seed and future frames. It uses at most 120 position samples and seven observations of other vehicles. It uses the existing motion limits. The new forecast uses 88% tree output when speed has recently fallen below 0.5 m/s and rises by over 0.5 m/s in 0.4 seconds, or 72% in other normal conditions. Sharp measured drops keep the V2 Plus 5 forecast. The code defines the exact thresholds.

31 past CARLA traffic captures (3601–3610, 4701–4709, 5801–5812) supplied 7,790 moving training windows. These include earlier test runs which must now be considered development data. The forest was exported and checked against sklearn. Source, checkpoint and input hashes were locked before live testing. No training or setting selection used the 16 new episodes. Route repetition and deterministic behaviour still make these a limited test. Unmatched compares each 30-point XY history rounded to centimetres against the 31 development logs. Earlier underlying predictors have their own training histories.

Seed 623811 chooses earliest command ticks before launch. Each of four maps has two requested ego brakes, a lead brake and a control. The command activates only through tick 350 if target and ego speeds reach 5 and 4 m/s respectively. Untriggered runs contribute to whole-run results only. Each capture uses 450 synchronous ticks, 15 other vehicles, and the same 391 forecast origins for all predictors. Each condition is evaluated on its own paired forecasts. No forecast controls the car. The V1 reference is an I-294 reconstruction, not the original I-24 checkpoint.

## Road experiment

The simulator forest is not transferred to roads. The existing road expert and neighbour correction are kept. When two recent speed-change estimates agree in sign and exceed 0.45 m/s² in magnitude, the forecast moves 24% toward a bounded acceleration projection, by at most 0.384 m per point. The TGSIM evaluation re-reads the original held-out and external tracks, checks hashes, aligns surrounding vehicles within recordings, and verifies V1 outputs and targets. These benchmarks were used previously.

The separate GPS test uses 33 I-24 processed single-vehicle masterArray files. It requires finite latitude and longitude, splits at missing timestamps and uses nonoverlapping 60-sample blocks at 10 Hz. Local east/north metres use a spherical tangent approximation at the forecast origin. No surrounding tracks or radar identities are inferred. Models see 30 GPS observations here. No absolute GPS positions, raw recordings or checkpoints are published. Road scores weight each window equally within a dataset. The accelerating and slowing groups use trailing speed changes and cannot identify brake release.

## Reproduce the full run

Use the environments and private inputs in [UNEXPECTED.md](UNEXPECTED.md). Keep traffic03, interactions04 and unexpected05 in the working directory alongside a new empty balanced06 directory. The directory containing the TGSIM folders must also contain I24 with the processed GPS CSVs. Use a dedicated CARLA 0.9.16 server on port 2250 and reserve port 8250. Set $d to the absolute path of this source directory, $sim to the CARLA Python executable, and $raw to the parent of the data folders.

~~~powershell
python "$d/balanced.py" . balanced06
foreach ($seed in 6901..6916) {
    & $sim "$d/balanced_live.py" $seed balanced06 outputs live01 multi02
    if ($LASTEXITCODE) { throw "Capture failed $seed" }
}
& $sim "$d/balanced_scores.py" balanced06 outputs live01 multi02
python "$d/balanced_road.py" outputs live01 multi02 $raw balanced06
python "$d/balanced_report.py" balanced06
~~~

Use the same local source bytes and numerical environment for live capture and replay. Different simulator runs can diverge. Local joblib files should come from trusted sources. Unit tests use artificial inputs for software checks only.
