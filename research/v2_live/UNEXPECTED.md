# Unexpected braking and real traffic

Use the paired results in brake_results. The cover shows the lead car and ego vehicle speeds from seed 5803. The report uses all twelve episodes. Run evidence.py and telemetry.py with the brake_results directory as the argument to reproduce both from CSVs.

## Inputs

Use the training and simulator environments in README.md in this directory. Training and highway replay also require scikit-learn 1.6.1 and joblib. The earlier run instructions in MULTIMAP.md describe how to obtain the local model artifacts. Set $base to outputs, $old to live01, $multi to multi02, $raw to the TGSIM parent folder and $out to a new empty directory. Use a trusted local experts.joblib only. Required data include the archived forecast index, I294 and I90 reference paths, source hashes and three previous checkpoint sets. These private inputs are not included. Use the same Python and NumPy build for recording and replay.

Start a dedicated CARLA 0.9.16 server on 2250 with Traffic Manager port 8250 available. In this directory run

~~~powershell
foreach ($seed in 5801..5812) {
  & $sim unexpected.py $seed $out $base $old $multi
  if ($LASTEXITCODE) { throw "Run failed $seed" }
}
& $sim unexpected_scores.py $out $base $old $multi
python road_pairs.py $base $old $multi $raw $out
python evidence.py $out
python telemetry.py $out
~~~

## Protocol

Freeze surprise.py before capture. Seed 78219 draws earliest command ticks independently of the forecast model. The script waits for target speed at least 5 m/s and ego speed at least 4 m/s through tick 350. It applies brake 0.85 for 35 ticks. On each map two runs target the ego, one targets a lead vehicle, and one has no command. Town05 seed 5810 missed the threshold and remains in overall scores. Each reset yields 450 ticks, 30 observations for baseline prediction and 30 future steps. Newer models can use 120 observed positions. All predictions are in ego coordinates and use the same target windows. The first five post-command ticks measure response. They overlap with the 30-tick braking interval. The 20-tick pre-command interval contains 19 available forecasts for 5809. Results use equal run weights. The windows overlap. No statistical independence is assumed.

CARLA V2 Plus 5 uses the V2 Plus 4 recovery path, a high-speed reduction up to 9% at the endpoint, a response to the latest two speed changes and the original simulated neighbour rule. Its no-neighbour variant isolates the final interaction step. No model was trained on the new runs. The more conservative high-speed adjustment reduced early errors but raised overall error.

## Highway validation

For TGSIM I-294 use the previously purged test split. For I-90/I-94 use the external split. Verify CSV hashes, track keys, archived targets and V1 predictions. Use only small and large vehicles. Match by site, run and 10 Hz timestamp, exclude the target ID, and require seven uninterrupted observations per neighbour. Use up to 120 past ego samples. The published coordinates are filtered, so online availability of their underlying filter is unverified. Foggy Bottom lacks a recording key and is excluded.

The road branch uses the frozen V2 Plus 2 road expert. A candidate within the forward corridor must close faster than 1 m/s, fall within 10 m plus four seconds of closing distance and decelerate faster than 0.3 m/s². The correction is capped at 2.5 m. No neighbours is the matched V5 control. V4 no neighbours isolates the earlier model. V2 Plus 3 and 4 use their existing simulator settings. These sites have appeared in prior experiments. Compare matched controls to isolate the effect of traffic. Candidate leaders are estimated from geometry and may include other lanes.

The tests use generated motion for software checks only. All empirical plots come from saved experiments.
